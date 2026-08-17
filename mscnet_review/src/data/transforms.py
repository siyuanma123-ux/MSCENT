"""MONAI-based spatial-augmentation pipelines for prostate mpMRI completion.

Two factory functions are exposed:

* :func:`build_train_transforms` — includes random spatial and intensity augmentations
* :func:`build_val_transforms`   — deterministic centre crop, no augmentation

Both return a ``monai.transforms.Compose`` that operates on a **dictionary**
with the following fixed keys:

.. code-block:: text

    "input"          — [C_in, H, W, D]  float32  (stacked input modalities)
    "target"         — [1,    H, W, D]  float32  (regression target)
    "prostate_mask"  — [1,    H, W, D]  float32  (binary; 1 = gland)
    "lesion_mask"    — [1,    H, W, D]  float32  (binary; 1 = lesion)

All four keys are **guaranteed** to be present by the dataset (masks default
to all-ones / all-zeros when the real file is unavailable).  The transforms
therefore always list all four keys for spatial operations and only the image
keys for intensity perturbations.

Design decision
~~~~~~~~~~~~~~~
Spacing resampling and orientation normalisation are handled *before*
these transforms — inside :func:`load_and_preprocess_volume` — because
that avoids MetaTensor / affine-header complexity.  The MONAI pipeline
here only does padding, cropping, flipping, affine jitter, and Gaussian
noise/blur.
"""

from __future__ import annotations

import logging
from typing import Any, Sequence

from monai.transforms import (
    Compose,
    EnsureTyped,
    RandAffined,
    RandFlipd,
    RandGaussianNoised,
    RandGaussianSmoothd,
    RandScaleIntensityd,
    SpatialPadd,
    RandSpatialCropd,
    CenterSpatialCropd,
)

logger = logging.getLogger(__name__)

# Keys present in every sample dict produced by the dataset
_SPATIAL_KEYS: list[str] = ["input", "target", "prostate_mask", "lesion_mask"]
_IMAGE_KEYS: list[str] = ["input", "target"]
_INPUT_ONLY: list[str] = ["input"]

# Interpolation modes that match the key semantics
_INTERP_MODES: list[str] = ["bilinear", "bilinear", "nearest", "nearest"]


# =========================================================================
#  Training transforms
# =========================================================================


def build_train_transforms(cfg: dict[str, Any]) -> Compose:
    """Build the **training** transform pipeline (with augmentation).

    The pipeline applies, in order:

    1. ``EnsureTyped``      — guarantee float32 torch tensors
    2. ``SpatialPadd``      — pad to at least ``roi_size``
    3. ``RandSpatialCropd`` — random crop to ``roi_size``
    4. ``RandFlipd``        — random axis flips (prob 0.5 each)
    5. ``RandAffined``      — small rotation + scale jitter
    6. ``RandGaussianNoised`` — additive Gaussian noise on images
    7. ``RandGaussianSmoothd`` — random Gaussian blur on images
    8. ``RandScaleIntensityd`` — random contrast scaling on images
    9. ``EnsureTyped``      — final type guarantee

    Parameters
    ----------
    cfg : dict
        Fully merged configuration dictionary.  Reads:
        ``roi_size``, ``augmentation`` (optional sub-dict).

    Returns
    -------
    monai.transforms.Compose
    """
    roi_size: Sequence[int] = cfg.get("roi_size", [192, 192, 32])
    aug_cfg: dict[str, Any] = cfg.get("augmentation", {})

    # --- probabilities (can be overridden in config) ----------------------
    flip_prob = aug_cfg.get("flip_prob", 0.5)
    affine_prob = aug_cfg.get("affine_prob", 0.3)
    rotate_range = tuple(aug_cfg.get("rotate_range", [0.10, 0.10, 0.10]))
    scale_range = tuple(aug_cfg.get("scale_range", [0.10, 0.10, 0.10]))
    noise_prob = aug_cfg.get("noise_prob", 0.2)
    noise_std = aug_cfg.get("noise_std", 0.02)
    smooth_prob = aug_cfg.get("smooth_prob", 0.1)
    scale_intensity_prob = aug_cfg.get("scale_intensity_prob", 0.15)
    scale_intensity_factor = aug_cfg.get("scale_intensity_factor", 0.1)

    transforms: list = [
        # 1 — ensure float32 tensors
        EnsureTyped(keys=_SPATIAL_KEYS, dtype="float32", track_meta=False),

        # 2 — pad small volumes so random crop never fails
        SpatialPadd(keys=_SPATIAL_KEYS, spatial_size=roi_size),

        # 3 — random crop
        RandSpatialCropd(keys=_SPATIAL_KEYS, roi_size=roi_size, random_size=False),

        # 4 — random flips along each spatial axis
        RandFlipd(keys=_SPATIAL_KEYS, prob=flip_prob, spatial_axis=0),
        RandFlipd(keys=_SPATIAL_KEYS, prob=flip_prob, spatial_axis=1),
        RandFlipd(keys=_SPATIAL_KEYS, prob=flip_prob, spatial_axis=2),

        # 5 — small affine jitter (rotation + scaling)
        RandAffined(
            keys=_SPATIAL_KEYS,
            prob=affine_prob,
            rotate_range=rotate_range,
            scale_range=scale_range,
            mode=_INTERP_MODES,
            padding_mode="zeros",
        ),

        # 6 — additive Gaussian noise (input only; target is ground truth)
        RandGaussianNoised(
            keys=_INPUT_ONLY, prob=noise_prob, mean=0.0, std=noise_std,
        ),

        # 7 — random Gaussian smooth (input only)
        RandGaussianSmoothd(
            keys=_INPUT_ONLY,
            prob=smooth_prob,
            sigma_x=(0.5, 1.0),
            sigma_y=(0.5, 1.0),
            sigma_z=(0.5, 1.0),
        ),

        # 8 — random intensity scaling (input only)
        RandScaleIntensityd(
            keys=_INPUT_ONLY,
            prob=scale_intensity_prob,
            factors=scale_intensity_factor,
        ),

        # 9 — final type guarantee
        EnsureTyped(keys=_SPATIAL_KEYS, dtype="float32", track_meta=False),
    ]

    logger.debug(
        "Built training transforms: roi_size=%s, %d steps", roi_size, len(transforms),
    )
    return Compose(transforms)


# =========================================================================
#  Validation / inference transforms
# =========================================================================


def build_val_transforms(cfg: dict[str, Any]) -> Compose:
    """Build the **validation / inference** transform pipeline (no augmentation).

    1. ``EnsureTyped``       — guarantee float32 torch tensors
    2. ``SpatialPadd``       — pad to at least ``roi_size``
    3. ``CenterSpatialCropd``— deterministic centre crop to ``roi_size``
    4. ``EnsureTyped``       — final type guarantee

    Parameters
    ----------
    cfg : dict
        Fully merged configuration dictionary.  Reads ``roi_size``.

    Returns
    -------
    monai.transforms.Compose
    """
    roi_size: Sequence[int] = cfg.get("roi_size", [192, 192, 32])

    transforms: list = [
        EnsureTyped(keys=_SPATIAL_KEYS, dtype="float32", track_meta=False),
        SpatialPadd(keys=_SPATIAL_KEYS, spatial_size=roi_size),
        CenterSpatialCropd(keys=_SPATIAL_KEYS, roi_size=roi_size),
        EnsureTyped(keys=_SPATIAL_KEYS, dtype="float32", track_meta=False),
    ]

    logger.debug("Built validation transforms: roi_size=%s", roi_size)
    return Compose(transforms)
