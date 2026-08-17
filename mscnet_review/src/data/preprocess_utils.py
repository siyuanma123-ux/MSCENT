"""Pre-processing helpers for prostate mpMRI volumes.

These utilities operate **before** the MONAI spatial-augmentation
pipeline and cover:

* intensity normalisation (percentile / z-score / min-max)
* intensity clipping
* SimpleITK-based resampling to a target spacing or reference grid
* modality-file existence checks
* a high-level ``load_and_preprocess_volume`` that chains the above

.. note::

   Full inter-modality **registration** is *not* implemented here.
   The framework assumes NIfTI volumes are already co-registered or
   acquired in the same coordinate frame.  A clean extension point
   is marked with ``TODO``.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import numpy as np
import SimpleITK as sitk

from src.data.io_utils import load_nifti_sitk, sitk_to_numpy

logger = logging.getLogger(__name__)

# TODO: Implement an affine or deformable registration wrapper (e.g. via
#       SimpleElastix or ANTsPy) when hospital-specific cross-modality
#       alignment is needed.  The call site would be inside
#       ``load_and_preprocess_volume`` after loading and before resampling.


# =========================================================================
#  Resampling
# =========================================================================


def resample_to_spacing(
    image: sitk.Image,
    target_spacing: tuple[float, float, float],
    interpolator: int = sitk.sitkLinear,
    default_value: float = 0.0,
) -> sitk.Image:
    """Resample *image* to the given voxel spacing.

    Parameters
    ----------
    image : sitk.Image
        Input 3-D volume.
    target_spacing : tuple[float, float, float]
        Desired voxel spacing in mm ``(sx, sy, sz)``.
    interpolator : int
        SimpleITK interpolation enum (``sitkLinear`` for images,
        ``sitkNearestNeighbor`` for masks).
    default_value : float
        Padding value for voxels outside the original FOV.

    Returns
    -------
    sitk.Image
    """
    orig_spacing = np.array(image.GetSpacing(), dtype=np.float64)
    orig_size = np.array(image.GetSize(), dtype=np.float64)
    target_spacing_arr = np.array(target_spacing, dtype=np.float64)

    new_size = np.round(orig_size * orig_spacing / target_spacing_arr).astype(int).tolist()
    new_size = [max(1, s) for s in new_size]

    resampler = sitk.ResampleImageFilter()
    resampler.SetOutputSpacing(tuple(float(s) for s in target_spacing_arr))
    resampler.SetSize(new_size)
    resampler.SetOutputDirection(image.GetDirection())
    resampler.SetOutputOrigin(image.GetOrigin())
    resampler.SetInterpolator(interpolator)
    resampler.SetDefaultPixelValue(default_value)
    resampler.SetOutputPixelType(image.GetPixelID())
    return resampler.Execute(image)


def resample_to_reference(
    image: sitk.Image,
    reference: sitk.Image,
    interpolator: int = sitk.sitkLinear,
    default_value: float = 0.0,
) -> sitk.Image:
    """Resample *image* onto the spatial grid of *reference*.

    Parameters
    ----------
    image : sitk.Image
        Source volume.
    reference : sitk.Image
        Target grid (origin, spacing, size, direction).
    interpolator : int
        SimpleITK interpolation enum.
    default_value : float
        Background padding value.

    Returns
    -------
    sitk.Image
    """
    resampler = sitk.ResampleImageFilter()
    resampler.SetReferenceImage(reference)
    resampler.SetInterpolator(interpolator)
    resampler.SetDefaultPixelValue(default_value)
    resampler.SetOutputPixelType(image.GetPixelID())
    return resampler.Execute(image)


def resample_mask_to_spacing(
    mask: sitk.Image,
    target_spacing: tuple[float, float, float],
) -> sitk.Image:
    """Convenience: resample a binary mask with nearest-neighbour interpolation."""
    return resample_to_spacing(
        mask, target_spacing,
        interpolator=sitk.sitkNearestNeighbor,
        default_value=0.0,
    )


# =========================================================================
#  Intensity normalisation
# =========================================================================


def clip_intensity(
    array: np.ndarray,
    lower_pct: float = 0.5,
    upper_pct: float = 99.5,
) -> np.ndarray:
    """Clip to the [lower_pct, upper_pct] percentile range.

    Parameters
    ----------
    array : np.ndarray
    lower_pct, upper_pct : float
        Percentile bounds (0–100).

    Returns
    -------
    np.ndarray
    """
    lo = float(np.percentile(array, lower_pct))
    hi = float(np.percentile(array, upper_pct))
    return np.clip(array, lo, hi)


def normalise_intensity(
    array: np.ndarray,
    method: str = "percentile",
    lower_pct: float = 0.5,
    upper_pct: float = 99.5,
    mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Normalise a 3-D volume intensity.

    Parameters
    ----------
    array : np.ndarray
        Input volume (any shape).
    method : str
        ``"percentile"`` → clip to [lower_pct, upper_pct] then scale to [0, 1].
        ``"zscore"``     → zero mean, unit variance (over foreground if *mask*
        given).
        ``"minmax"``     → simple min–max to [0, 1].
    lower_pct, upper_pct : float
        Percentile bounds for the ``percentile`` method.
    mask : np.ndarray | None
        Boolean/binary foreground mask.  Statistics are computed only on
        ``mask > 0`` voxels.  Output array is the same shape as input.

    Returns
    -------
    np.ndarray
        Normalised volume (float32).
    """
    arr = array.astype(np.float32)
    fg = arr[mask > 0] if (mask is not None and mask.any()) else arr.ravel()

    if method == "percentile":
        lo = float(np.percentile(fg, lower_pct))
        hi = float(np.percentile(fg, upper_pct))
        arr = np.clip(arr, lo, hi)
        denom = hi - lo
        if denom < 1e-8:
            logger.warning("Percentile range ≈ 0 (lo=%.4f hi=%.4f); returning zeros.", lo, hi)
            return np.zeros_like(arr)
        return (arr - lo) / denom

    if method == "zscore":
        mu = float(fg.mean())
        sigma = float(fg.std()) + 1e-8
        return (arr - mu) / sigma

    if method == "minmax":
        lo = float(arr.min())
        hi = float(arr.max())
        denom = hi - lo
        if denom < 1e-8:
            return np.zeros_like(arr)
        return (arr - lo) / denom

    raise ValueError(f"Unknown normalisation method: '{method}'. Choose from: percentile, zscore, minmax")


# =========================================================================
#  Modality-file compatibility checks
# =========================================================================


def verify_modality_paths(
    paths: dict[str, Optional[str | Path]],
    required: list[str],
) -> list[str]:
    """Return a list of *missing* modality names among *required*.

    Parameters
    ----------
    paths : dict[str, str | Path | None]
        ``modality_name → file_path`` (or ``None`` if unavailable).
    required : list[str]
        Modality names that **must** be present and point to existing files.

    Returns
    -------
    list[str]
        Modality names that are missing (empty list means all present).
    """
    missing: list[str] = []
    for mod in required:
        p = paths.get(mod)
        if p is None:
            missing.append(mod)
        elif not Path(p).is_file():
            logger.warning("Modality '%s' path does not exist: %s", mod, p)
            missing.append(mod)
    return missing


# =========================================================================
#  High-level: load + resample + normalise in one call
# =========================================================================


def load_and_preprocess_volume(
    path: str | Path,
    target_spacing: Optional[tuple[float, float, float]] = None,
    norm_method: str = "percentile",
    lower_pct: float = 0.5,
    upper_pct: float = 99.5,
    is_mask: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Load a NIfTI file, optionally resample, and normalise.

    This is the primary entry point used by
    :class:`~src.data.dataset.ProstateMRIDataset`.

    Parameters
    ----------
    path : str | Path
        NIfTI file.
    target_spacing : tuple | None
        If provided, resample the volume to this spacing before
        normalisation.
    norm_method : str
        Intensity normalisation method (ignored when *is_mask*).
    lower_pct, upper_pct : float
        Percentile bounds (for ``percentile`` normalisation).
    is_mask : bool
        If ``True``, use nearest-neighbour resampling, binarise the
        result, and skip intensity normalisation.

    Returns
    -------
    data : np.ndarray
        Preprocessed volume ``[H, W, D]`` (float32).
    affine : np.ndarray
        4 × 4 affine **after** resampling.
    """
    sitk_img = load_nifti_sitk(path)

    # Handle 4D volumes (e.g., multi-b-value DWI): extract last 3D volume (highest b-value)
    if sitk_img.GetDimension() == 4:
        arr_4d = sitk.GetArrayFromImage(sitk_img)  # (t, z, y, x)
        arr_3d = arr_4d[-1]  # last volume = highest b-value
        spacing_3d = sitk_img.GetSpacing()[:3]
        origin_3d = sitk_img.GetOrigin()[:3]
        dir_flat = list(sitk_img.GetDirection())
        ndim = sitk_img.GetDimension()
        dir_mat = [dir_flat[i * ndim + j] for i in range(3) for j in range(3)]
        sitk_img = sitk.GetImageFromArray(arr_3d)
        sitk_img.SetSpacing(spacing_3d)
        sitk_img.SetOrigin(origin_3d)
        sitk_img.SetDirection(dir_mat)

    if target_spacing is not None:
        if is_mask:
            sitk_img = resample_mask_to_spacing(sitk_img, target_spacing)
        else:
            sitk_img = resample_to_spacing(sitk_img, target_spacing)

    data, affine = sitk_to_numpy(sitk_img)
    data = data.astype(np.float32)

    if is_mask:
        data = (data > 0.5).astype(np.float32)
    else:
        data = normalise_intensity(
            data,
            method=norm_method,
            lower_pct=lower_pct,
            upper_pct=upper_pct,
        )

    return data, affine
