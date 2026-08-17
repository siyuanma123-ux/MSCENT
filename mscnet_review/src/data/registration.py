"""Inter-modality image registration via SimpleITK.

Provides rigid, affine, and B-spline deformable registration pipelines
used to align mpMRI sequences to a common anatomical reference (typically
the T2WI volume).  Registration is performed *before* any downstream
preprocessing (resampling to target spacing, intensity normalisation).

Pipeline hierarchy (each builds on the previous):

    rigid  →  affine  →  deformable (B-spline)

Usage::

    from src.data.registration import register_to_reference
    aligned_img = register_to_reference(
        moving, fixed, method="affine", metric="mutual_information",
    )

The returned ``sitk.Image`` lives on the fixed image's spatial grid.
"""

from __future__ import annotations

import logging
from typing import Any, Optional

import numpy as np
import SimpleITK as sitk

logger = logging.getLogger(__name__)


def _build_rigid(
    fixed: sitk.Image,
    moving: sitk.Image,
    metric: str,
    num_iterations: int,
    shrink_factors: list[int],
    smoothing_sigmas: list[float],
    sampling_percentage: float,
) -> sitk.ImageRegistrationMethod:
    reg = sitk.ImageRegistrationMethod()
    initial_tf = sitk.CenteredTransformInitializer(
        fixed, moving,
        sitk.Euler3DTransform(),
        sitk.CenteredTransformInitializerFilter.GEOMETRY,
    )
    reg.SetInitialTransform(initial_tf, inPlace=False)
    _set_metric(reg, metric, sampling_percentage)
    reg.SetOptimizerAsRegularStepGradientDescent(
        learningRate=1.0, minStep=1e-4,
        numberOfIterations=num_iterations,
        gradientMagnitudeTolerance=1e-8,
    )
    reg.SetOptimizerScalesFromPhysicalShift()
    reg.SetShrinkFactorsPerLevel(shrinkFactors=shrink_factors)
    reg.SetSmoothingSigmasPerLevel(smoothingSigmas=smoothing_sigmas)
    reg.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()
    reg.SetInterpolator(sitk.sitkLinear)
    return reg


def _build_affine(
    fixed: sitk.Image,
    moving: sitk.Image,
    metric: str,
    num_iterations: int,
    shrink_factors: list[int],
    smoothing_sigmas: list[float],
    sampling_percentage: float,
    initial_transform: Optional[sitk.Transform] = None,
) -> sitk.ImageRegistrationMethod:
    reg = sitk.ImageRegistrationMethod()
    if initial_transform is not None:
        reg.SetInitialTransform(initial_transform, inPlace=False)
    else:
        init_tf = sitk.CenteredTransformInitializer(
            fixed, moving,
            sitk.AffineTransform(fixed.GetDimension()),
            sitk.CenteredTransformInitializerFilter.GEOMETRY,
        )
        reg.SetInitialTransform(init_tf, inPlace=False)
    _set_metric(reg, metric, sampling_percentage)
    reg.SetOptimizerAsRegularStepGradientDescent(
        learningRate=1.0, minStep=1e-5,
        numberOfIterations=num_iterations,
        gradientMagnitudeTolerance=1e-8,
    )
    reg.SetOptimizerScalesFromPhysicalShift()
    reg.SetShrinkFactorsPerLevel(shrinkFactors=shrink_factors)
    reg.SetSmoothingSigmasPerLevel(smoothingSigmas=smoothing_sigmas)
    reg.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()
    reg.SetInterpolator(sitk.sitkLinear)
    return reg


def _build_bspline(
    fixed: sitk.Image,
    moving: sitk.Image,
    metric: str,
    num_iterations: int,
    shrink_factors: list[int],
    smoothing_sigmas: list[float],
    sampling_percentage: float,
    initial_transform: Optional[sitk.Transform] = None,
    grid_spacing_mm: float = 50.0,
) -> sitk.ImageRegistrationMethod:
    reg = sitk.ImageRegistrationMethod()

    mesh_size = [
        int(np.round(sz * sp / grid_spacing_mm))
        for sz, sp in zip(fixed.GetSize(), fixed.GetSpacing())
    ]
    mesh_size = [max(1, m) for m in mesh_size]

    bspline_tf = sitk.BSplineTransformInitializer(fixed, mesh_size, order=3)

    if initial_transform is not None:
        composite = sitk.CompositeTransform(fixed.GetDimension())
        composite.AddTransform(initial_transform)
        composite.AddTransform(bspline_tf)
        reg.SetInitialTransform(composite, inPlace=True)
    else:
        reg.SetInitialTransform(bspline_tf, inPlace=True)

    _set_metric(reg, metric, sampling_percentage)
    reg.SetOptimizerAsLBFGS2(
        numberOfIterations=num_iterations,
        solutionAccuracy=1e-5,
        deltaConvergenceTolerance=1e-5,
    )
    reg.SetShrinkFactorsPerLevel(shrinkFactors=shrink_factors)
    reg.SetSmoothingSigmasPerLevel(smoothingSigmas=smoothing_sigmas)
    reg.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()
    reg.SetInterpolator(sitk.sitkLinear)
    return reg


def _set_metric(
    reg: sitk.ImageRegistrationMethod,
    metric: str,
    sampling_percentage: float,
) -> None:
    if metric == "mutual_information":
        reg.SetMetricAsMattesMutualInformation(numberOfHistogramBins=50)
    elif metric == "correlation":
        reg.SetMetricAsCorrelation()
    elif metric == "mean_squares":
        reg.SetMetricAsMeanSquares()
    else:
        raise ValueError(f"Unknown registration metric: {metric}")
    reg.SetMetricSamplingStrategy(reg.RANDOM)
    reg.SetMetricSamplingPercentage(sampling_percentage)


def register_to_reference(
    moving: sitk.Image,
    fixed: sitk.Image,
    method: str = "rigid",
    metric: str = "mutual_information",
    num_iterations: int = 200,
    shrink_factors: Optional[list[int]] = None,
    smoothing_sigmas: Optional[list[float]] = None,
    sampling_percentage: float = 0.25,
    grid_spacing_mm: float = 50.0,
) -> sitk.Image:
    """Register *moving* to *fixed* and return the resampled result.

    Parameters
    ----------
    moving : sitk.Image
        Source volume to be aligned.
    fixed : sitk.Image
        Target reference volume (e.g. T2WI).
    method : str
        ``"rigid"``, ``"affine"``, or ``"deformable"``.
    metric : str
        ``"mutual_information"``, ``"correlation"``, ``"mean_squares"``.
    num_iterations : int
        Maximum optimiser iterations per resolution level.
    shrink_factors : list[int] | None
        Multi-resolution pyramid shrink factors.
    smoothing_sigmas : list[float] | None
        Gaussian smoothing per pyramid level (mm).
    sampling_percentage : float
        Fraction of voxels sampled for metric evaluation.
    grid_spacing_mm : float
        Control-point spacing for B-spline deformable registration.

    Returns
    -------
    sitk.Image
        *moving* resampled onto the *fixed* grid after registration.
    """
    if shrink_factors is None:
        shrink_factors = [4, 2, 1]
    if smoothing_sigmas is None:
        smoothing_sigmas = [2.0, 1.0, 0.0]

    assert len(shrink_factors) == len(smoothing_sigmas), (
        "shrink_factors and smoothing_sigmas must have the same length"
    )

    logger.info(
        "Registration: %s  metric=%s  iters=%d  levels=%d",
        method, metric, num_iterations, len(shrink_factors),
    )

    transform: sitk.Transform

    if method == "rigid":
        reg = _build_rigid(
            fixed, moving, metric, num_iterations,
            shrink_factors, smoothing_sigmas, sampling_percentage,
        )
        transform = reg.Execute(fixed, moving)

    elif method == "affine":
        reg_rigid = _build_rigid(
            fixed, moving, metric, num_iterations // 2,
            shrink_factors, smoothing_sigmas, sampling_percentage,
        )
        rigid_tf = reg_rigid.Execute(fixed, moving)
        logger.debug("Rigid step done → affine refinement")

        reg_aff = _build_affine(
            fixed, moving, metric, num_iterations,
            shrink_factors, smoothing_sigmas, sampling_percentage,
            initial_transform=rigid_tf,
        )
        transform = reg_aff.Execute(fixed, moving)

    elif method == "deformable":
        reg_aff = _build_affine(
            fixed, moving, metric, num_iterations // 2,
            shrink_factors, smoothing_sigmas, sampling_percentage,
        )
        aff_tf = reg_aff.Execute(fixed, moving)
        logger.debug("Affine step done → B-spline deformable refinement")

        reg_bs = _build_bspline(
            fixed, moving, metric, num_iterations,
            shrink_factors, smoothing_sigmas, sampling_percentage,
            initial_transform=aff_tf,
            grid_spacing_mm=grid_spacing_mm,
        )
        transform = reg_bs.Execute(fixed, moving)

    else:
        raise ValueError(f"Unknown registration method: {method}")

    resampled = sitk.Resample(
        moving, fixed, transform,
        sitk.sitkLinear, 0.0,
        moving.GetPixelID(),
    )
    logger.info("Registration complete.")
    return resampled


def register_mask_to_reference(
    moving_mask: sitk.Image,
    fixed: sitk.Image,
    transform: sitk.Transform,
) -> sitk.Image:
    """Apply an already-computed transform to a binary mask.

    Uses nearest-neighbour interpolation to preserve label integrity.
    """
    return sitk.Resample(
        moving_mask, fixed, transform,
        sitk.sitkNearestNeighbor, 0,
        moving_mask.GetPixelID(),
    )


def register_case(
    volumes: dict[str, sitk.Image],
    reference_key: str = "t2",
    cfg: Optional[dict[str, Any]] = None,
) -> dict[str, sitk.Image]:
    """Register all modalities of a single case to a reference modality.

    Parameters
    ----------
    volumes : dict[str, sitk.Image]
        Mapping ``modality_name → sitk.Image``.
    reference_key : str
        Key in *volumes* that serves as the fixed reference.
    cfg : dict | None
        Registration config section (``data.yaml → registration``).

    Returns
    -------
    dict[str, sitk.Image]
        Aligned volumes on the reference grid.
    """
    if cfg is None:
        cfg = {}

    if not cfg.get("enabled", False):
        return volumes

    if reference_key not in volumes:
        logger.warning(
            "Reference modality '%s' not found; skipping registration.", reference_key,
        )
        return volumes

    fixed = volumes[reference_key]
    method = cfg.get("method", "rigid")
    metric = cfg.get("metric", "mutual_information")
    num_iter = cfg.get("num_iterations", 200)
    shrink = cfg.get("shrink_factors", [4, 2, 1])
    smooth = cfg.get("smoothing_sigmas", [2.0, 1.0, 0.0])

    aligned: dict[str, sitk.Image] = {reference_key: fixed}

    mask_keys = {"prostate_mask", "lesion_mask"}

    for key, img in volumes.items():
        if key == reference_key:
            continue

        is_mask = key in mask_keys

        if is_mask:
            aligned[key] = sitk.Resample(
                img, fixed, sitk.Transform(),
                sitk.sitkNearestNeighbor, 0,
                img.GetPixelID(),
            )
        else:
            try:
                aligned[key] = register_to_reference(
                    moving=img, fixed=fixed,
                    method=method, metric=metric,
                    num_iterations=num_iter,
                    shrink_factors=shrink,
                    smoothing_sigmas=smooth,
                )
            except RuntimeError as exc:
                logger.error(
                    "Registration failed for '%s': %s — using identity resample.", key, exc,
                )
                aligned[key] = sitk.Resample(
                    img, fixed, sitk.Transform(),
                    sitk.sitkLinear, 0.0,
                    img.GetPixelID(),
                )

    return aligned
