"""Comprehensive lesion-focused evaluation metrics.

All functions operate on single-case 3-D NumPy arrays ``(H, W, D)`` and
a co-registered binary lesion mask of the same shape.  Returns ``float``
(or ``nan`` when the mask is empty).

Metrics
-------
===================================  =============================================
``lesion_mae``                       MAE restricted to lesion voxels
``lesion_mean_intensity_bias``       Signed mean (pred − target) within lesion
``lesion_min_intensity_bias``        Min-intensity bias (key for ADC / csPCa)
``lesion_to_background_contrast``    |mean_les − mean_bg| / |mean_bg|
``contrast_recovery_ratio``          C_pred / C_target → 1.0 ideal
``lesion_area_deviation``            Relative area difference of thresholded lesion
``lesion_boundary_dice``             Dice of lesion boundaries (surface overlap)
``lesion_center_shift``              Euclidean shift of lesion centre of mass (mm)
``lesion_preservation_index``        Composite index of lesion signal preservation
``lesion_snr``                       SNR within lesion region
``lesion_cnr``                       CNR between lesion and background
===================================  =============================================
"""

from __future__ import annotations

from typing import Optional

import numpy as np


def _check(pred: np.ndarray, target: np.ndarray, mask: np.ndarray) -> None:
    if pred.shape != target.shape:
        raise ValueError(f"Shape mismatch: pred {pred.shape} vs target {target.shape}")
    if mask.shape != pred.shape:
        raise ValueError(f"Mask shape {mask.shape} != volume shape {pred.shape}")


def _roi(mask: np.ndarray) -> np.ndarray:
    return mask > 0


# =========================================================================
#  Basic lesion metrics (existing)
# =========================================================================


def lesion_mae(pred: np.ndarray, target: np.ndarray, lesion_mask: np.ndarray) -> float:
    """MAE computed only within lesion mask voxels."""
    _check(pred, target, lesion_mask)
    roi = _roi(lesion_mask)
    if roi.sum() == 0:
        return float("nan")
    return float(np.mean(np.abs(pred[roi].astype(np.float64) - target[roi].astype(np.float64))))


def lesion_mean_intensity_bias(pred: np.ndarray, target: np.ndarray, lesion_mask: np.ndarray) -> float:
    """Mean signed bias ``mean(pred − target)`` within the lesion."""
    _check(pred, target, lesion_mask)
    roi = _roi(lesion_mask)
    if roi.sum() == 0:
        return float("nan")
    return float(np.mean(pred[roi].astype(np.float64) - target[roi].astype(np.float64)))


def lesion_min_intensity_bias(pred: np.ndarray, target: np.ndarray, lesion_mask: np.ndarray) -> float:
    """Bias of the minimum intensity value inside the lesion.

    Clinically relevant for ADC maps where the lowest ADC correlates
    with tumour aggressiveness (Gleason / ISUP grade).
    """
    _check(pred, target, lesion_mask)
    roi = _roi(lesion_mask)
    if roi.sum() == 0:
        return float("nan")
    return float(np.min(pred[roi].astype(np.float64)) - np.min(target[roi].astype(np.float64)))


def lesion_to_background_contrast(
    volume: np.ndarray,
    lesion_mask: np.ndarray,
    prostate_mask: Optional[np.ndarray] = None,
) -> float:
    """Contrast ``|mean_lesion − mean_bg| / |mean_bg|``."""
    lesion_roi = _roi(lesion_mask)
    if lesion_roi.sum() == 0:
        return float("nan")
    if prostate_mask is not None:
        bg_roi = (prostate_mask > 0) & (~lesion_roi)
    else:
        bg_roi = ~lesion_roi
    if bg_roi.sum() == 0:
        return float("nan")
    mean_les = float(np.mean(volume[lesion_roi].astype(np.float64)))
    mean_bg = float(np.mean(volume[bg_roi].astype(np.float64)))
    if abs(mean_bg) < 1e-8:
        return float("nan")
    return abs(mean_les - mean_bg) / abs(mean_bg)


def contrast_recovery_ratio(
    pred: np.ndarray, target: np.ndarray,
    lesion_mask: np.ndarray, prostate_mask: Optional[np.ndarray] = None,
) -> float:
    """Ratio of predicted lesion contrast to ground-truth contrast (→ 1.0 ideal)."""
    c_pred = lesion_to_background_contrast(pred, lesion_mask, prostate_mask)
    c_target = lesion_to_background_contrast(target, lesion_mask, prostate_mask)
    if np.isnan(c_pred) or np.isnan(c_target) or abs(c_target) < 1e-8:
        return float("nan")
    return c_pred / c_target


# =========================================================================
#  New lesion-level metrics
# =========================================================================


def lesion_area_deviation(
    pred: np.ndarray, target: np.ndarray,
    lesion_mask: np.ndarray,
    threshold_method: str = "otsu",
) -> float:
    """Relative area difference of the lesion when thresholded on pred vs target.

    Computes the lesion area (number of voxels above a threshold within
    the lesion mask) for both predicted and target, and returns the
    relative deviation:  ``(area_pred − area_target) / area_target``.

    Parameters
    ----------
    pred, target : np.ndarray ``(H, W, D)``
    lesion_mask : np.ndarray
    threshold_method : str
        ``"otsu"`` or ``"mean"``  — method to determine the threshold.

    Returns
    -------
    float   (``nan`` if lesion is empty)
    """
    _check(pred, target, lesion_mask)
    roi = _roi(lesion_mask)
    if roi.sum() == 0:
        return float("nan")

    def _get_thresh(arr: np.ndarray) -> float:
        if threshold_method == "mean":
            return float(np.mean(arr))
        try:
            from skimage.filters import threshold_otsu
            return float(threshold_otsu(arr))
        except (ImportError, ValueError):
            return float(np.mean(arr))

    pred_vals = pred[roi].astype(np.float64)
    tgt_vals = target[roi].astype(np.float64)

    t_pred = _get_thresh(pred_vals)
    t_tgt = _get_thresh(tgt_vals)

    area_pred = float(np.sum(pred_vals > t_pred))
    area_tgt = float(np.sum(tgt_vals > t_tgt))

    if area_tgt < 1:
        return float("nan")
    return (area_pred - area_tgt) / area_tgt


def _get_boundary(mask: np.ndarray) -> np.ndarray:
    """Extract binary boundary from a 3-D mask via morphological erosion."""
    try:
        from scipy.ndimage import binary_erosion
    except ImportError:
        return mask.astype(bool)
    eroded = binary_erosion(mask.astype(bool), iterations=1)
    return mask.astype(bool) & ~eroded


def lesion_boundary_dice(
    pred: np.ndarray, target: np.ndarray,
    lesion_mask: np.ndarray,
    intensity_threshold_pct: float = 50.0,
) -> float:
    """Dice coefficient of lesion boundaries (surface overlap).

    Both pred and target are thresholded at the given percentile within
    the lesion mask to create binary regions, then boundary voxels are
    extracted and Dice is computed between them.

    Parameters
    ----------
    pred, target : np.ndarray
    lesion_mask : np.ndarray
    intensity_threshold_pct : float
        Percentile threshold within the lesion.

    Returns
    -------
    float
    """
    _check(pred, target, lesion_mask)
    roi = _roi(lesion_mask)
    if roi.sum() == 0:
        return float("nan")

    t_pred = np.percentile(pred[roi], intensity_threshold_pct)
    t_tgt = np.percentile(target[roi], intensity_threshold_pct)

    bin_pred = (pred > t_pred) & roi
    bin_tgt = (target > t_tgt) & roi

    bnd_pred = _get_boundary(bin_pred)
    bnd_tgt = _get_boundary(bin_tgt)

    intersection = np.sum(bnd_pred & bnd_tgt)
    total = np.sum(bnd_pred) + np.sum(bnd_tgt)
    if total == 0:
        return 1.0
    return float(2.0 * intersection / total)


def lesion_center_shift(
    pred: np.ndarray, target: np.ndarray,
    lesion_mask: np.ndarray,
    spacing: tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> float:
    """Euclidean distance between lesion centres of mass in pred vs target.

    Uses intensity-weighted centre of mass within the lesion mask.
    Result is in millimetres when correct spacing is provided.

    Parameters
    ----------
    pred, target : np.ndarray ``(H, W, D)``
    lesion_mask : np.ndarray
    spacing : tuple[float, float, float]
        Voxel spacing ``(sx, sy, sz)`` in mm.

    Returns
    -------
    float   Distance in mm.
    """
    _check(pred, target, lesion_mask)
    roi = _roi(lesion_mask)
    if roi.sum() == 0:
        return float("nan")

    coords = np.array(np.where(roi), dtype=np.float64)

    pred_vals = np.maximum(pred[roi].astype(np.float64), 0)
    tgt_vals = np.maximum(target[roi].astype(np.float64), 0)

    def _com(vals: np.ndarray) -> np.ndarray:
        total = vals.sum()
        if total < 1e-8:
            return coords.mean(axis=1)
        return (coords * vals[np.newaxis, :]).sum(axis=1) / total

    com_pred = _com(pred_vals) * np.array(spacing)
    com_tgt = _com(tgt_vals) * np.array(spacing)

    return float(np.linalg.norm(com_pred - com_tgt))


def lesion_preservation_index(
    pred: np.ndarray, target: np.ndarray,
    lesion_mask: np.ndarray,
    prostate_mask: Optional[np.ndarray] = None,
    spacing: tuple[float, float, float] = (1.0, 1.0, 1.0),
    w_crr: float = 0.3,
    w_mae: float = 0.3,
    w_dice: float = 0.2,
    w_shift: float = 0.2,
) -> float:
    """Composite lesion preservation index (LPI).

    Combines multiple lesion-level metrics into a single [0, 1] score:

        LPI = w_crr * CRR_norm + w_mae * (1 − MAE_norm) + w_dice * Dice + w_shift * (1 − shift_norm)

    Higher is better.

    Parameters
    ----------
    pred, target : np.ndarray
    lesion_mask : np.ndarray
    prostate_mask : np.ndarray | None
    spacing : tuple
    w_crr, w_mae, w_dice, w_shift : float
        Weights for each component.

    Returns
    -------
    float
    """
    crr = contrast_recovery_ratio(pred, target, lesion_mask, prostate_mask)
    mae = lesion_mae(pred, target, lesion_mask)
    dice = lesion_boundary_dice(pred, target, lesion_mask)
    shift = lesion_center_shift(pred, target, lesion_mask, spacing)

    if any(np.isnan(v) for v in [crr, mae, dice, shift]):
        return float("nan")

    crr_norm = min(crr, 2.0) / 2.0
    data_range = float(np.max(target) - np.min(target))
    mae_norm = min(mae / max(data_range, 1e-8), 1.0)
    shift_norm = min(shift / 20.0, 1.0)

    return float(
        w_crr * crr_norm
        + w_mae * (1.0 - mae_norm)
        + w_dice * dice
        + w_shift * (1.0 - shift_norm)
    )


def lesion_snr(
    volume: np.ndarray,
    lesion_mask: np.ndarray,
) -> float:
    """Signal-to-noise ratio within the lesion region.

    SNR = mean(lesion) / std(lesion).
    """
    roi = _roi(lesion_mask)
    if roi.sum() < 2:
        return float("nan")
    vals = volume[roi].astype(np.float64)
    std = vals.std()
    if std < 1e-8:
        return float("nan")
    return float(vals.mean() / std)


def lesion_cnr(
    volume: np.ndarray,
    lesion_mask: np.ndarray,
    prostate_mask: Optional[np.ndarray] = None,
) -> float:
    """Contrast-to-noise ratio between lesion and background.

    CNR = |mean_lesion − mean_bg| / sqrt(σ²_lesion + σ²_bg).
    """
    lesion_roi = _roi(lesion_mask)
    if lesion_roi.sum() < 2:
        return float("nan")
    if prostate_mask is not None:
        bg_roi = (prostate_mask > 0) & (~lesion_roi)
    else:
        bg_roi = ~lesion_roi
    if bg_roi.sum() < 2:
        return float("nan")

    les_vals = volume[lesion_roi].astype(np.float64)
    bg_vals = volume[bg_roi].astype(np.float64)
    denom = np.sqrt(les_vals.var() + bg_vals.var())
    if denom < 1e-8:
        return float("nan")
    return float(abs(les_vals.mean() - bg_vals.mean()) / denom)
