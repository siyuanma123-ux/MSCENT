"""Image-level evaluation metrics for 3-D volume reconstruction quality.

Every function accepts **single-volume** NumPy arrays of shape
``(H, W, D)`` — no batch or channel dimensions.  They are designed to
be called per-case inside a validation loop and aggregated externally
(e.g. mean ± std across the test set).

Metrics
-------
========  ====================================================
MAE       Mean Absolute Error
RMSE      Root Mean Squared Error
NRMSE     Normalised RMSE (divided by target range)
PSNR      Peak Signal-to-Noise Ratio (dB)
SSIM      Structural Similarity Index (slice-wise, axial avg.)
========  ====================================================
"""

from __future__ import annotations

import numpy as np

# Optional dependency: scikit-image SSIM
_SKIMAGE_SSIM = False
try:
    from skimage.metrics import structural_similarity as _ssim_fn

    _SKIMAGE_SSIM = True
except ImportError:
    _ssim_fn = None  # type: ignore[assignment]


# =========================================================================
#  MAE
# =========================================================================


def compute_mae(pred: np.ndarray, target: np.ndarray) -> float:
    """Mean Absolute Error.

    Parameters
    ----------
    pred, target : np.ndarray
        3-D volumes of identical shape ``(H, W, D)``.

    Returns
    -------
    float
    """
    return float(np.mean(np.abs(pred.astype(np.float64) - target.astype(np.float64))))


# =========================================================================
#  RMSE / NRMSE
# =========================================================================


def compute_rmse(pred: np.ndarray, target: np.ndarray) -> float:
    """Root Mean Squared Error.

    Parameters
    ----------
    pred, target : np.ndarray

    Returns
    -------
    float
    """
    return float(np.sqrt(np.mean((pred.astype(np.float64) - target.astype(np.float64)) ** 2)))


def compute_nrmse(pred: np.ndarray, target: np.ndarray) -> float:
    """Normalised RMSE (RMSE divided by the target intensity range).

    Parameters
    ----------
    pred, target : np.ndarray

    Returns
    -------
    float
        Value in [0, ∞).  Returns 0 if the target has zero range.
    """
    rmse = compute_rmse(pred, target)
    data_range = float(target.max()) - float(target.min())
    if data_range < 1e-8:
        return 0.0
    return rmse / data_range


# =========================================================================
#  PSNR
# =========================================================================


def compute_psnr(
    pred: np.ndarray,
    target: np.ndarray,
    data_range: float = 1.0,
) -> float:
    """Peak Signal-to-Noise Ratio (dB).

    Parameters
    ----------
    pred, target : np.ndarray
    data_range : float
        Dynamic range of the data.  Default ``1.0`` for [0, 1]-normalised
        volumes, which is the standard convention in deep-learning literature.

    Returns
    -------
    float
        PSNR in dB.  Caps at 100 dB when MSE ≈ 0.
    """
    mse = float(np.mean((pred.astype(np.float64) - target.astype(np.float64)) ** 2))
    if mse < 1e-12:
        return 100.0
    if data_range < 1e-8:
        return 0.0
    return float(10.0 * np.log10(data_range ** 2 / mse))


# =========================================================================
#  SSIM
# =========================================================================


def compute_ssim(
    pred: np.ndarray,
    target: np.ndarray,
    data_range: float = 1.0,
    win_size: int = 7,
) -> float:
    """Structural Similarity Index, averaged over axial slices.

    The computation is done **slice-by-slice** along the last axis
    (typically the inferior–superior / axial direction in prostate MRI)
    and the per-slice SSIM values are averaged.  This avoids 3-D kernel
    issues when the slice thickness is much larger than in-plane spacing.

    Falls back to ``0.0`` when ``scikit-image`` is not installed.

    Parameters
    ----------
    pred, target : np.ndarray
        Volumes ``(H, W, D)``.
    data_range : float
        Dynamic range.  Default ``1.0`` for [0, 1]-normalised volumes.
    win_size : int
        SSIM window size (must be odd, ≥ 3).

    Returns
    -------
    float
    """
    if not _SKIMAGE_SSIM:
        return 0.0

    pred = pred.astype(np.float64)
    target = target.astype(np.float64)

    if data_range < 1e-8:
        return 0.0

    # Ensure win_size is valid for the spatial dimensions
    min_hw = min(pred.shape[0], pred.shape[1])
    eff_win = min(win_size, min_hw)
    if eff_win % 2 == 0:
        eff_win -= 1
    eff_win = max(eff_win, 3)

    if min_hw < eff_win:
        return 0.0

    n_slices = pred.shape[2]
    vals: list[float] = []
    for z in range(n_slices):
        p_slice = pred[:, :, z]
        t_slice = target[:, :, z]
        val = _ssim_fn(t_slice, p_slice, data_range=data_range, win_size=eff_win)
        vals.append(float(val))

    return float(np.mean(vals)) if vals else 0.0
