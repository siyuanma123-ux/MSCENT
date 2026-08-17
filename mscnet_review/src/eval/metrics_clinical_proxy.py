"""Clinical proxy metrics for prostate MRI sequence completion.

These metrics evaluate clinical utility beyond voxel-level accuracy:

1. **PI-RADS agreement** — Cohen's κ and exact/within-1 agreement
   between radiologist scores on real vs synthesised sequences.
2. **csPCa detection AUC** — Detection performance when a classifier
   operates on synthesised sequences.
3. **ADC quantitative accuracy** — Compare synthesised ADC values
   against known zone-specific reference ranges.
4. **Gleason / ISUP correlation** — Correlation of synthesised ADC with
   biopsy-confirmed pathology grade.

These implementations are functional (not placeholders) given the
required input data.  When clinical labels are unavailable, the
functions raise ``ValueError`` with an informative message.
"""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)


# =========================================================================
#  PI-RADS agreement
# =========================================================================


def pirads_agreement(
    real_scores: list[int],
    synth_scores: list[int],
) -> dict[str, float]:
    """Compute agreement statistics between PI-RADS scores.

    Parameters
    ----------
    real_scores : list[int]
        PI-RADS scores (1–5) from real sequences.
    synth_scores : list[int]
        PI-RADS scores (1–5) from synthesised sequences.

    Returns
    -------
    dict[str, float]
        ``kappa`` (Cohen's κ), ``exact_agreement``, ``within1_agreement``,
        ``weighted_kappa``.
    """
    if len(real_scores) != len(synth_scores):
        raise ValueError("Score lists must have the same length.")
    if len(real_scores) == 0:
        raise ValueError("Cannot compute agreement on empty score lists.")

    n = len(real_scores)
    real = np.array(real_scores, dtype=int)
    synth = np.array(synth_scores, dtype=int)

    exact = float(np.sum(real == synth)) / n
    within1 = float(np.sum(np.abs(real - synth) <= 1)) / n

    kappa = _cohens_kappa(real, synth, num_categories=5)
    wkappa = _weighted_kappa(real, synth, num_categories=5)

    return {
        "kappa": kappa,
        "weighted_kappa": wkappa,
        "exact_agreement": exact,
        "within1_agreement": within1,
    }


def _cohens_kappa(a: np.ndarray, b: np.ndarray, num_categories: int = 5) -> float:
    """Compute Cohen's unweighted kappa."""
    n = len(a)
    if n == 0:
        return float("nan")

    matrix = np.zeros((num_categories, num_categories), dtype=np.float64)
    for i, j in zip(a - 1, b - 1):
        if 0 <= i < num_categories and 0 <= j < num_categories:
            matrix[i, j] += 1

    p_o = np.trace(matrix) / n

    row_marginals = matrix.sum(axis=1)
    col_marginals = matrix.sum(axis=0)
    p_e = np.sum(row_marginals * col_marginals) / (n ** 2)

    if abs(1 - p_e) < 1e-10:
        return 1.0 if abs(p_o - 1.0) < 1e-10 else 0.0
    return float((p_o - p_e) / (1 - p_e))


def _weighted_kappa(
    a: np.ndarray, b: np.ndarray, num_categories: int = 5,
) -> float:
    """Compute Cohen's linearly-weighted kappa."""
    n = len(a)
    if n == 0:
        return float("nan")

    matrix = np.zeros((num_categories, num_categories), dtype=np.float64)
    for i, j in zip(a - 1, b - 1):
        if 0 <= i < num_categories and 0 <= j < num_categories:
            matrix[i, j] += 1

    weights = np.zeros((num_categories, num_categories), dtype=np.float64)
    for i in range(num_categories):
        for j in range(num_categories):
            weights[i, j] = abs(i - j) / (num_categories - 1)

    row_m = matrix.sum(axis=1) / n
    col_m = matrix.sum(axis=0) / n
    expected = np.outer(row_m, col_m)

    obs = matrix / n
    num = np.sum(weights * obs)
    den = np.sum(weights * expected)

    if abs(den) < 1e-10:
        return 1.0
    return float(1.0 - num / den)


# =========================================================================
#  csPCa detection AUC
# =========================================================================


def cspc_detection_auc(
    pred_scores: np.ndarray,
    labels: np.ndarray,
) -> dict[str, float]:
    """Compute AUC for clinically significant PCa detection.

    Parameters
    ----------
    pred_scores : np.ndarray
        Continuous prediction scores (e.g. lesion-level ADC values,
        model confidence scores, or detection probabilities).
    labels : np.ndarray
        Binary ground truth (1 = csPCa, 0 = benign/indolent).

    Returns
    -------
    dict[str, float]
        ``auc``, ``sensitivity_at_90spec``, ``specificity_at_90sens``.
    """
    if len(pred_scores) != len(labels):
        raise ValueError("pred_scores and labels must have same length.")
    if len(pred_scores) < 2:
        raise ValueError("Need at least 2 samples for AUC computation.")

    try:
        from sklearn.metrics import roc_auc_score, roc_curve
    except ImportError:
        logger.warning("scikit-learn not installed; computing AUC manually.")
        return {"auc": _manual_auc(pred_scores, labels)}

    auc = float(roc_auc_score(labels, pred_scores))
    fpr, tpr, thresholds = roc_curve(labels, pred_scores)

    sens_at_90spec = float("nan")
    for fp, tp in zip(fpr, tpr):
        if (1 - fp) >= 0.90:
            sens_at_90spec = tp
            break

    spec_at_90sens = float("nan")
    for fp, tp in zip(fpr, tpr):
        if tp >= 0.90:
            spec_at_90sens = 1 - fp
            break

    return {
        "auc": auc,
        "sensitivity_at_90spec": sens_at_90spec,
        "specificity_at_90sens": spec_at_90sens,
    }


def _manual_auc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Compute AUC using the Wilcoxon-Mann-Whitney statistic."""
    pos = scores[labels == 1]
    neg = scores[labels == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    auc = 0.0
    for p in pos:
        auc += np.sum(p > neg) + 0.5 * np.sum(p == neg)
    return float(auc / (len(pos) * len(neg)))


# =========================================================================
#  ADC quantitative accuracy
# =========================================================================


ADC_REFERENCE_RANGES = {
    "PZ_normal": (1500, 2200),
    "TZ_normal": (1200, 1800),
    "PZ_csPCa":  (400, 900),
    "TZ_csPCa":  (500, 1000),
    "PZ_benign_BPH": (1000, 1600),
}


def adc_quantitative_accuracy(
    pred_adc: np.ndarray,
    zone_mask: np.ndarray,
    zone_label: str = "PZ",
    lesion_mask: Optional[np.ndarray] = None,
) -> dict[str, float]:
    """Compare predicted ADC statistics against known reference ranges.

    Parameters
    ----------
    pred_adc : np.ndarray ``[H, W, D]``
        Predicted ADC map (units: ×10⁻⁶ mm²/s).
    zone_mask : np.ndarray ``[H, W, D]``
        Anatomical zone segmentation (non-zero = zone of interest).
    zone_label : str
        ``"PZ"`` or ``"TZ"``.
    lesion_mask : np.ndarray | None
        If provided, also evaluates ADC accuracy within lesion.

    Returns
    -------
    dict[str, float]
        ``mean_adc``, ``std_adc``, ``within_normal_range`` (0/1),
        and optionally ``lesion_mean_adc``, ``lesion_within_range``.
    """
    zone_roi = zone_mask > 0
    if zone_roi.sum() == 0:
        raise ValueError(f"Zone mask for '{zone_label}' is empty.")

    adc_vals = pred_adc[zone_roi].astype(np.float64)
    mean_adc = float(adc_vals.mean())
    std_adc = float(adc_vals.std())

    normal_key = f"{zone_label}_normal"
    lo, hi = ADC_REFERENCE_RANGES.get(normal_key, (0, 99999))
    within_range = 1.0 if lo <= mean_adc <= hi else 0.0

    result: dict[str, float] = {
        "mean_adc": mean_adc,
        "std_adc": std_adc,
        "within_normal_range": within_range,
        "ref_range_low": float(lo),
        "ref_range_high": float(hi),
    }

    if lesion_mask is not None:
        les_roi = (lesion_mask > 0) & zone_roi
        if les_roi.sum() > 0:
            les_vals = pred_adc[les_roi].astype(np.float64)
            result["lesion_mean_adc"] = float(les_vals.mean())
            cspc_key = f"{zone_label}_csPCa"
            lo_l, hi_l = ADC_REFERENCE_RANGES.get(cspc_key, (0, 99999))
            result["lesion_within_range"] = 1.0 if lo_l <= les_vals.mean() <= hi_l else 0.0

    return result


# =========================================================================
#  Gleason / ISUP correlation
# =========================================================================


def gleason_adc_correlation(
    adc_values: np.ndarray,
    gleason_grades: np.ndarray,
) -> dict[str, float]:
    """Compute correlation between ADC values and Gleason grade groups.

    Expects per-lesion data: each entry corresponds to one lesion with
    its mean ADC and associated Gleason grade group (1–5 or ISUP).

    Parameters
    ----------
    adc_values : np.ndarray
        Mean ADC per lesion (×10⁻⁶ mm²/s).
    gleason_grades : np.ndarray
        Gleason grade group (ISUP 1–5) per lesion.

    Returns
    -------
    dict[str, float]
        ``spearman_r``, ``spearman_p``, ``pearson_r``, ``pearson_p``.
    """
    if len(adc_values) != len(gleason_grades):
        raise ValueError("Arrays must have same length.")
    if len(adc_values) < 3:
        raise ValueError("Need at least 3 lesions for correlation.")

    try:
        from scipy.stats import spearmanr, pearsonr
    except ImportError:
        raise ImportError("scipy required for correlation analysis.")

    sp_r, sp_p = spearmanr(adc_values, gleason_grades)
    pe_r, pe_p = pearsonr(adc_values, gleason_grades)

    return {
        "spearman_r": float(sp_r),
        "spearman_p": float(sp_p),
        "pearson_r": float(pe_r),
        "pearson_p": float(pe_p),
    }
