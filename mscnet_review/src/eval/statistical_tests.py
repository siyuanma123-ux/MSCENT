"""Statistical testing utilities for model comparison.

Provides functions commonly needed for Nature-level medical imaging papers:

* Paired and independent statistical tests (t-test, Wilcoxon, Mann-Whitney)
* Multiple comparison correction (Bonferroni, Holm-Bonferroni, FDR)
* Confidence interval computation (bootstrap)
* ICC (intra-class correlation) for reader agreement
* Effect size measures (Cohen's d, Cliff's delta)

All functions return dictionaries with named results for easy tabulation.
"""

from __future__ import annotations

from typing import Any

import numpy as np


def paired_ttest(a: np.ndarray, b: np.ndarray) -> dict[str, float]:
    """Two-sided paired t-test."""
    try:
        from scipy.stats import ttest_rel
        stat, p = ttest_rel(a, b)
        return {"t_stat": float(stat), "p_value": float(p)}
    except ImportError:
        return {"t_stat": float("nan"), "p_value": float("nan")}


def wilcoxon_test(a: np.ndarray, b: np.ndarray) -> dict[str, float]:
    """Wilcoxon signed-rank test (non-parametric paired)."""
    try:
        from scipy.stats import wilcoxon
        stat, p = wilcoxon(a, b)
        return {"w_stat": float(stat), "p_value": float(p)}
    except ImportError:
        return {"w_stat": float("nan"), "p_value": float("nan")}


def mann_whitney(a: np.ndarray, b: np.ndarray) -> dict[str, float]:
    """Mann-Whitney U test (non-parametric independent)."""
    try:
        from scipy.stats import mannwhitneyu
        stat, p = mannwhitneyu(a, b, alternative="two-sided")
        return {"u_stat": float(stat), "p_value": float(p)}
    except ImportError:
        return {"u_stat": float("nan"), "p_value": float("nan")}


def cohens_d(a: np.ndarray, b: np.ndarray) -> float:
    """Cohen's d effect size for independent samples."""
    n_a, n_b = len(a), len(b)
    pooled_var = ((n_a - 1) * a.var() + (n_b - 1) * b.var()) / (n_a + n_b - 2)
    if pooled_var < 1e-12:
        return 0.0
    return float((a.mean() - b.mean()) / np.sqrt(pooled_var))


def cliffs_delta(a: np.ndarray, b: np.ndarray) -> float:
    """Cliff's delta effect size (ordinal)."""
    n_a, n_b = len(a), len(b)
    if n_a == 0 or n_b == 0:
        return float("nan")
    count = sum(
        (1 if ai > bi else (-1 if ai < bi else 0))
        for ai in a for bi in b
    )
    return float(count) / (n_a * n_b)


def bootstrap_ci(
    values: np.ndarray,
    stat_fn: str = "mean",
    n_bootstrap: int = 10000,
    ci: float = 0.95,
    seed: int = 42,
) -> dict[str, float]:
    """Bootstrap confidence interval.

    Parameters
    ----------
    values : np.ndarray
    stat_fn : str
        ``"mean"`` or ``"median"``.
    n_bootstrap : int
    ci : float
        Confidence level (e.g. 0.95 for 95% CI).

    Returns
    -------
    dict[str, float]
        ``point``, ``ci_lower``, ``ci_upper``.
    """
    rng = np.random.RandomState(seed)
    fn = np.mean if stat_fn == "mean" else np.median
    point = float(fn(values))

    boot_stats = np.array([
        fn(rng.choice(values, size=len(values), replace=True))
        for _ in range(n_bootstrap)
    ])

    alpha = (1 - ci) / 2
    return {
        "point": point,
        "ci_lower": float(np.percentile(boot_stats, 100 * alpha)),
        "ci_upper": float(np.percentile(boot_stats, 100 * (1 - alpha))),
    }


def bonferroni_correction(p_values: list[float], alpha: float = 0.05) -> list[dict[str, Any]]:
    """Bonferroni multiple comparison correction."""
    m = len(p_values)
    results: list[dict[str, Any]] = []
    for i, p in enumerate(p_values):
        corrected = min(p * m, 1.0)
        results.append({
            "original_p": p,
            "corrected_p": corrected,
            "significant": corrected < alpha,
        })
    return results


def holm_bonferroni(p_values: list[float], alpha: float = 0.05) -> list[dict[str, Any]]:
    """Holm-Bonferroni step-down correction."""
    m = len(p_values)
    indexed = sorted(enumerate(p_values), key=lambda x: x[1])
    results = [{"original_p": 0.0, "corrected_p": 0.0, "significant": False}] * m

    for rank, (orig_idx, p) in enumerate(indexed):
        corrected = min(p * (m - rank), 1.0)
        results[orig_idx] = {
            "original_p": p,
            "corrected_p": corrected,
            "significant": corrected < alpha,
        }
    return results


def fdr_correction(p_values: list[float], alpha: float = 0.05) -> list[dict[str, Any]]:
    """Benjamini-Hochberg FDR correction."""
    m = len(p_values)
    indexed = sorted(enumerate(p_values), key=lambda x: x[1])
    results = [{}] * m

    for rank, (orig_idx, p) in enumerate(indexed, 1):
        corrected = min(p * m / rank, 1.0)
        results[orig_idx] = {
            "original_p": p,
            "corrected_p": corrected,
            "significant": corrected < alpha,
        }
    return results


def icc_two_way_agreement(
    ratings: np.ndarray,
) -> dict[str, float]:
    """Intra-class correlation coefficient (ICC 2,1 — two-way random, agreement).

    Used for inter-reader agreement in clinical evaluation.

    Parameters
    ----------
    ratings : np.ndarray ``(n_subjects, n_raters)``
        Rating matrix.

    Returns
    -------
    dict[str, float]
        ``icc``, ``f_value``, ``df1``, ``df2``.
    """
    n, k = ratings.shape
    mean_total = ratings.mean()
    ss_total = np.sum((ratings - mean_total) ** 2)

    ss_rows = k * np.sum((ratings.mean(axis=1) - mean_total) ** 2)
    ss_cols = n * np.sum((ratings.mean(axis=0) - mean_total) ** 2)
    ss_error = ss_total - ss_rows - ss_cols

    ms_rows = ss_rows / (n - 1)
    ms_error = ss_error / ((n - 1) * (k - 1))
    ms_cols = ss_cols / (k - 1)

    icc = (ms_rows - ms_error) / (ms_rows + (k - 1) * ms_error + k * (ms_cols - ms_error) / n)
    f_val = ms_rows / ms_error

    return {
        "icc": float(icc),
        "f_value": float(f_val),
        "df1": float(n - 1),
        "df2": float((n - 1) * (k - 1)),
    }
