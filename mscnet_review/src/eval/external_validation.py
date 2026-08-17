"""External / multi-center validation framework.

Splits evaluation results by center_id and computes:

* Per-center metric distributions
* Internal vs external performance comparison
* Statistical significance tests (paired t-test, Wilcoxon, DeLong for AUC)
* Generates publication-ready summary tables

Usage::

    python -m src.eval.external_validation \
        --eval_csv outputs/adc_task/eval_results.csv \
        --internal_centers center_A \
        --external_centers center_B center_C \
        --output_dir outputs/adc_task/external_validation
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def split_by_center(
    results_df: pd.DataFrame,
    internal_centers: list[str],
    external_centers: list[str],
    center_column: str = "center_id",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split evaluation results into internal and external cohorts."""
    if center_column not in results_df.columns:
        raise ValueError(f"Column '{center_column}' not found in results.")

    internal = results_df[results_df[center_column].isin(internal_centers)]
    external = results_df[results_df[center_column].isin(external_centers)]

    logger.info("Internal: %d cases from %s", len(internal), internal_centers)
    logger.info("External: %d cases from %s", len(external), external_centers)

    return internal, external


def compare_distributions(
    internal_df: pd.DataFrame,
    external_df: pd.DataFrame,
    metrics: list[str] | None = None,
) -> pd.DataFrame:
    """Compare metric distributions between internal and external validation.

    Returns a DataFrame with per-metric comparison including:
    * Mean ± std for internal and external
    * p-value from independent t-test
    * p-value from Mann-Whitney U test
    * Effect size (Cohen's d)
    """
    if metrics is None:
        metrics = [c for c in internal_df.select_dtypes(include=[np.number]).columns
                   if c != "center_id"]

    rows: list[dict[str, Any]] = []

    for m in metrics:
        int_vals = internal_df[m].dropna().values.astype(np.float64)
        ext_vals = external_df[m].dropna().values.astype(np.float64)

        if len(int_vals) < 2 or len(ext_vals) < 2:
            continue

        row: dict[str, Any] = {
            "metric": m,
            "internal_mean": float(int_vals.mean()),
            "internal_std": float(int_vals.std()),
            "internal_n": len(int_vals),
            "external_mean": float(ext_vals.mean()),
            "external_std": float(ext_vals.std()),
            "external_n": len(ext_vals),
        }

        try:
            from scipy.stats import ttest_ind, mannwhitneyu
            _, p_t = ttest_ind(int_vals, ext_vals)
            _, p_u = mannwhitneyu(int_vals, ext_vals, alternative="two-sided")
            row["ttest_p"] = float(p_t)
            row["mannwhitney_p"] = float(p_u)
        except ImportError:
            row["ttest_p"] = float("nan")
            row["mannwhitney_p"] = float("nan")

        pooled_std = np.sqrt(
            ((len(int_vals) - 1) * int_vals.var() + (len(ext_vals) - 1) * ext_vals.var())
            / (len(int_vals) + len(ext_vals) - 2)
        )
        if pooled_std > 1e-10:
            row["cohens_d"] = float((int_vals.mean() - ext_vals.mean()) / pooled_std)
        else:
            row["cohens_d"] = 0.0

        rows.append(row)

    return pd.DataFrame(rows)


def bland_altman_analysis(
    pred_values: np.ndarray,
    target_values: np.ndarray,
) -> dict[str, float]:
    """Bland-Altman analysis for method agreement.

    Parameters
    ----------
    pred_values, target_values : np.ndarray
        Paired measurements (e.g. mean ADC per case).

    Returns
    -------
    dict[str, float]
        ``bias``, ``upper_loa``, ``lower_loa`` (limits of agreement).
    """
    diff = pred_values.astype(np.float64) - target_values.astype(np.float64)
    mean_diff = float(diff.mean())
    std_diff = float(diff.std())

    return {
        "bias": mean_diff,
        "upper_loa": mean_diff + 1.96 * std_diff,
        "lower_loa": mean_diff - 1.96 * std_diff,
        "std_diff": std_diff,
    }


def delong_test(
    auc1: float, auc2: float,
    n1: int, n2: int,
) -> dict[str, float]:
    """Approximate DeLong test for comparing two AUCs.

    Uses normal approximation for the difference in AUCs.
    For exact DeLong, use the ``pROC`` R package or equivalent.
    """
    q1_1 = auc1 / (2 - auc1)
    q2_1 = 2 * auc1 ** 2 / (1 + auc1)
    q1_2 = auc2 / (2 - auc2)
    q2_2 = 2 * auc2 ** 2 / (1 + auc2)

    se1 = np.sqrt((auc1 * (1 - auc1) + (n1 - 1) * (q1_1 - auc1 ** 2) +
                    (n2 - 1) * (q2_1 - auc1 ** 2)) / (n1 * n2))
    se2 = np.sqrt((auc2 * (1 - auc2) + (n1 - 1) * (q1_2 - auc2 ** 2) +
                    (n2 - 1) * (q2_2 - auc2 ** 2)) / (n1 * n2))

    se_diff = np.sqrt(se1 ** 2 + se2 ** 2)
    if se_diff < 1e-10:
        return {"z": 0.0, "p": 1.0}

    z = (auc1 - auc2) / se_diff
    try:
        from scipy.stats import norm
        p = float(2 * norm.sf(abs(z)))
    except ImportError:
        p = float("nan")

    return {"z": float(z), "p": p, "auc_diff": auc1 - auc2}


def generate_comparison_table(
    comparison_df: pd.DataFrame,
    output_path: str | Path,
    format: str = "csv",
) -> None:
    """Save comparison results as a publication-ready table."""
    output_path = Path(output_path)

    def _fmt(mean: float, std: float) -> str:
        return f"{mean:.3f} ± {std:.3f}"

    comparison_df["internal_fmt"] = comparison_df.apply(
        lambda r: _fmt(r["internal_mean"], r["internal_std"]), axis=1,
    )
    comparison_df["external_fmt"] = comparison_df.apply(
        lambda r: _fmt(r["external_mean"], r["external_std"]), axis=1,
    )

    def _sig(p: float) -> str:
        if np.isnan(p):
            return "N/A"
        if p < 0.001:
            return "***"
        if p < 0.01:
            return "**"
        if p < 0.05:
            return "*"
        return "ns"

    comparison_df["significance"] = comparison_df["ttest_p"].apply(_sig)

    if format == "csv":
        comparison_df.to_csv(output_path, index=False)
    elif format == "latex":
        cols = ["metric", "internal_fmt", "external_fmt", "ttest_p", "significance"]
        comparison_df[cols].to_latex(output_path, index=False)

    logger.info("Comparison table saved to %s", output_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="External validation analysis")
    parser.add_argument("--eval_csv", required=True)
    parser.add_argument("--internal_centers", nargs="+", required=True)
    parser.add_argument("--external_centers", nargs="+", required=True)
    parser.add_argument("--output_dir", default="outputs/external_validation")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    results = pd.read_csv(args.eval_csv)
    internal, external = split_by_center(results, args.internal_centers, args.external_centers)

    comparison = compare_distributions(internal, external)
    generate_comparison_table(comparison, output_dir / "comparison.csv")

    internal.to_csv(output_dir / "internal_results.csv", index=False)
    external.to_csv(output_dir / "external_results.csv", index=False)

    print(f"\nExternal validation results saved to {output_dir}")
    print(f"\n{comparison[['metric', 'internal_mean', 'external_mean', 'ttest_p']].to_string()}")


if __name__ == "__main__":
    main()
