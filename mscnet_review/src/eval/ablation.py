"""Ablation study framework.

Automates running ablation experiments defined in ``configs/ablation.yaml``
and compiles results into a single comparison table for publication.

Each ablation experiment modifies specific components of the base config
(e.g. disabling lesion-aware loss) and trains a model from scratch.
After all experiments complete, metrics are compared.

Usage::

    python -m src.eval.ablation \
        --ablation_config configs/ablation.yaml \
        --base_eval_csv outputs/adc_task/eval_results.csv
"""

from __future__ import annotations

import argparse
import copy
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

logger = logging.getLogger(__name__)


def load_ablation_config(path: str | Path) -> dict[str, Any]:
    """Load the ablation configuration YAML."""
    with open(path) as f:
        return yaml.safe_load(f)


def apply_overrides(base_cfg: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
    """Apply dot-notation overrides to a config dict.

    ``"loss.ssim_weight": 0.0`` sets ``cfg["loss"]["ssim_weight"] = 0.0``.
    """
    cfg = copy.deepcopy(base_cfg)
    for key, value in overrides.items():
        parts = key.split(".")
        d = cfg
        for p in parts[:-1]:
            d = d.setdefault(p, {})
        d[parts[-1]] = value
    return cfg


def generate_ablation_configs(
    ablation_cfg: dict[str, Any],
    base_config_path: str | Path,
) -> list[dict[str, Any]]:
    """Generate per-experiment configs from the ablation definition.

    Returns
    -------
    list[dict]
        Each dict has ``name``, ``description``, and ``config`` (full merged).
    """
    with open(base_config_path) as f:
        base_cfg = yaml.safe_load(f)

    experiments: list[dict[str, Any]] = []
    output_root = ablation_cfg.get("output_dir", "outputs/ablation")

    for exp in ablation_cfg.get("ablation_experiments", []):
        exp_cfg = apply_overrides(base_cfg, exp.get("overrides", {}))
        exp_cfg["output_dir"] = str(Path(output_root) / exp["name"])
        exp_cfg["log_dir"] = str(Path(output_root) / exp["name"] / "logs")
        exp_cfg["experiment_name"] = f"ablation_{exp['name']}"
        experiments.append({
            "name": exp["name"],
            "description": exp.get("description", ""),
            "config": exp_cfg,
        })

    return experiments


def compile_ablation_results(
    experiment_names: list[str],
    eval_csv_paths: dict[str, str | Path],
    metrics: list[str] | None = None,
) -> pd.DataFrame:
    """Compile metrics from multiple ablation experiments into one table.

    Parameters
    ----------
    experiment_names : list[str]
    eval_csv_paths : dict[str, path]
        ``experiment_name → path to eval_results.csv``.
    metrics : list[str] | None

    Returns
    -------
    pd.DataFrame
        Rows = experiments, Columns = metric mean ± std.
    """
    rows: list[dict[str, Any]] = []

    for name in experiment_names:
        csv_path = eval_csv_paths.get(name)
        if csv_path is None or not Path(csv_path).exists():
            logger.warning("Eval CSV not found for experiment '%s'", name)
            continue

        df = pd.read_csv(csv_path)
        row: dict[str, Any] = {"experiment": name}

        if metrics is None:
            metrics = [c for c in df.select_dtypes(include=[np.number]).columns]

        for m in metrics:
            if m in df.columns:
                vals = df[m].dropna()
                row[f"{m}_mean"] = float(vals.mean())
                row[f"{m}_std"] = float(vals.std())

        rows.append(row)

    return pd.DataFrame(rows)


def statistical_comparison(
    baseline_csv: str | Path,
    ablation_csv: str | Path,
    metrics: list[str] | None = None,
) -> pd.DataFrame:
    """Paired statistical comparison between baseline and ablation.

    Uses paired t-test and Wilcoxon signed-rank test on per-case metrics.
    Requires both CSVs to have matching ``case_id`` columns.
    """
    base_df = pd.read_csv(baseline_csv)
    abl_df = pd.read_csv(ablation_csv)

    merged = base_df.merge(abl_df, on="case_id", suffixes=("_base", "_abl"))

    if metrics is None:
        metrics = ["mae", "psnr", "ssim"]

    results: list[dict[str, Any]] = []
    for m in metrics:
        base_col = f"{m}_base"
        abl_col = f"{m}_abl"
        if base_col not in merged.columns or abl_col not in merged.columns:
            continue

        base_vals = merged[base_col].dropna().values
        abl_vals = merged[abl_col].dropna().values
        n = min(len(base_vals), len(abl_vals))
        if n < 3:
            continue

        base_vals = base_vals[:n]
        abl_vals = abl_vals[:n]

        row: dict[str, Any] = {
            "metric": m,
            "baseline_mean": float(base_vals.mean()),
            "ablation_mean": float(abl_vals.mean()),
            "diff_mean": float((abl_vals - base_vals).mean()),
        }

        try:
            from scipy.stats import ttest_rel, wilcoxon
            _, p_t = ttest_rel(base_vals, abl_vals)
            _, p_w = wilcoxon(base_vals, abl_vals)
            row["paired_ttest_p"] = float(p_t)
            row["wilcoxon_p"] = float(p_w)
        except ImportError:
            row["paired_ttest_p"] = float("nan")
            row["wilcoxon_p"] = float("nan")

        results.append(row)

    return pd.DataFrame(results)


def format_for_publication(results_df: pd.DataFrame) -> str:
    """Format ablation results as a LaTeX-ready table string."""
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Ablation Study Results}",
        r"\label{tab:ablation}",
        r"\begin{tabular}{l" + "c" * (len(results_df.columns) - 1) + "}",
        r"\toprule",
    ]

    headers = " & ".join(results_df.columns) + r" \\"
    lines.append(headers)
    lines.append(r"\midrule")

    for _, row in results_df.iterrows():
        vals = []
        for col in results_df.columns:
            v = row[col]
            if isinstance(v, float):
                vals.append(f"{v:.4f}")
            else:
                vals.append(str(v))
        lines.append(" & ".join(vals) + r" \\")

    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Ablation study analysis")
    parser.add_argument("--ablation_config", default="configs/ablation.yaml")
    parser.add_argument("--base_eval_csv", default=None, help="Baseline eval CSV for comparison")
    parser.add_argument("--output_dir", default="outputs/ablation")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    abl_cfg = load_ablation_config(args.ablation_config)
    base_config = abl_cfg.get("base_config", "configs/train_single_task_adc.yaml")

    experiments = generate_ablation_configs(abl_cfg, base_config)
    print(f"Generated {len(experiments)} ablation experiment configs:")
    for exp in experiments:
        print(f"  - {exp['name']}: {exp['description']}")

    eval_csvs = {}
    for exp in experiments:
        eval_csvs[exp["name"]] = str(Path(exp["config"]["output_dir"]) / "eval_results.csv")

    compiled = compile_ablation_results(
        [e["name"] for e in experiments], eval_csvs,
    )
    compiled.to_csv(output_dir / "ablation_compiled.csv", index=False)

    if args.base_eval_csv:
        for exp in experiments:
            abl_eval = eval_csvs[exp["name"]]
            if Path(abl_eval).exists():
                comparison = statistical_comparison(args.base_eval_csv, abl_eval)
                comparison.to_csv(output_dir / f"stat_comparison_{exp['name']}.csv", index=False)

    print(f"\nAblation results saved to {output_dir}")


if __name__ == "__main__":
    main()
