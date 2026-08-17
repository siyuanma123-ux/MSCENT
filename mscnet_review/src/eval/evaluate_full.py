"""Full evaluation pipeline: image-level + lesion-level + clinical proxy.

Runs all metrics on a set of predicted NIfTI volumes and compiles a
per-case result table (CSV) and a summary statistics table.

Usage::

    python -m src.eval.evaluate_full \
        --pred_dir outputs/adc_task/predictions \
        --manifest data/manifests/test.csv \
        --target_modality adc \
        --output_csv outputs/adc_task/eval_results.csv
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd

from src.data.io_utils import load_nifti_nibabel
from src.eval.metrics_image import (
    compute_mae, compute_rmse, compute_nrmse, compute_psnr, compute_ssim,
)
from src.eval.metrics_lesion import (
    lesion_mae, lesion_mean_intensity_bias, lesion_min_intensity_bias,
    contrast_recovery_ratio, lesion_boundary_dice, lesion_center_shift,
    lesion_preservation_index, lesion_snr, lesion_cnr,
)

logger = logging.getLogger(__name__)


def evaluate_case(
    pred_path: str | Path,
    target_path: str | Path,
    lesion_mask_path: Optional[str | Path] = None,
    prostate_mask_path: Optional[str | Path] = None,
    spacing: tuple[float, float, float] = (0.5, 0.5, 3.0),
) -> dict[str, float]:
    """Compute all metrics for a single case.

    Returns
    -------
    dict[str, float]
        Metric name → value.
    """
    pred, _, _ = load_nifti_nibabel(str(pred_path))
    target, _, _ = load_nifti_nibabel(str(target_path))

    pred = pred.astype(np.float64)
    target = target.astype(np.float64)

    results: dict[str, float] = {
        "mae": compute_mae(pred, target),
        "rmse": compute_rmse(pred, target),
        "nrmse": compute_nrmse(pred, target),
        "psnr": compute_psnr(pred, target),
        "ssim": compute_ssim(pred, target),
    }

    if lesion_mask_path is not None and Path(lesion_mask_path).is_file():
        lmask, _, _ = load_nifti_nibabel(str(lesion_mask_path))
        lmask = (lmask > 0.5).astype(np.float64)

        pmask: Optional[np.ndarray] = None
        if prostate_mask_path is not None and Path(prostate_mask_path).is_file():
            pmask, _, _ = load_nifti_nibabel(str(prostate_mask_path))
            pmask = (pmask > 0.5).astype(np.float64)

        results["lesion_mae"] = lesion_mae(pred, target, lmask)
        results["lesion_mean_bias"] = lesion_mean_intensity_bias(pred, target, lmask)
        results["lesion_min_bias"] = lesion_min_intensity_bias(pred, target, lmask)
        results["crr"] = contrast_recovery_ratio(pred, target, lmask, pmask)
        results["boundary_dice"] = lesion_boundary_dice(pred, target, lmask)
        results["center_shift_mm"] = lesion_center_shift(pred, target, lmask, spacing)
        results["lpi"] = lesion_preservation_index(pred, target, lmask, pmask, spacing)
        results["lesion_snr_pred"] = lesion_snr(pred, lmask)
        results["lesion_snr_target"] = lesion_snr(target, lmask)
        results["lesion_cnr_pred"] = lesion_cnr(pred, lmask, pmask)
        results["lesion_cnr_target"] = lesion_cnr(target, lmask, pmask)

    return results


def evaluate_dataset(
    pred_dir: str | Path,
    manifest_csv: str | Path,
    target_modality: str,
    modality_columns: dict[str, str] | None = None,
    data_root: str | None = None,
    spacing: tuple[float, float, float] = (0.5, 0.5, 3.0),
) -> pd.DataFrame:
    """Evaluate all cases in a manifest and return a DataFrame.

    Parameters
    ----------
    pred_dir : path
        Directory containing ``{case_id}_pred.nii.gz`` files.
    manifest_csv : path
        CSV with ``case_id`` and modality path columns.
    target_modality : str
        Column key for the ground-truth target modality.
    modality_columns : dict | None
        Mapping ``modality_key → csv_column_name``.
    data_root : str | None
        Root to resolve relative paths in manifest.

    Returns
    -------
    pd.DataFrame
    """
    pred_dir = Path(pred_dir)
    df = pd.read_csv(manifest_csv)

    if modality_columns is None:
        modality_columns = {
            "t2": "t2_path", "t1": "t1_path", "dwi": "dwi_path",
            "adc": "adc_path", "highb": "highb_path", "dce": "dce_path",
            "prostate_mask": "prostate_mask_path", "lesion_mask": "lesion_mask_path",
        }

    target_col = modality_columns.get(target_modality, f"{target_modality}_path")
    lesion_col = modality_columns.get("lesion_mask", "lesion_mask_path")
    prostate_col = modality_columns.get("prostate_mask", "prostate_mask_path")

    rows: list[dict[str, Any]] = []
    for _, row in df.iterrows():
        cid = str(row["case_id"])
        pred_path = pred_dir / f"{cid}_pred.nii.gz"
        if not pred_path.exists():
            logger.warning("Prediction not found for %s, skipping.", cid)
            continue

        target_path = row.get(target_col)
        if pd.isna(target_path):
            continue
        if data_root:
            target_path = str(Path(data_root) / target_path)

        lesion_path = row.get(lesion_col) if lesion_col in df.columns else None
        if lesion_path is not None and pd.notna(lesion_path):
            if data_root:
                lesion_path = str(Path(data_root) / lesion_path)
        else:
            lesion_path = None

        prostate_path = row.get(prostate_col) if prostate_col in df.columns else None
        if prostate_path is not None and pd.notna(prostate_path):
            if data_root:
                prostate_path = str(Path(data_root) / prostate_path)
        else:
            prostate_path = None

        try:
            metrics = evaluate_case(pred_path, target_path, lesion_path, prostate_path, spacing)
            metrics["case_id"] = cid
            if "center_id" in df.columns:
                metrics["center_id"] = row["center_id"]
            rows.append(metrics)
        except Exception as exc:
            logger.error("Failed to evaluate %s: %s", cid, exc)

    return pd.DataFrame(rows)


def compute_summary_statistics(results_df: pd.DataFrame) -> pd.DataFrame:
    """Compute mean, std, median, IQR for each metric."""
    numeric_cols = results_df.select_dtypes(include=[np.number]).columns
    summary: dict[str, dict[str, float]] = {}
    for col in numeric_cols:
        vals = results_df[col].dropna()
        summary[col] = {
            "mean": float(vals.mean()),
            "std": float(vals.std()),
            "median": float(vals.median()),
            "q25": float(vals.quantile(0.25)),
            "q75": float(vals.quantile(0.75)),
            "n": len(vals),
        }
    return pd.DataFrame(summary).T


def main() -> None:
    parser = argparse.ArgumentParser(description="Full evaluation pipeline")
    parser.add_argument("--pred_dir", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--target_modality", required=True)
    parser.add_argument("--data_root", default=None)
    parser.add_argument("--output_csv", default="eval_results.csv")
    args = parser.parse_args()

    results = evaluate_dataset(
        args.pred_dir, args.manifest, args.target_modality, data_root=args.data_root,
    )
    results.to_csv(args.output_csv, index=False)

    summary = compute_summary_statistics(results)
    summary_path = args.output_csv.replace(".csv", "_summary.csv")
    summary.to_csv(summary_path)

    print(f"\nResults saved to {args.output_csv}")
    print(f"Summary saved to {summary_path}")
    print(f"\n{summary}")


if __name__ == "__main__":
    main()
