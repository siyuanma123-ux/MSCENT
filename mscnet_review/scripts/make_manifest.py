#!/usr/bin/env python
"""Build a manifest CSV from a directory of NIfTI case folders.

The script walks ``data_root`` — which contains one sub-directory per
imaging case — and discovers NIfTI files by configurable **glob patterns**.
The output is a CSV manifest that the training pipeline can consume directly.

Usage examples
--------------

Minimal (uses built-in default patterns)::

    python scripts/make_manifest.py \
        --data_root /path/to/nifti_data \
        --output_csv data/manifests/all.csv

With automatic 70/15/15 train/val/test split::

    python scripts/make_manifest.py \
        --data_root /path/to/nifti_data \
        --output_csv data/manifests/all.csv \
        --split_ratios 0.70 0.15 0.15 \
        --seed 42

With custom patterns (JSON string)::

    python scripts/make_manifest.py \
        --data_root /path/to/nifti_data \
        --output_csv data/manifests/all.csv \
        --patterns '{"adc_path": ["*ADC*", "*adc_map*"]}'

Design notes
~~~~~~~~~~~~

*  Patterns are **case-insensitive glob** expressions matched against
   filenames (not full paths) within each case directory.
*  When multiple files match a single pattern group the **first** match
   is used and a warning is logged.
*  The script **never** assumes one rigid naming scheme — you can customise
   patterns per institution / scanner vendor.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("make_manifest")


# =========================================================================
#  Default filename patterns (case-insensitive globs, no extension)
# =========================================================================

DEFAULT_PATTERNS: dict[str, list[str]] = {
    "t2_path": [
        "*t2w*", "*t2_w*", "*T2W*", "*T2_W*",
        "*t2*", "*T2*",
    ],
    "t1_path": [
        "*t1w*", "*t1_w*", "*T1W*", "*T1_W*",
        "*t1*", "*T1*",
    ],
    "dwi_path": [
        "*dwi*", "*DWI*",
        "*diffusion*", "*diff_*",
    ],
    "adc_path": [
        "*adc*", "*ADC*",
        "*apparent_diffusion*",
    ],
    "highb_path": [
        "*highb*", "*HIGHB*", "*high_b*", "*HIGH_B*",
        "*b1400*", "*b1500*", "*b2000*",
        "*computed_dwi*", "*cDWI*",
    ],
    "dce_path": [
        "*dce*", "*DCE*",
        "*dynamic*contrast*",
        "*ktrans*", "*Ktrans*",
    ],
    "prostate_mask_path": [
        "*prostate*mask*", "*prostate_seg*",
        "*gland_mask*", "*gland_seg*",
        "*whole_gland*",
    ],
    "lesion_mask_path": [
        "*lesion*mask*", "*lesion_seg*",
        "*tumor_mask*", "*tumour_mask*",
        "*roi_mask*",
    ],
}

NIFTI_EXTENSIONS = (".nii.gz", ".nii")


# =========================================================================
#  Core helpers
# =========================================================================


def _find_nifti(case_dir: Path, patterns: list[str]) -> Optional[str]:
    """Return the first NIfTI file in *case_dir* matching any glob pattern.

    The search is **case-insensitive** on systems that support it.
    If multiple files match the same pattern group a warning is emitted.

    Parameters
    ----------
    case_dir : Path
    patterns : list[str]
        Glob expressions (without extension).

    Returns
    -------
    str | None
        Path to the matched NIfTI file, or ``None``.
    """
    for pat in patterns:
        for ext in NIFTI_EXTENSIONS:
            matches = sorted(case_dir.glob(pat + ext))
            if matches:
                if len(matches) > 1:
                    logger.debug(
                        "Multiple matches for pattern '%s%s' in %s — using first: %s",
                        pat, ext, case_dir.name, matches[0].name,
                    )
                return str(matches[0])
    return None


def _enumerate_case_dirs(data_root: Path) -> list[Path]:
    """List immediate sub-directories of *data_root* (sorted)."""
    dirs = sorted(
        d for d in data_root.iterdir() if d.is_dir() and not d.name.startswith(".")
    )
    return dirs


# =========================================================================
#  Manifest builder
# =========================================================================


def build_manifest(
    data_root: str | Path,
    patterns: Optional[dict[str, list[str]]] = None,
    relative_paths: bool = True,
) -> pd.DataFrame:
    """Scan *data_root* and return a manifest DataFrame.

    Parameters
    ----------
    data_root : str | Path
        Root directory containing one sub-folder per case.
    patterns : dict | None
        ``column_name → [glob_patterns]``.  Falls back to
        :data:`DEFAULT_PATTERNS` when ``None``.
    relative_paths : bool
        Store paths relative to *data_root* (recommended).

    Returns
    -------
    pd.DataFrame
    """
    data_root = Path(data_root).resolve()
    if not data_root.is_dir():
        raise FileNotFoundError(f"data_root does not exist: {data_root}")
    if patterns is None:
        patterns = DEFAULT_PATTERNS

    case_dirs = _enumerate_case_dirs(data_root)
    if not case_dirs:
        raise RuntimeError(f"No sub-directories found in {data_root}")
    logger.info("Found %d case directories in %s", len(case_dirs), data_root)

    rows: list[dict[str, Optional[str]]] = []
    for case_dir in case_dirs:
        row: dict[str, Optional[str]] = {
            "case_id": case_dir.name,
            "center_id": "",
        }
        for col, pats in patterns.items():
            found = _find_nifti(case_dir, pats)
            if found is not None and relative_paths:
                found = str(Path(found).relative_to(data_root))
            row[col] = found
        row["split"] = ""  # to be filled later
        rows.append(row)

    df = pd.DataFrame(rows)

    # --- summary ----------------------------------------------------------
    n_total = len(df)
    coverage: dict[str, int] = {}
    for col in patterns:
        n_found = int(df[col].notna().sum())
        coverage[col] = n_found
    logger.info("Modality coverage out of %d cases:", n_total)
    for col, n in coverage.items():
        logger.info("  %-25s %d / %d  (%.0f%%)", col, n, n_total, 100.0 * n / n_total)

    return df


# =========================================================================
#  Train / val / test splitter
# =========================================================================


def assign_splits(
    df: pd.DataFrame,
    ratios: tuple[float, float, float] = (0.70, 0.15, 0.15),
    seed: int = 42,
) -> pd.DataFrame:
    """Randomly assign each row a ``split`` value.

    Parameters
    ----------
    df : pd.DataFrame
        Manifest (``split`` column must exist).
    ratios : tuple[float, float, float]
        ``(train, val, test)`` fractions (must sum to ≈ 1).
    seed : int

    Returns
    -------
    pd.DataFrame
        Same frame with ``split`` column filled in.
    """
    rng = np.random.default_rng(seed)
    n = len(df)
    indices = rng.permutation(n)

    n_train = int(round(ratios[0] * n))
    n_val = int(round(ratios[1] * n))

    splits = np.empty(n, dtype=object)
    splits[indices[:n_train]] = "train"
    splits[indices[n_train : n_train + n_val]] = "val"
    splits[indices[n_train + n_val :]] = "test"

    df = df.copy()
    df["split"] = splits
    logger.info(
        "Split assignment: train=%d  val=%d  test=%d",
        (splits == "train").sum(),
        (splits == "val").sum(),
        (splits == "test").sum(),
    )
    return df


def write_split_csvs(
    df: pd.DataFrame,
    output_dir: str | Path,
) -> None:
    """Write separate CSVs for each split.

    Creates ``train.csv``, ``val.csv``, ``test.csv`` inside *output_dir*.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for split_name in ("train", "val", "test"):
        sub = df[df["split"] == split_name].reset_index(drop=True)
        out_path = output_dir / f"{split_name}.csv"
        sub.to_csv(out_path, index=False)
        logger.info("  %s → %s  (%d cases)", split_name, out_path, len(sub))


# =========================================================================
#  CLI
# =========================================================================


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build a manifest CSV from a directory of NIfTI case folders.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--data_root", type=str, required=True,
        help="Root directory containing one sub-folder per case",
    )
    parser.add_argument(
        "--output_csv", type=str, required=True,
        help="Path for the output CSV (e.g. data/manifests/all.csv)",
    )
    parser.add_argument(
        "--patterns", type=str, default=None,
        help=(
            'Optional JSON string of custom patterns.  '
            'Example: \'{"adc_path": ["*ADC*", "*adc_map*"]}\'. '
            'Merged on top of the built-in defaults.'
        ),
    )
    parser.add_argument(
        "--absolute", action="store_true",
        help="Store absolute paths instead of relative paths",
    )
    parser.add_argument(
        "--split_ratios", type=float, nargs=3, default=None,
        metavar=("TRAIN", "VAL", "TEST"),
        help="Random train/val/test split ratios (e.g. 0.70 0.15 0.15)",
    )
    parser.add_argument(
        "--split_output_dir", type=str, default=None,
        help=(
            "Directory for per-split CSV files (train.csv, val.csv, test.csv). "
            "Defaults to the parent directory of --output_csv."
        ),
    )
    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()

    # --- custom patterns (merged on top of defaults) ----------------------
    patterns = dict(DEFAULT_PATTERNS)
    if args.patterns:
        try:
            custom = json.loads(args.patterns)
        except json.JSONDecodeError as exc:
            logger.error("Invalid JSON in --patterns: %s", exc)
            sys.exit(1)
        patterns.update(custom)

    # --- build manifest ---------------------------------------------------
    df = build_manifest(
        args.data_root,
        patterns=patterns,
        relative_paths=not args.absolute,
    )

    # --- optional split assignment ----------------------------------------
    if args.split_ratios is not None:
        ratios = tuple(args.split_ratios)
        if abs(sum(ratios) - 1.0) > 0.01:
            logger.error("--split_ratios must sum to ~1.0, got %.3f", sum(ratios))
            sys.exit(1)
        df = assign_splits(df, ratios=ratios, seed=args.seed)  # type: ignore[arg-type]

        split_dir = args.split_output_dir or str(Path(args.output_csv).parent)
        write_split_csvs(df, split_dir)

    # --- write combined manifest ------------------------------------------
    out = Path(args.output_csv)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    logger.info("Combined manifest → %s  (%d cases)", out, len(df))


if __name__ == "__main__":
    main()
