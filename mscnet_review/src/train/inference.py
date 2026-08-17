"""Inference pipeline: predict missing MRI sequences and save NIfTI files.

Loads a trained checkpoint, runs the model over a manifest split (default
``test``), and writes per-case predicted volumes (and optional uncertainty
maps) as ``.nii.gz`` files.

Usage::

    python -m src.train.inference \
        --config  configs/train_single_task_adc.yaml \
        --checkpoint outputs/adc_task/best_model.pt \
        --output_dir outputs/adc_task/predictions

    # or for the val split:
    python -m src.train.inference \
        --config  configs/train_single_task_adc.yaml \
        --checkpoint outputs/adc_task/best_model.pt \
        --output_dir outputs/adc_task/val_predictions \
        --split val
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any

import numpy as np
import torch
from tqdm import tqdm

from src.utils.config import load_train_config
from src.utils.seed import seed_everything
from src.utils.logger import get_logger
from src.utils.checkpoint import load_checkpoint

from src.data.dataset import ProstateMRIDataset, build_dataloader
from src.data.transforms import build_val_transforms
from src.data.io_utils import save_nifti, load_nifti_nibabel

from src.models.dynunet_baseline import build_single_task_model

logger = logging.getLogger(__name__)


# =========================================================================
#  CLI
# =========================================================================


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Inference for prostate MRI completion")
    p.add_argument("--config", type=str, required=True, help="YAML config path")
    p.add_argument("--checkpoint", type=str, required=True, help="Model checkpoint path")
    p.add_argument("--output_dir", type=str, required=True, help="Directory for output NIfTIs")
    p.add_argument(
        "--split", type=str, default="test",
        help="Manifest split to run on (train | val | test)",
    )
    return p.parse_args()


# =========================================================================
#  Core inference
# =========================================================================


@torch.no_grad()
def run_inference(
    cfg: dict[str, Any],
    checkpoint_path: str,
    output_dir: str,
    split: str = "test",
) -> None:
    """Run inference and save predicted NIfTI volumes.

    Parameters
    ----------
    cfg : dict
        Fully merged configuration.
    checkpoint_path : str
        Path to the model checkpoint (``.pt``).
    output_dir : str
        Destination directory for predicted ``.nii.gz`` files.
    split : str
        Which manifest split to use.
    """
    log = get_logger("inference")
    seed_everything(cfg.get("seed", 42))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info("Device: %s", device)

    task_cfg = cfg["task"]
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    # ---- dataset --------------------------------------------------------
    manifests = cfg.get("manifests", {})
    manifest_csv = manifests.get(split)
    if manifest_csv is None:
        raise ValueError(f"No manifest configured for split '{split}'")

    val_transforms = build_val_transforms(cfg)
    dataset = ProstateMRIDataset(
        manifest_csv=manifest_csv,
        input_modalities=task_cfg["input_modalities"],
        target_modality=task_cfg["target_modality"],
        transform=val_transforms,
        cfg=cfg,
        data_root=cfg.get("data_root"),
    )

    # batch_size=1 for inference to handle per-case affines correctly
    loader = build_dataloader(dataset, cfg, shuffle=False)

    # ---- model ----------------------------------------------------------
    model = build_single_task_model(cfg["model"]).to(device)
    ckpt = load_checkpoint(checkpoint_path, model, map_location=device)
    model.eval()
    log.info(
        "Loaded checkpoint from epoch %d  (best_metric=%.5f)",
        ckpt.get("epoch", -1),
        ckpt.get("best_metric", float("nan")),
    )

    # ---- predict --------------------------------------------------------
    log.info("Running inference on %d cases (%s split) …", len(dataset), split)
    n_saved = 0

    for batch in tqdm(loader, desc="Inference"):
        inputs = batch["input"].to(device, non_blocking=True)
        case_ids: list[str] = batch["metadata"]["case_id"]
        ref_paths: list[str] = batch["metadata"]["ref_path"]

        out = model(inputs)
        preds = out["pred"].cpu().float().numpy()
        log_vars = out.get("log_var")
        if log_vars is not None:
            log_vars = log_vars.cpu().float().numpy()

        for i, (cid, rp) in enumerate(zip(case_ids, ref_paths)):
            # Recover the affine from the reference NIfTI
            try:
                _, affine, _ = load_nifti_nibabel(rp)
            except (FileNotFoundError, RuntimeError):
                log.warning("Cannot read reference affine for %s — using identity.", cid)
                affine = np.eye(4, dtype=np.float64)

            # Prediction
            pred_vol = preds[i, 0]  # (H, W, D)
            save_nifti(pred_vol, affine, out_path / f"{cid}_pred.nii.gz")

            # Uncertainty map (if model has uncertainty head)
            if log_vars is not None:
                unc_vol = log_vars[i, 0]
                save_nifti(unc_vol, affine, out_path / f"{cid}_uncertainty.nii.gz")

            n_saved += 1

    log.info("Inference complete — %d predictions saved to %s", n_saved, out_path)


# =========================================================================
#  Entry point
# =========================================================================


def main() -> None:
    args = _parse_args()
    cfg = load_train_config(args.config)
    run_inference(cfg, args.checkpoint, args.output_dir, args.split)


if __name__ == "__main__":
    main()
