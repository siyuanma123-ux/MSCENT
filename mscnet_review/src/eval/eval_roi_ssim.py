"""Evaluate trained models with full-volume AND ROI-based metrics.

Supports all model architectures: DynUNet, Pix2Pix, ResNet, GAN, Diffusion.

Usage::

    python -m src.eval.eval_roi_ssim \
        --config configs/renji_taskA_dynunet.yaml \
        --checkpoint outputs/renji_taskA_dynunet/best_model.pt \
        --split test
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from tqdm import tqdm

from src.utils.config import load_train_config
from src.utils.seed import seed_everything
from src.utils.checkpoint import load_checkpoint
from src.data.dataset import ProstateMRIDataset, build_dataloader
from src.data.transforms import build_val_transforms

try:
    from skimage.metrics import structural_similarity as ssim_fn
except ImportError:
    print("ERROR: scikit-image required. pip install scikit-image", file=sys.stderr)
    sys.exit(1)

logger = logging.getLogger(__name__)


def _build_model(cfg: dict[str, Any]) -> tuple:
    """Build model from config. Returns (model, is_diffusion, is_gan) tuple."""
    model_cfg = cfg["model"]
    arch = model_cfg.get("architecture", "dynunet")

    if arch in ("pix2pix", "resnet", "plain_conv"):
        from src.models.baselines import build_baseline_model
        return build_baseline_model(model_cfg), False, False

    if arch == "gan":
        from src.models.dynunet_baseline import build_single_task_model
        return build_single_task_model(model_cfg), False, False

    if arch == "conditional_unet3d":
        from src.models.diffusion import GaussianDiffusion3D
        diff_cfg = cfg.get("diffusion", {})
        full_model_cfg = {**model_cfg, "diffusion": diff_cfg}
        return GaussianDiffusion3D.from_config(full_model_cfg), True, False

    if arch == "mscnet_v2":
        from src.models.mscnet_v2 import MSCNetV2
        return MSCNetV2(**{k: v for k, v in model_cfg.items()
                          if k != "architecture"}), False, False

    if arch == "mscnet_v3":
        from src.models.mscnet_v3 import MSCNetV3
        return MSCNetV3(**{k: v for k, v in model_cfg.items()
                          if k != "architecture"}), False, False

    from src.models.dynunet_baseline import build_single_task_model
    return build_single_task_model(model_cfg), False, False


def _ssim_slicewise(pred: np.ndarray, target: np.ndarray,
                    data_range: float, win_size: int = 7,
                    mask: np.ndarray | None = None) -> float:
    """SSIM averaged over axial slices, optionally masked."""
    pred = pred.astype(np.float64)
    target = target.astype(np.float64)

    min_hw = min(pred.shape[0], pred.shape[1])
    eff_win = min(win_size, min_hw)
    if eff_win % 2 == 0:
        eff_win -= 1
    eff_win = max(eff_win, 3)
    if min_hw < eff_win:
        return 0.0

    vals = []
    for z in range(pred.shape[2]):
        p_sl, t_sl = pred[:, :, z], target[:, :, z]

        if mask is not None:
            m_sl = mask[:, :, z]
            if m_sl.sum() < eff_win * eff_win:
                continue

        _, ssim_map = ssim_fn(t_sl, p_sl, data_range=data_range,
                              win_size=eff_win, full=True)

        if mask is not None:
            m_sl = mask[:, :, z].astype(bool)
            if m_sl.sum() == 0:
                continue
            vals.append(float(ssim_map[m_sl].mean()))
        else:
            vals.append(float(ssim_map.mean()))

    return float(np.mean(vals)) if vals else 0.0


def _psnr_masked(pred: np.ndarray, target: np.ndarray,
                 data_range: float, mask: np.ndarray | None = None) -> float:
    pred = pred.astype(np.float64)
    target = target.astype(np.float64)
    if mask is not None:
        m = mask.astype(bool)
        if m.sum() == 0:
            return 0.0
        mse = float(np.mean((pred[m] - target[m]) ** 2))
    else:
        mse = float(np.mean((pred - target) ** 2))
    if mse < 1e-12:
        return 100.0
    return float(10.0 * np.log10(data_range ** 2 / mse))


def _mae_masked(pred: np.ndarray, target: np.ndarray,
                mask: np.ndarray | None = None) -> float:
    pred = pred.astype(np.float64)
    target = target.astype(np.float64)
    if mask is not None:
        m = mask.astype(bool)
        if m.sum() == 0:
            return 0.0
        return float(np.mean(np.abs(pred[m] - target[m])))
    return float(np.mean(np.abs(pred - target)))


def make_body_mask(volume: np.ndarray, threshold: float = 0.02) -> np.ndarray:
    """Create a foreground mask: voxels with intensity above threshold."""
    return (np.abs(volume) > threshold).astype(np.float64)


def make_otsu_mask(volume: np.ndarray) -> np.ndarray:
    """Rough prostate region via Otsu on the middle 60% slices."""
    from skimage.filters import threshold_otsu
    from scipy import ndimage

    d = volume.shape[2]
    z_start, z_end = int(d * 0.2), int(d * 0.8)

    mask = np.zeros_like(volume, dtype=np.float64)
    for z in range(z_start, z_end):
        sl = volume[:, :, z]
        if sl.max() - sl.min() < 1e-6:
            continue
        try:
            thr = threshold_otsu(sl[sl > 0.01]) if (sl > 0.01).sum() > 10 else 0.1
        except ValueError:
            thr = 0.1
        binary = (sl > thr).astype(np.float64)
        labeled, _ = ndimage.label(binary)
        if labeled.max() > 0:
            sizes = ndimage.sum(binary, labeled, range(1, labeled.max() + 1))
            largest = np.argmax(sizes) + 1
            mask[:, :, z] = (labeled == largest).astype(np.float64)

    mask = ndimage.binary_dilation(mask, iterations=2).astype(np.float64)
    return mask


@torch.no_grad()
def evaluate_roi(cfg: dict[str, Any], checkpoint_path: str,
                 split: str = "test") -> dict:
    seed_everything(cfg.get("seed", 42))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    task_cfg = cfg["task"]
    manifests = cfg.get("manifests", {})
    manifest_csv = manifests.get(split)
    if not manifest_csv:
        raise ValueError(f"No manifest for split '{split}'")

    val_transforms = build_val_transforms(cfg)
    dataset = ProstateMRIDataset(
        manifest_csv=manifest_csv,
        input_modalities=task_cfg["input_modalities"],
        target_modality=task_cfg["target_modality"],
        transform=val_transforms,
        cfg=cfg,
        data_root=cfg.get("data_root"),
    )

    loader = build_dataloader(dataset, cfg, shuffle=False)

    model, is_diffusion, is_gan = _build_model(cfg)
    model = model.to(device)
    load_checkpoint(checkpoint_path, model, map_location=device)
    model.eval()

    ddim_steps = cfg.get("diffusion", {}).get("ddim_steps", 50)

    all_results = []
    n_skipped = 0
    pbar = tqdm(total=len(loader), desc=f"Eval ROI ({split})")
    loader_iter = iter(loader)

    while True:
        try:
            batch = next(loader_iter)
        except StopIteration:
            break
        except Exception as e:
            n_skipped += 1
            pbar.update(1)
            logger.warning("Skipped batch (missing file): %s", str(e)[:120])
            continue

        pbar.update(1)
        inputs = batch["input"].to(device, non_blocking=True)
        targets = batch["target"].cpu().float().numpy()
        case_ids = batch["metadata"]["case_id"]

        if is_diffusion:
            preds = model.ddim_sample(inputs, ddim_steps=ddim_steps).clamp(0, 1).cpu().float().numpy()
        elif is_gan:
            out = model(inputs)
            pred_key = "fake" if "fake" in out else "pred"
            preds = out[pred_key].clamp(0, 1).cpu().float().numpy()
        else:
            preds = model(inputs)["pred"].clamp(0, 1).cpu().float().numpy()

        for i, cid in enumerate(case_ids):
            pred_vol = preds[i, 0]
            tgt_vol = targets[i, 0]

            data_range = 1.0  # standard for [0,1]-normalised volumes

            body_mask = make_body_mask(tgt_vol, threshold=0.02)
            try:
                otsu_mask = make_otsu_mask(tgt_vol)
            except Exception:
                otsu_mask = body_mask

            r = {"case_id": cid}

            r["ssim_full"] = _ssim_slicewise(pred_vol, tgt_vol, data_range)
            r["ssim_body"] = _ssim_slicewise(pred_vol, tgt_vol, data_range, mask=body_mask)
            r["ssim_roi"] = _ssim_slicewise(pred_vol, tgt_vol, data_range, mask=otsu_mask)

            r["psnr_full"] = _psnr_masked(pred_vol, tgt_vol, data_range)
            r["psnr_body"] = _psnr_masked(pred_vol, tgt_vol, data_range, mask=body_mask)
            r["psnr_roi"] = _psnr_masked(pred_vol, tgt_vol, data_range, mask=otsu_mask)

            r["mae_full"] = _mae_masked(pred_vol, tgt_vol)
            r["mae_body"] = _mae_masked(pred_vol, tgt_vol, mask=body_mask)
            r["mae_roi"] = _mae_masked(pred_vol, tgt_vol, mask=otsu_mask)

            r["body_voxel_pct"] = float(body_mask.sum() / body_mask.size * 100)
            r["roi_voxel_pct"] = float(otsu_mask.sum() / otsu_mask.size * 100)

            all_results.append(r)

    pbar.close()
    if n_skipped:
        logger.warning("Skipped %d batches due to missing files", n_skipped)

    metrics = {}
    for key in ["ssim_full", "ssim_body", "ssim_roi",
                "psnr_full", "psnr_body", "psnr_roi",
                "mae_full", "mae_body", "mae_roi",
                "body_voxel_pct", "roi_voxel_pct"]:
        vals = [r[key] for r in all_results if key in r]
        if vals:
            metrics[key] = {
                "mean": float(np.mean(vals)),
                "std": float(np.std(vals)),
                "median": float(np.median(vals)),
                "n": len(vals),
            }

    return {"per_case": all_results, "summary": metrics}


def main():
    parser = argparse.ArgumentParser(description="ROI-SSIM evaluation")
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--output", default=None, help="Output JSON path")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    cfg = load_train_config(args.config)
    results = evaluate_roi(cfg, args.checkpoint, args.split)

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w") as f:
            json.dump(results, f, indent=2)
        print(f"\nResults saved to {out_path}")

    s = results["summary"]
    print("\n" + "=" * 70)
    print(f"  {'Metric':<12} {'Full Volume':>14} {'Body Mask':>14} {'ROI (Otsu)':>14}")
    print("-" * 70)
    for m in ["ssim", "psnr", "mae"]:
        full = s.get(f"{m}_full", {})
        body = s.get(f"{m}_body", {})
        roi = s.get(f"{m}_roi", {})
        fmt = ".4f" if m == "mae" else (".2f" if m == "psnr" else ".4f")
        print(f"  {m.upper():<12} "
              f"{full.get('mean', 0):{fmt}} +/- {full.get('std', 0):.4f}  "
              f"{body.get('mean', 0):{fmt}} +/- {body.get('std', 0):.4f}  "
              f"{roi.get('mean', 0):{fmt}} +/- {roi.get('std', 0):.4f}")
    print("-" * 70)
    bp = s.get("body_voxel_pct", {})
    rp = s.get("roi_voxel_pct", {})
    print(f"  Body mask coverage: {bp.get('mean', 0):.1f}% of total volume")
    print(f"  ROI mask coverage:  {rp.get('mean', 0):.1f}% of total volume")
    print("=" * 70)


if __name__ == "__main__":
    main()
