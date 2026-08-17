"""Training pipeline for conditional 3D diffusion model (DDPM/DDIM).

Diffusion training differs from standard regression:
- Loss = MSE between predicted noise and actual noise
- Validation requires multi-step sampling (slow), done less frequently
- DDIM sampling used for faster validation

Run as::

    python -m src.train.train_diffusion --config configs/train_server_diffusion_adc.yaml
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any

import torch
from torch.amp import GradScaler, autocast
from tqdm import tqdm

from src.utils.config import parse_args_with_config
from src.utils.seed import seed_everything
from src.utils.logger import get_logger, setup_tb_writer
from src.utils.checkpoint import save_checkpoint, load_checkpoint

from src.data.dataset import ProstateMRIDataset, build_dataloader
from src.data.transforms import build_train_transforms, build_val_transforms

from src.models.diffusion import GaussianDiffusion3D
from src.eval.metrics_image import compute_mae, compute_psnr, compute_ssim


def _build_diffusion_model(cfg: dict[str, Any]) -> GaussianDiffusion3D:
    return GaussianDiffusion3D.from_config(cfg["model"])


def _build_optimizer(model: torch.nn.Module, cfg: dict[str, Any]) -> torch.optim.Optimizer:
    opt = cfg.get("optimizer", {})
    lr = float(opt.get("lr", 1e-4))
    wd = float(opt.get("weight_decay", 0.0))
    return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)


def _build_scheduler(
    optimizer: torch.optim.Optimizer, cfg: dict[str, Any],
) -> torch.optim.lr_scheduler.LRScheduler | None:
    s = cfg.get("scheduler", {})
    name = s.get("name", "cosine").lower()
    warmup_epochs = int(s.get("warmup_epochs", 0))

    if name == "cosine":
        main_sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=int(s.get("T_max", 200)), eta_min=float(s.get("eta_min", 1e-6)),
        )
    elif name == "none":
        return None
    else:
        main_sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=int(s.get("T_max", 200)), eta_min=float(s.get("eta_min", 1e-6)),
        )

    if warmup_epochs > 0:
        warmup_sched = torch.optim.lr_scheduler.LinearLR(
            optimizer, start_factor=0.01, end_factor=1.0, total_iters=warmup_epochs,
        )
        return torch.optim.lr_scheduler.SequentialLR(
            optimizer, schedulers=[warmup_sched, main_sched], milestones=[warmup_epochs],
        )
    return main_sched


@torch.no_grad()
def validate_diffusion(
    model: GaussianDiffusion3D,
    val_loader: torch.utils.data.DataLoader,
    device: torch.device,
    ddim_steps: int = 50,
    max_batches: int = 10,
    epoch: int = 0,
) -> dict[str, float]:
    """Run DDIM sampling on validation set and compute image metrics."""
    model.eval()
    log = logging.getLogger("diffusion_val")

    all_mae, all_psnr, all_ssim = [], [], []
    n_batches = 0

    for batch in tqdm(val_loader, desc=f"Val epoch {epoch} (DDIM {ddim_steps}s)", leave=False):
        if n_batches >= max_batches:
            break

        inputs = batch["input"].to(device, non_blocking=True)
        targets = batch["target"].to(device, non_blocking=True)

        samples = model.ddim_sample(inputs, ddim_steps=ddim_steps)

        for i in range(samples.shape[0]):
            pred_np = samples[i, 0].cpu().numpy()
            tgt_np = targets[i, 0].cpu().numpy()
            all_mae.append(compute_mae(pred_np, tgt_np))
            all_psnr.append(compute_psnr(pred_np, tgt_np))
            all_ssim.append(compute_ssim(pred_np, tgt_np))

        n_batches += 1

    if len(all_mae) == 0:
        return {"val_mae": float("nan"), "val_psnr": float("nan"), "val_ssim": float("nan")}

    results = {
        "val_mae": sum(all_mae) / len(all_mae),
        "val_psnr": sum(all_psnr) / len(all_psnr),
        "val_ssim": sum(all_ssim) / len(all_ssim),
    }
    log.info("Epoch %03d | MAE=%.5f  PSNR=%.2f dB  SSIM=%.4f",
             epoch, results["val_mae"], results["val_psnr"], results["val_ssim"])
    return results


def train(cfg: dict[str, Any]) -> None:
    """Run diffusion model training."""
    output_dir = Path(cfg["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    log = get_logger("train_diffusion", log_file=output_dir / "train.log")
    log.info("Experiment: %s", cfg.get("experiment_name", "(unnamed)"))

    seed_everything(cfg.get("seed", 42))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info("Device: %s", device)

    task_cfg = cfg["task"]
    manifests = cfg.get("manifests", {})
    data_root = cfg.get("data_root")

    train_ds = ProstateMRIDataset(
        manifest_csv=manifests["train"],
        input_modalities=task_cfg["input_modalities"],
        target_modality=task_cfg["target_modality"],
        transform=build_train_transforms(cfg),
        cfg=cfg, data_root=data_root,
    )
    val_ds = ProstateMRIDataset(
        manifest_csv=manifests["val"],
        input_modalities=task_cfg["input_modalities"],
        target_modality=task_cfg["target_modality"],
        transform=build_val_transforms(cfg),
        cfg=cfg, data_root=data_root,
    )

    train_loader = build_dataloader(train_ds, cfg, shuffle=True)
    val_loader = build_dataloader(val_ds, cfg, shuffle=False)
    log.info("Train: %d cases   Val: %d cases", len(train_ds), len(val_ds))

    model = _build_diffusion_model(cfg).to(device)
    optimizer = _build_optimizer(model, cfg)
    scheduler = _build_scheduler(optimizer, cfg)

    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    log.info("Diffusion model: %.2f M params", n_params)

    train_cfg = cfg.get("training", {})
    use_amp = bool(train_cfg.get("mixed_precision", True)) and device.type == "cuda"
    scaler = GradScaler("cuda", enabled=use_amp) if use_amp else None
    grad_clip = float(train_cfg.get("gradient_clip_norm", 1.0))

    tb = setup_tb_writer(cfg.get("log_dir", output_dir / "logs"), cfg)

    epochs = int(train_cfg.get("epochs", 200))
    val_interval = int(train_cfg.get("val_interval", 20))
    save_interval = int(train_cfg.get("save_interval", 50))

    diff_cfg = cfg["model"].get("diffusion", {})
    ddim_steps = int(diff_cfg.get("ddim_steps", 50))
    val_max_batches = int(train_cfg.get("val_max_batches", 10))

    es_cfg = train_cfg.get("early_stopping", {})
    es_patience = int(es_cfg.get("patience", 50)) if es_cfg.get("enabled", False) else float("inf")
    epochs_no_improve = 0

    best_psnr = -float("inf")
    global_step = 0

    for epoch in range(1, epochs + 1):
        model.train()
        epoch_loss = 0.0
        epoch_samples = 0
        t0 = time.time()

        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{epochs}", leave=False)
        for batch in pbar:
            inputs = batch["input"].to(device, non_blocking=True)
            targets = batch["target"].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            if use_amp:
                with autocast("cuda", enabled=True):
                    loss = model.training_loss(targets, inputs)
                scaler.scale(loss).backward()
                if grad_clip > 0:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss = model.training_loss(targets, inputs)
                loss.backward()
                if grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()

            bs = inputs.shape[0]
            epoch_loss += loss.item() * bs
            epoch_samples += bs
            global_step += 1
            pbar.set_postfix(loss=f"{loss.item():.5f}")

            if tb is not None:
                tb.add_scalar("train/loss_step", loss.item(), global_step)

        avg_loss = epoch_loss / max(epoch_samples, 1)
        lr_now = optimizer.param_groups[0]["lr"]
        elapsed = time.time() - t0
        log.info("Epoch %03d/%03d | loss=%.5f | lr=%.2e | %.1fs", epoch, epochs, avg_loss, lr_now, elapsed)

        if tb is not None:
            tb.add_scalar("train/loss_epoch", avg_loss, epoch)
            tb.add_scalar("train/lr", lr_now, epoch)

        if scheduler is not None:
            scheduler.step()

        if epoch % val_interval == 0:
            val_metrics = validate_diffusion(
                model, val_loader, device,
                ddim_steps=ddim_steps, max_batches=val_max_batches, epoch=epoch,
            )
            if tb is not None:
                for k, v in val_metrics.items():
                    tb.add_scalar(f"val/{k}", v, epoch)

            current_psnr = val_metrics.get("val_psnr", float("nan"))
            if not math.isnan(current_psnr) and current_psnr > best_psnr:
                best_psnr = current_psnr
                epochs_no_improve = 0
                save_checkpoint(
                    output_dir / "best_model.pt", model, optimizer, scheduler,
                    epoch=epoch, best_metric=best_psnr,
                    extra={"val_metrics": val_metrics},
                )
                log.info("  New best val_psnr=%.5f — saved best_model.pt", best_psnr)
            else:
                epochs_no_improve += val_interval
                if epochs_no_improve >= es_patience:
                    log.info("Early stopping at epoch %d (no improvement for %d epochs).",
                             epoch, epochs_no_improve)
                    break

        if epoch % save_interval == 0:
            save_checkpoint(
                output_dir / f"checkpoint_epoch{epoch:04d}.pt",
                model, optimizer, scheduler, epoch=epoch, best_metric=best_psnr,
            )

    save_checkpoint(
        output_dir / "final_model.pt", model, optimizer, scheduler,
        epoch=epochs, best_metric=best_psnr,
    )
    log.info("Training complete. Best val_psnr = %.5f", best_psnr)

    if tb is not None:
        tb.close()


import math


def main() -> None:
    cfg = parse_args_with_config()
    train(cfg)


if __name__ == "__main__":
    main()
