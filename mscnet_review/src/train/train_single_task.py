"""End-to-end single-task training pipeline for prostate MRI completion.

Fully config-driven.  Run as::

    # Single GPU
    python -m src.train.train_single_task --config configs/xxx.yaml

    # Multi-GPU DDP
    torchrun --nproc_per_node=5 -m src.train.train_single_task --config configs/xxx.yaml

Supports:

* DDP multi-GPU distributed training
* AMP mixed-precision
* Gradient clipping
* Cosine / step / plateau LR scheduling
* Periodic validation with image-level metrics
* Best-model checkpointing by val loss
* Early stopping
* TensorBoard / W&B logging
* CLI overrides
"""

from __future__ import annotations

import logging
import os
import time
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.amp import GradScaler, autocast
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data.distributed import DistributedSampler
from tqdm import tqdm

from src.utils.config import parse_args_with_config
from src.utils.seed import seed_everything
from src.utils.logger import get_logger, setup_tb_writer
from src.utils.checkpoint import save_checkpoint

from src.data.dataset import ProstateMRIDataset, build_dataloader
from src.data.transforms import build_train_transforms, build_val_transforms

from src.models.losses import build_loss_function
from src.train.validate import validate_one_epoch
from src.utils.checkpoint import load_checkpoint


def _is_distributed() -> bool:
    return dist.is_available() and dist.is_initialized()


def _get_rank() -> int:
    return dist.get_rank() if _is_distributed() else 0


def _get_world_size() -> int:
    return dist.get_world_size() if _is_distributed() else 1


def _is_main_process() -> bool:
    return _get_rank() == 0


def _setup_distributed() -> torch.device:
    """Initialise the DDP process group and return the local device."""
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend="nccl", init_method="env://")
    return torch.device("cuda", local_rank)


def _cleanup_distributed() -> None:
    if _is_distributed():
        dist.destroy_process_group()


def _build_model(cfg: dict[str, Any]) -> torch.nn.Module:
    """Build the appropriate single-task model based on architecture config."""
    arch = cfg["model"].get("architecture", "dynunet")
    if arch == "dynunet":
        from src.models.dynunet_baseline import build_single_task_model
        return build_single_task_model(cfg["model"])
    elif arch == "pix2pix":
        from src.models.baselines import Pix2Pix3DGenerator
        return Pix2Pix3DGenerator(
            cfg["model"]["in_channels"], cfg["model"].get("out_channels", 1),
            base_filters=cfg["model"].get("base_filters", 64),
            n_down=cfg["model"].get("n_down", 4),
        )
    elif arch == "resnet":
        from src.models.baselines import ResNetGenerator3D
        return ResNetGenerator3D(
            cfg["model"]["in_channels"], cfg["model"].get("out_channels", 1),
        )
    elif arch == "plain_conv":
        from src.models.baselines import PlainConvRegressor
        return PlainConvRegressor(
            cfg["model"]["in_channels"], cfg["model"].get("out_channels", 1),
        )
    elif arch == "mscnet_v2":
        from src.models.mscnet_v2 import MSCNetV2
        return MSCNetV2.from_config(cfg["model"])
    elif arch == "mscnet_v3":
        from src.models.mscnet_v3 import MSCNetV3
        return MSCNetV3.from_config(cfg["model"])
    raise ValueError(f"Unknown architecture: {arch}")


def _build_optimizer(model: torch.nn.Module, cfg: dict[str, Any]) -> torch.optim.Optimizer:
    opt = cfg.get("optimizer", {})
    name = opt.get("name", "adamw").lower()
    lr = float(opt.get("lr", 1e-4))
    wd = float(opt.get("weight_decay", 1e-5))

    if name == "adamw":
        return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    if name == "adam":
        return torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    if name == "sgd":
        return torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=wd)
    raise ValueError(f"Unsupported optimizer: {name}")


def _build_scheduler(
    optimizer: torch.optim.Optimizer, cfg: dict[str, Any],
) -> torch.optim.lr_scheduler.LRScheduler | None:
    s = cfg.get("scheduler", {})
    name = s.get("name", "cosine").lower()
    warmup_epochs = int(s.get("warmup_epochs", 0))

    if name == "cosine":
        main_sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=int(s.get("T_max", 300)), eta_min=float(s.get("eta_min", 1e-6)),
        )
    elif name == "step":
        main_sched = torch.optim.lr_scheduler.StepLR(
            optimizer, step_size=int(s.get("step_size", 100)), gamma=float(s.get("gamma", 0.5)),
        )
    elif name == "plateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=float(s.get("factor", 0.5)),
            patience=int(s.get("patience", 20)),
        )
    elif name == "none":
        return None
    else:
        raise ValueError(f"Unsupported scheduler: {name}")

    if warmup_epochs > 0:
        warmup_sched = torch.optim.lr_scheduler.LinearLR(
            optimizer, start_factor=0.01, end_factor=1.0, total_iters=warmup_epochs,
        )
        return torch.optim.lr_scheduler.SequentialLR(
            optimizer, schedulers=[warmup_sched, main_sched], milestones=[warmup_epochs],
        )
    return main_sched


def train(cfg: dict[str, Any]) -> None:
    """Run the full single-task training procedure (single or multi-GPU)."""
    use_ddp = int(os.environ.get("WORLD_SIZE", 1)) > 1

    if use_ddp:
        device = _setup_distributed()
        rank = _get_rank()
        world_size = _get_world_size()
    else:
        rank = 0
        world_size = 1
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")

    is_main = (rank == 0)

    output_dir = Path(cfg["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    import sys
    if is_main:
        print(f"[DDP] Rank {rank}, World {world_size}, Device {device}", flush=True)
        sys.stdout.flush()

    log = get_logger("train_single", log_file=output_dir / "train.log") if is_main else logging.getLogger("train_single_worker")
    if not is_main:
        log.setLevel(logging.WARNING)

    log.info("Experiment: %s", cfg.get("experiment_name", "(unnamed)"))
    log.info("Device: %s  |  World size: %d  |  Rank: %d", device, world_size, rank)

    seed_everything(cfg.get("seed", 42) + rank)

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

    train_sampler = DistributedSampler(train_ds, num_replicas=world_size, rank=rank, shuffle=True) if use_ddp else None
    train_loader = build_dataloader(train_ds, cfg, shuffle=(not use_ddp), sampler=train_sampler)
    val_loader = build_dataloader(val_ds, cfg, shuffle=False)
    log.info("Train: %d cases   Val: %d cases", len(train_ds), len(val_ds))

    model = _build_model(cfg).to(device)
    log.info("Model moved to %s", device)

    use_dp = False
    if use_ddp:
        model = DDP(model, device_ids=[device.index], find_unused_parameters=True)
    elif torch.cuda.device_count() > 1 and cfg.get("training", {}).get("multi_gpu", False):
        gpu_ids = list(range(torch.cuda.device_count()))
        log.info("Using DataParallel on GPUs: %s", gpu_ids)
        model = torch.nn.DataParallel(model, device_ids=gpu_ids)
        use_dp = True
    raw_model = model.module if (use_ddp or use_dp) else model

    loss_fn = build_loss_function(cfg["loss"]).to(device)
    optimizer = _build_optimizer(raw_model, cfg)
    scheduler = _build_scheduler(optimizer, cfg)

    n_params = sum(p.numel() for p in raw_model.parameters()) / 1e6
    log.info("Model: %s  params=%.2fM", cfg["model"].get("architecture", "dynunet"), n_params)

    train_cfg = cfg.get("training", {})
    use_amp = bool(train_cfg.get("mixed_precision", True)) and device.type == "cuda"
    scaler = GradScaler("cuda", enabled=use_amp) if use_amp else None
    grad_clip = float(train_cfg.get("gradient_clip_norm", 0.0))

    tb = setup_tb_writer(cfg.get("log_dir", output_dir / "logs"), cfg) if is_main else None

    epochs = int(train_cfg.get("epochs", 300))
    val_interval = int(train_cfg.get("val_interval", 5))
    save_interval = int(train_cfg.get("save_interval", 50))

    es_cfg = train_cfg.get("early_stopping", {})
    es_patience = int(es_cfg.get("patience", 50)) if es_cfg.get("enabled", False) else float("inf")
    es_metric = es_cfg.get("metric", "val_loss")
    es_mode = "max" if es_metric in ("val_psnr", "val_ssim") else "min"
    epochs_no_improve = 0

    best_val_loss = float("inf")
    best_es_metric = -float("inf") if es_mode == "max" else float("inf")
    global_step = 0
    start_epoch = 1
    nan_consecutive = 0
    NAN_RECOVERY_THRESHOLD = 50

    resume_path = cfg.get("resume")
    if resume_path:
        log.info("Resuming from checkpoint: %s", resume_path)
        ckpt = load_checkpoint(resume_path, raw_model, optimizer=None, scheduler=None, map_location=device)
        if not cfg.get("resume_reset_epoch", False):
            start_epoch = ckpt.get("epoch", 0) + 1
        log.info("Loaded weights from epoch %d (starting at epoch %d)", ckpt.get("epoch", 0), start_epoch)

    for epoch in range(start_epoch, epochs + 1):
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)

        model.train()
        epoch_loss = 0.0
        epoch_samples = 0
        t0 = time.time()

        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{epochs}", leave=False, disable=(not is_main))
        for batch in pbar:
            inputs = batch["input"].to(device, non_blocking=True)
            targets = batch["target"].to(device, non_blocking=True)
            lesion_mask = batch.get("lesion_mask")
            if lesion_mask is not None:
                lesion_mask = lesion_mask.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            if use_amp:
                with autocast("cuda", enabled=True):
                    out = model(inputs)
                    pred = out["pred"].clamp(0, 1)
                    log_var = out.get("log_var")
                    loss_dict = loss_fn(pred, targets, lesion_mask=lesion_mask, log_var=log_var)
                    loss = loss_dict["total"]
                    ds_weight = float(cfg.get("training", {}).get("ds_weight", 0.3))
                    for ds_key in ("ds1", "ds2"):
                        if ds_key in out:
                            ds_loss = F.l1_loss(out[ds_key], targets)
                            loss = loss + ds_weight * ds_loss
                if torch.isnan(loss) or torch.isinf(loss):
                    nan_consecutive += 1
                    if nan_consecutive <= 3:
                        log.warning("NaN/Inf loss at step %d (consecutive=%d)", global_step, nan_consecutive)
                    if nan_consecutive >= NAN_RECOVERY_THRESHOLD:
                        ckpt_path = output_dir / "best_model.pt"
                        if ckpt_path.exists():
                            log.warning("NaN persisted for %d batches — restoring best checkpoint", nan_consecutive)
                            ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
                            raw_model.load_state_dict(ckpt["model_state_dict"])
                            nan_consecutive = 0
                        else:
                            log.error("NaN persisted but no checkpoint to restore — stopping")
                            if use_ddp:
                                _cleanup_distributed()
                            return
                    optimizer.zero_grad(set_to_none=True)
                    global_step += 1
                    continue
                nan_consecutive = 0
                scaler.scale(loss).backward()
                if grad_clip > 0:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                scaler.step(optimizer)
                scaler.update()
            else:
                out = model(inputs)
                pred = out["pred"].clamp(0, 1)
                log_var = out.get("log_var")
                loss_dict = loss_fn(pred, targets, lesion_mask=lesion_mask, log_var=log_var)
                loss = loss_dict["total"]
                ds_weight = float(cfg.get("training", {}).get("ds_weight", 0.3))
                for ds_key in ("ds1", "ds2"):
                    if ds_key in out:
                        ds_loss = F.l1_loss(out[ds_key], targets)
                        loss = loss + ds_weight * ds_loss
                if torch.isnan(loss) or torch.isinf(loss):
                    nan_consecutive += 1
                    if nan_consecutive <= 3:
                        log.warning("NaN/Inf loss at step %d (consecutive=%d)", global_step, nan_consecutive)
                    if nan_consecutive >= NAN_RECOVERY_THRESHOLD:
                        ckpt_path = output_dir / "best_model.pt"
                        if ckpt_path.exists():
                            log.warning("NaN persisted for %d batches — restoring best checkpoint", nan_consecutive)
                            ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
                            raw_model.load_state_dict(ckpt["model_state_dict"])
                            nan_consecutive = 0
                        else:
                            log.error("NaN persisted but no checkpoint to restore — stopping")
                            if use_ddp:
                                _cleanup_distributed()
                            return
                    optimizer.zero_grad(set_to_none=True)
                    global_step += 1
                    continue
                nan_consecutive = 0
                loss.backward()
                if grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()

            bs = inputs.shape[0]
            epoch_loss += loss.item() * bs
            epoch_samples += bs
            global_step += 1

            if is_main:
                pbar.set_postfix(loss=f"{loss.item():.5f}")

            if tb is not None:
                tb.add_scalar("train/loss_step", loss.item(), global_step)

        if use_ddp:
            loss_tensor = torch.tensor([epoch_loss, float(epoch_samples)], device=device)
            dist.all_reduce(loss_tensor, op=dist.ReduceOp.SUM)
            epoch_loss = loss_tensor[0].item()
            epoch_samples = int(loss_tensor[1].item())

        avg_loss = epoch_loss / max(epoch_samples, 1)
        lr_now = optimizer.param_groups[0]["lr"]
        elapsed = time.time() - t0

        if is_main:
            log.info("Epoch %03d/%03d | loss=%.5f | lr=%.2e | %.1fs", epoch, epochs, avg_loss, lr_now, elapsed)

        if tb is not None:
            tb.add_scalar("train/loss_epoch", avg_loss, epoch)
            tb.add_scalar("train/lr", lr_now, epoch)

        if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
            scheduler.step(avg_loss)
        elif scheduler is not None:
            scheduler.step()

        if epoch % val_interval == 0:
            eval_model = raw_model
            val_metrics = validate_one_epoch(eval_model, val_loader, loss_fn, device, epoch=epoch)

            if is_main:
                log.info(
                    "  Val | loss=%.5f  MAE=%.5f  PSNR=%.2f  SSIM=%.4f",
                    val_metrics["val_loss"], val_metrics["val_mae"],
                    val_metrics["val_psnr"], val_metrics["val_ssim"],
                )
                if tb is not None:
                    for k, v in val_metrics.items():
                        tb.add_scalar(f"val/{k}", v, epoch)

                current_es = val_metrics.get(es_metric, val_metrics["val_loss"])
                improved = (current_es > best_es_metric) if es_mode == "max" else (current_es < best_es_metric)

                if improved:
                    best_es_metric = current_es
                    best_val_loss = val_metrics["val_loss"]
                    epochs_no_improve = 0
                    save_checkpoint(
                        output_dir / "best_model.pt", raw_model, optimizer, scheduler,
                        epoch=epoch, best_metric=best_es_metric,
                        extra={"es_metric": es_metric, "val_metrics": {k: float(v) for k, v in val_metrics.items()}},
                    )
                    log.info("  New best %s=%.5f — saved best_model.pt", es_metric, best_es_metric)
                else:
                    epochs_no_improve += val_interval
                    if epochs_no_improve >= es_patience:
                        log.info("Early stopping at epoch %d (no improvement in %s for %d epochs).",
                                 epoch, es_metric, epochs_no_improve)
                        break

            if use_ddp:
                dist.barrier()

        if epoch % save_interval == 0 and is_main:
            save_checkpoint(
                output_dir / f"checkpoint_epoch{epoch:04d}.pt",
                raw_model, optimizer, scheduler, epoch=epoch, best_metric=best_val_loss,
            )

    if is_main:
        save_checkpoint(
            output_dir / "final_model.pt", raw_model, optimizer, scheduler,
            epoch=epochs, best_metric=best_val_loss,
        )
        log.info("Training complete.  Best val_loss = %.5f", best_val_loss)

        if tb is not None:
            tb.close()

    if use_ddp:
        _cleanup_distributed()


def main() -> None:
    cfg = parse_args_with_config()
    train(cfg)


if __name__ == "__main__":
    main()
