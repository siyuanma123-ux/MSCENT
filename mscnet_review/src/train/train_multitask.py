"""Multi-task training loop supporting both MSC-Net v1 and MSC-Net v2.

Trains a multi-task model with shared encoder and task-specific decoders.
Tasks are sampled each iteration according to a configurable strategy.

Usage::

    python -m src.train.train_multitask --config configs/train_multitask.yaml
"""

from __future__ import annotations

import logging
import random
import time
from pathlib import Path
from typing import Any

import torch
from torch.amp import GradScaler, autocast
from tqdm import tqdm

from src.utils.config import parse_args_with_config
from src.utils.seed import seed_everything
from src.utils.logger import get_logger, setup_tb_writer
from src.utils.checkpoint import save_checkpoint

from src.data.dataset import ProstateMRIDataset, build_dataloader
from src.data.transforms import build_train_transforms, build_val_transforms

from src.models.losses import build_loss_function
from src.train.validate import validate_one_epoch

logger_module = logging.getLogger(__name__)


class TaskSampler:
    """Yields task names according to the configured strategy."""

    def __init__(
        self,
        task_names: list[str],
        strategy: str = "uniform",
        weights: dict[str, float] | None = None,
    ) -> None:
        self.task_names = task_names
        self.strategy = strategy
        self._idx = 0
        self._weights = weights or {t: 1.0 for t in task_names}

    def sample(self) -> str:
        if self.strategy == "alternating":
            name = self.task_names[self._idx % len(self.task_names)]
            self._idx += 1
            return name
        if self.strategy == "proportional":
            w = [self._weights.get(t, 1.0) for t in self.task_names]
            return random.choices(self.task_names, weights=w, k=1)[0]
        return random.choice(self.task_names)


def _build_model(cfg: dict[str, Any], tasks_cfg: list[dict[str, Any]]) -> torch.nn.Module:
    """Build the appropriate multi-task model based on config."""
    arch = cfg["model"].get("architecture", "mscnet")

    if arch == "mscnet_v2":
        from src.models.mscnet_v2 import MSCNetV2
        return MSCNetV2.from_config(cfg["model"], tasks_cfg)
    else:
        from src.models.multitask_mscnet import MultiTaskMSCNet
        return MultiTaskMSCNet.from_config(cfg["model"], tasks_cfg)


def _build_optimizer(model: torch.nn.Module, cfg: dict[str, Any]) -> torch.optim.Optimizer:
    opt_cfg = cfg.get("optimizer", {})
    name = opt_cfg.get("name", "adamw").lower()
    lr = float(opt_cfg.get("lr", 1e-4))
    wd = float(opt_cfg.get("weight_decay", 1e-5))
    if name == "adamw":
        return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    if name == "adam":
        return torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    if name == "sgd":
        return torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=wd)
    raise ValueError(f"Unsupported optimiser: {name}")


def _build_scheduler(
    optimizer: torch.optim.Optimizer, cfg: dict[str, Any],
) -> torch.optim.lr_scheduler.LRScheduler | None:
    sch_cfg = cfg.get("scheduler", {})
    name = sch_cfg.get("name", "cosine").lower()
    if name == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=int(sch_cfg.get("T_max", 400)),
            eta_min=float(sch_cfg.get("eta_min", 1e-6)),
        )
    if name == "step":
        return torch.optim.lr_scheduler.StepLR(
            optimizer, step_size=int(sch_cfg.get("step_size", 100)),
            gamma=float(sch_cfg.get("gamma", 0.5)),
        )
    if name == "none":
        return None
    return None


def _prepare_mscnet_v2_input(
    batch: dict[str, Any],
    task_cfg: dict[str, Any],
    device: torch.device,
) -> dict[str, torch.Tensor]:
    """Split stacked input tensor back into per-modality volumes for MSCNetV2."""
    input_mods = task_cfg["input_modalities"]
    stacked = batch["input"].to(device, non_blocking=True)
    result: dict[str, torch.Tensor] = {}
    for i, mod in enumerate(input_mods):
        result[mod] = stacked[:, i:i + 1]
    return result


def train(cfg: dict[str, Any]) -> None:
    """Main multi-task training function."""
    output_dir = Path(cfg["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    log = get_logger("train_multitask", log_file=output_dir / "train.log")
    log.info("Starting multi-task training: %s", cfg.get("experiment_name", ""))

    seed_everything(cfg.get("seed", 42))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info("Device: %s", device)

    tasks_cfg: list[dict[str, Any]] = cfg["tasks"]
    task_names = [t["name"] for t in tasks_cfg]
    task_lookup = {t["name"]: t for t in tasks_cfg}
    train_cfg = cfg.get("training", {})
    is_v2 = cfg["model"].get("architecture", "mscnet") == "mscnet_v2"

    train_loaders: dict[str, Any] = {}
    val_loaders: dict[str, Any] = {}
    task_weights: dict[str, float] = {}
    manifests = cfg.get("manifests", {})
    data_root = cfg.get("data_root")

    for task in tasks_cfg:
        tname = task["name"]
        task_weights[tname] = task.get("loss_weight", 1.0)

        tr_tf = build_train_transforms(cfg)
        va_tf = build_val_transforms(cfg)

        train_ds = ProstateMRIDataset(
            manifest_csv=manifests["train"],
            input_modalities=task["input_modalities"],
            target_modality=task["target_modality"],
            transform=tr_tf, cfg=cfg, data_root=data_root,
        )
        val_ds = ProstateMRIDataset(
            manifest_csv=manifests["val"],
            input_modalities=task["input_modalities"],
            target_modality=task["target_modality"],
            transform=va_tf, cfg=cfg, data_root=data_root,
        )
        train_loaders[tname] = build_dataloader(train_ds, cfg, shuffle=True)
        val_loaders[tname] = build_dataloader(val_ds, cfg, shuffle=False)

    model = _build_model(cfg, tasks_cfg).to(device)
    log.info("Model parameters: %.2f M", sum(p.numel() for p in model.parameters()) / 1e6)

    loss_fn = build_loss_function(cfg["loss"])
    optimizer = _build_optimizer(model, cfg)
    scheduler = _build_scheduler(optimizer, cfg)

    use_amp = bool(train_cfg.get("mixed_precision", True)) and device.type == "cuda"
    scaler = GradScaler("cuda", enabled=use_amp)
    grad_clip = float(train_cfg.get("gradient_clip_norm", 0.0))
    tb_writer = setup_tb_writer(cfg.get("log_dir", "runs"), cfg)

    epochs = int(train_cfg.get("epochs", 400))
    val_interval = int(train_cfg.get("val_interval", 5))
    save_interval = int(train_cfg.get("save_interval", 50))

    sampling_strategy = cfg.get("task_sampling", {}).get("strategy", "uniform")
    sampler = TaskSampler(task_names, strategy=sampling_strategy, weights=task_weights)

    train_iters: dict[str, Any] = {
        tname: iter(loader) for tname, loader in train_loaders.items()
    }

    best_metric = float("inf")
    global_step = 0

    es_cfg = train_cfg.get("early_stopping", {})
    es_patience = int(es_cfg.get("patience", 60)) if es_cfg.get("enabled", False) else float("inf")
    epochs_no_improve = 0

    for epoch in range(1, epochs + 1):
        model.train()
        epoch_losses: dict[str, float] = {t: 0.0 for t in task_names}
        epoch_counts: dict[str, int] = {t: 0 for t in task_names}
        t0 = time.time()

        max_batches = max(len(loader) for loader in train_loaders.values())

        for _ in tqdm(range(max_batches), desc=f"Epoch {epoch}/{epochs}", leave=False):
            tname = sampler.sample()
            tcfg = task_lookup[tname]

            try:
                batch = next(train_iters[tname])
            except StopIteration:
                train_iters[tname] = iter(train_loaders[tname])
                batch = next(train_iters[tname])

            targets = batch["target"].to(device)
            lesion_mask = batch.get("lesion_mask")
            if lesion_mask is not None:
                lesion_mask = lesion_mask.to(device)

            optimizer.zero_grad(set_to_none=True)

            with autocast("cuda", enabled=use_amp):
                if is_v2:
                    mod_vols = _prepare_mscnet_v2_input(batch, tcfg, device)
                    out = model(mod_vols, task_name=tname)
                else:
                    inputs = batch["input"].to(device)
                    out = model(inputs, task_name=tname)

                pred = out["pred"]
                log_var = out.get("log_var")
                loss_dict = loss_fn(pred, targets, lesion_mask=lesion_mask, log_var=log_var)
                loss = loss_dict["total"] * task_weights[tname]

            scaler.scale(loss).backward()
            if grad_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()

            bs = targets.shape[0]
            epoch_losses[tname] += loss.item() * bs
            epoch_counts[tname] += bs
            global_step += 1

        elapsed = time.time() - t0
        loss_str = "  ".join(
            f"{t}={epoch_losses[t] / max(epoch_counts[t], 1):.5f}" for t in task_names
        )
        log.info("Epoch %d/%d | %s | time=%.1fs", epoch, epochs, loss_str, elapsed)

        if scheduler is not None:
            scheduler.step()

        if epoch % val_interval == 0:
            val_results: dict[str, dict[str, float]] = {}
            for tname in task_names:
                if is_v2:
                    val_metrics = validate_one_epoch(
                        model, val_loaders[tname], loss_fn, device,
                        epoch=epoch, task_name=tname,
                    )
                else:
                    val_metrics = validate_one_epoch(
                        model, val_loaders[tname], loss_fn, device,
                        epoch=epoch, task_name=tname,
                    )
                val_results[tname] = val_metrics
                if tb_writer is not None:
                    for k, v in val_metrics.items():
                        tb_writer.add_scalar(f"val/{tname}/{k}", v, epoch)

            avg_val = sum(r["val_loss"] for r in val_results.values()) / len(task_names)

            if avg_val < best_metric:
                best_metric = avg_val
                epochs_no_improve = 0
                save_checkpoint(output_dir / "best_model.pt", model, optimizer, scheduler, epoch, best_metric)
            else:
                epochs_no_improve += val_interval
                if epochs_no_improve >= es_patience:
                    log.info("Early stopping at epoch %d (no improvement for %d epochs).",
                             epoch, epochs_no_improve)
                    break

        if epoch % save_interval == 0:
            save_checkpoint(
                output_dir / f"checkpoint_epoch{epoch:04d}.pt",
                model, optimizer, scheduler, epoch, best_metric,
            )

    save_checkpoint(output_dir / "final_model.pt", model, optimizer, scheduler, epochs, best_metric)
    log.info("Multi-task training complete. Best avg val loss: %.5f", best_metric)
    if tb_writer is not None:
        tb_writer.close()


def main() -> None:
    cfg = parse_args_with_config()
    train(cfg)


if __name__ == "__main__":
    main()
