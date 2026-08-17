"""Adversarial (GAN) training loop for prostate MRI sequence completion.

Implements conditional GAN training where the generator is a DynUNet-
based model and the discriminator is a 3-D PatchGAN.  Supports:

* LS-GAN / vanilla GAN / WGAN-GP modes
* Generator warm-up (train G alone for first N epochs before D joins)
* Configurable D-steps-per-G-step ratio
* AMP mixed precision, gradient clipping, checkpointing

Usage::

    python -m src.train.train_gan --config configs/train_gan_highb.yaml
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

from src.models.dynunet_baseline import build_single_task_model
from src.models.discriminator import build_discriminator, GANLoss, gradient_penalty
from src.models.losses import build_loss_function

from src.train.validate import validate_one_epoch


def _build_optimizer_pair(
    generator: torch.nn.Module,
    discriminator: torch.nn.Module,
    cfg: dict[str, Any],
) -> tuple[torch.optim.Optimizer, torch.optim.Optimizer]:
    opt_cfg = cfg.get("optimizer", {})

    g_cfg = opt_cfg.get("generator", opt_cfg)
    d_cfg = opt_cfg.get("discriminator", opt_cfg)

    betas_g = tuple(g_cfg.get("betas", [0.5, 0.999]))
    betas_d = tuple(d_cfg.get("betas", [0.5, 0.999]))

    opt_g = torch.optim.AdamW(
        generator.parameters(),
        lr=float(g_cfg.get("lr", 2e-4)),
        weight_decay=float(g_cfg.get("weight_decay", 1e-4)),
        betas=betas_g,
    )
    opt_d = torch.optim.AdamW(
        discriminator.parameters(),
        lr=float(d_cfg.get("lr", 2e-4)),
        weight_decay=float(d_cfg.get("weight_decay", 1e-4)),
        betas=betas_d,
    )
    return opt_g, opt_d


def _build_scheduler(
    optimizer: torch.optim.Optimizer, cfg: dict[str, Any],
) -> torch.optim.lr_scheduler.LRScheduler | None:
    s = cfg.get("scheduler", {})
    name = s.get("name", "cosine").lower()
    if name == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=int(s.get("T_max", 300)), eta_min=float(s.get("eta_min", 1e-6)),
        )
    if name == "none":
        return None
    return None


def train_gan(cfg: dict[str, Any]) -> None:
    """Run conditional GAN training."""
    output_dir = Path(cfg["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    log = get_logger("train_gan", log_file=output_dir / "train.log")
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
    log.info("Train: %d  Val: %d", len(train_ds), len(val_ds))

    generator = build_single_task_model(cfg["model"]).to(device)
    discriminator = build_discriminator(cfg["discriminator"]).to(device)

    recon_loss_fn = build_loss_function(cfg["loss"])
    adv_mode = cfg["loss"].get("adversarial", {}).get("mode", "lsgan")
    adv_weight = float(cfg["loss"].get("adversarial", {}).get("weight", 0.01))
    gan_loss_fn = GANLoss(mode=adv_mode)

    opt_g, opt_d = _build_optimizer_pair(generator, discriminator, cfg)
    sch_g = _build_scheduler(opt_g, cfg)
    sch_d = _build_scheduler(opt_d, cfg)

    train_cfg = cfg.get("training", {})
    use_amp = bool(train_cfg.get("mixed_precision", True)) and device.type == "cuda"
    scaler_g = GradScaler("cuda", enabled=use_amp)
    scaler_d = GradScaler("cuda", enabled=use_amp)
    grad_clip = float(train_cfg.get("gradient_clip_norm", 1.0))

    epochs = int(train_cfg.get("epochs", 300))
    val_interval = int(train_cfg.get("val_interval", 5))
    save_interval = int(train_cfg.get("save_interval", 50))
    d_steps = int(train_cfg.get("d_steps_per_g", 1))
    warmup = int(train_cfg.get("warmup_epochs", 10))

    tb = setup_tb_writer(cfg.get("log_dir", output_dir / "logs"), cfg)
    best_val_loss = float("inf")
    global_step = 0

    for epoch in range(1, epochs + 1):
        generator.train()
        discriminator.train()
        use_disc = epoch > warmup

        ep_g_loss = 0.0
        ep_d_loss = 0.0
        ep_recon = 0.0
        n_samples = 0
        t0 = time.time()

        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{epochs}", leave=False)
        for batch in pbar:
            inputs = batch["input"].to(device, non_blocking=True)
            targets = batch["target"].to(device, non_blocking=True)
            lesion_mask = batch.get("lesion_mask")
            if lesion_mask is not None:
                lesion_mask = lesion_mask.to(device, non_blocking=True)
            bs = inputs.shape[0]

            # ------------ Train Discriminator ------------
            if use_disc:
                for _ in range(d_steps):
                    opt_d.zero_grad(set_to_none=True)
                    with autocast("cuda", enabled=use_amp):
                        with torch.no_grad():
                            fake = generator(inputs)["pred"]
                        d_real = discriminator(torch.cat([inputs, targets], dim=1))
                        d_fake = discriminator(torch.cat([inputs, fake.detach()], dim=1))
                        loss_d_real = gan_loss_fn(d_real, is_real=True)
                        loss_d_fake = gan_loss_fn(d_fake, is_real=False)
                        loss_d = (loss_d_real + loss_d_fake) * 0.5

                        if adv_mode == "wgan-gp":
                            gp = gradient_penalty(discriminator, targets, fake.detach(), inputs)
                            loss_d = loss_d + gp

                    scaler_d.scale(loss_d).backward()
                    if grad_clip > 0:
                        scaler_d.unscale_(opt_d)
                        torch.nn.utils.clip_grad_norm_(discriminator.parameters(), grad_clip)
                    scaler_d.step(opt_d)
                    scaler_d.update()

                ep_d_loss += loss_d.item() * bs

            # ------------ Train Generator ------------
            opt_g.zero_grad(set_to_none=True)
            with autocast("cuda", enabled=use_amp):
                out = generator(inputs)
                pred = out["pred"]
                log_var = out.get("log_var")

                loss_dict = recon_loss_fn(pred, targets, lesion_mask=lesion_mask, log_var=log_var)
                loss_g = loss_dict["total"]

                if use_disc:
                    d_fake_for_g = discriminator(torch.cat([inputs, pred], dim=1))
                    loss_g_adv = gan_loss_fn(d_fake_for_g, is_real=True)
                    loss_g = loss_g + adv_weight * loss_g_adv

            scaler_g.scale(loss_g).backward()
            if grad_clip > 0:
                scaler_g.unscale_(opt_g)
                torch.nn.utils.clip_grad_norm_(generator.parameters(), grad_clip)
            scaler_g.step(opt_g)
            scaler_g.update()

            ep_g_loss += loss_g.item() * bs
            ep_recon += loss_dict["recon"].item() * bs
            n_samples += bs
            global_step += 1

            pbar.set_postfix(G=f"{loss_g.item():.4f}")

            if tb is not None:
                tb.add_scalar("train/loss_G", loss_g.item(), global_step)
                if use_disc:
                    tb.add_scalar("train/loss_D", loss_d.item(), global_step)

        elapsed = time.time() - t0
        log.info(
            "Epoch %03d/%03d | G=%.5f  recon=%.5f  D=%.5f | %.1fs%s",
            epoch, epochs,
            ep_g_loss / max(n_samples, 1),
            ep_recon / max(n_samples, 1),
            ep_d_loss / max(n_samples, 1),
            elapsed,
            " (warmup)" if not use_disc else "",
        )

        if sch_g is not None:
            sch_g.step()
        if sch_d is not None and use_disc:
            sch_d.step()

        if epoch % val_interval == 0:
            val_metrics = validate_one_epoch(generator, val_loader, recon_loss_fn, device, epoch)
            if tb is not None:
                for k, v in val_metrics.items():
                    tb.add_scalar(f"val/{k}", v, epoch)
            if val_metrics["val_loss"] < best_val_loss:
                best_val_loss = val_metrics["val_loss"]
                save_checkpoint(output_dir / "best_generator.pt", generator, opt_g, sch_g, epoch, best_val_loss)
                save_checkpoint(output_dir / "best_discriminator.pt", discriminator, opt_d, sch_d, epoch, best_val_loss)

        if epoch % save_interval == 0:
            save_checkpoint(
                output_dir / f"generator_epoch{epoch:04d}.pt",
                generator, opt_g, sch_g, epoch, best_val_loss,
            )

    save_checkpoint(output_dir / "final_generator.pt", generator, opt_g, sch_g, epochs, best_val_loss)
    log.info("GAN training complete. Best val_loss=%.5f", best_val_loss)
    if tb is not None:
        tb.close()


def main() -> None:
    cfg = parse_args_with_config()
    train_gan(cfg)


if __name__ == "__main__":
    main()
