"""Validation loop: one pass over the validation set with image-level metrics.

Computes per-case MAE, PSNR, SSIM and aggregates them into epoch-level
averages.  Designed to be called from both single-task and multi-task
training scripts.

Usage (single-task)::

    metrics = validate_one_epoch(model, val_loader, loss_fn, device, epoch)

Usage (multi-task — routes the forward through a specific decoder)::

    metrics = validate_one_epoch(
        model, val_loader, loss_fn, device, epoch, task_name="adc_completion",
    )
"""

from __future__ import annotations

import logging
from typing import Any, Optional

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.eval.metrics_image import compute_mae, compute_psnr, compute_ssim

logger = logging.getLogger(__name__)


@torch.no_grad()
def validate_one_epoch(
    model: torch.nn.Module,
    val_loader: DataLoader,
    loss_fn: torch.nn.Module,
    device: torch.device,
    epoch: int = 0,
    task_name: Optional[str] = None,
) -> dict[str, float]:
    """Run one full validation epoch and return aggregated metrics.

    Parameters
    ----------
    model : nn.Module
    val_loader : DataLoader
    loss_fn : nn.Module
        Same loss criterion used in training (returns dict with ``"total"``).
    device : torch.device
    epoch : int
        For logging only.
    task_name : str | None
        If given, ``model(inputs, task_name=task_name)`` is called
        (multi-task routing).

    Returns
    -------
    dict[str, float]
        Keys: ``val_loss``, ``val_mae``, ``val_psnr``, ``val_ssim``.
    """
    model.eval()

    sum_loss = 0.0
    sum_mae = 0.0
    sum_psnr = 0.0
    sum_ssim = 0.0
    n_samples = 0

    pbar = tqdm(val_loader, desc=f"Val epoch {epoch}", leave=False)
    for batch in pbar:
        inputs = batch["input"].to(device, non_blocking=True)
        targets = batch["target"].to(device, non_blocking=True)
        lesion_mask = batch.get("lesion_mask")
        if lesion_mask is not None:
            lesion_mask = lesion_mask.to(device, non_blocking=True)

        # Forward
        if task_name is not None:
            out = model(inputs, task_name=task_name)
        else:
            out = model(inputs)

        pred = out["pred"].clamp(0, 1)
        log_var = out.get("log_var")

        # Loss
        loss_dict = loss_fn(pred, targets, lesion_mask=lesion_mask, log_var=log_var)
        bs = inputs.shape[0]
        sum_loss += loss_dict["total"].item() * bs

        # Per-case metrics (on CPU, no grad)
        pred_np = pred.detach().cpu().float().numpy()
        tgt_np = targets.detach().cpu().float().numpy()

        for i in range(bs):
            p = pred_np[i, 0]   # (H, W, D)
            t = tgt_np[i, 0]
            sum_mae += compute_mae(p, t)
            sum_psnr += compute_psnr(p, t)
            sum_ssim += compute_ssim(p, t)

        n_samples += bs

    if n_samples == 0:
        logger.warning("Validation loader was empty.")
        return {"val_loss": 0.0, "val_mae": 0.0, "val_psnr": 0.0, "val_ssim": 0.0}

    metrics = {
        "val_loss": sum_loss / n_samples,
        "val_mae": sum_mae / n_samples,
        "val_psnr": sum_psnr / n_samples,
        "val_ssim": sum_ssim / n_samples,
    }

    logger.info(
        "Epoch %03d | val_loss=%.5f  MAE=%.5f  PSNR=%.2f dB  SSIM=%.4f",
        epoch,
        metrics["val_loss"],
        metrics["val_mae"],
        metrics["val_psnr"],
        metrics["val_ssim"],
    )
    return metrics
