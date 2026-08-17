"""Checkpoint save / load utilities.

Handles model state, optimiser state, scheduler state, epoch counter, and
best metric value.  Designed to be framework-agnostic (plain PyTorch dicts).
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Optional

import torch

logger = logging.getLogger(__name__)


def save_checkpoint(
    path: str | Path,
    model: torch.nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler: Optional[Any] = None,
    epoch: int = 0,
    best_metric: Optional[float] = None,
    extra: Optional[dict[str, Any]] = None,
) -> None:
    """Save a training checkpoint to *path*.

    Parameters
    ----------
    path : str | Path
        Destination file (typically ``*.pt``).
    model : torch.nn.Module
        Model whose ``state_dict`` will be saved.
    optimizer : torch.optim.Optimizer | None
        Optimiser (optional).
    scheduler : Any | None
        LR scheduler (optional).
    epoch : int
        Current epoch number.
    best_metric : float | None
        Best validation metric so far.
    extra : dict | None
        Any additional metadata to persist.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    state: dict[str, Any] = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
    }
    if optimizer is not None:
        state["optimizer_state_dict"] = optimizer.state_dict()
    if scheduler is not None:
        state["scheduler_state_dict"] = scheduler.state_dict()
    if best_metric is not None:
        state["best_metric"] = best_metric
    if extra is not None:
        state["extra"] = extra

    torch.save(state, str(path))
    logger.info("Checkpoint saved → %s  (epoch %d)", path, epoch)


def load_checkpoint(
    path: str | Path,
    model: torch.nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler: Optional[Any] = None,
    map_location: str | torch.device = "cpu",
    strict: bool = True,
) -> dict[str, Any]:
    """Load a training checkpoint from *path* and restore states in-place.

    Parameters
    ----------
    path : str | Path
        Checkpoint file.
    model : torch.nn.Module
        Model to load weights into.
    optimizer : torch.optim.Optimizer | None
        Optimiser to restore (optional).
    scheduler : Any | None
        LR scheduler to restore (optional).
    map_location : str | torch.device
        Device mapping for ``torch.load``.
    strict : bool
        Whether to strictly enforce that the keys in ``state_dict`` match.

    Returns
    -------
    dict[str, Any]
        The full checkpoint dict (including ``epoch``, ``best_metric``, etc.).
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")

    ckpt = torch.load(str(path), map_location=map_location, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"], strict=strict)
    logger.info("Model weights loaded from %s (epoch %d)", path, ckpt.get("epoch", -1))

    if optimizer is not None and "optimizer_state_dict" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    if scheduler is not None and "scheduler_state_dict" in ckpt:
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])

    return ckpt
