"""Logging setup utilities.

Provides a configured Python :mod:`logging` logger and an optional
TensorBoard ``SummaryWriter`` factory.  Weights & Biases support is
detected at runtime – if ``wandb`` is importable and the config requests it,
the caller can initialise W&B externally.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Any, Optional

_TB_AVAILABLE = False
try:
    from torch.utils.tensorboard import SummaryWriter

    _TB_AVAILABLE = True
except ImportError:
    SummaryWriter = None  # type: ignore[misc,assignment]


def get_logger(
    name: str = "mri_completion",
    level: int = logging.INFO,
    log_file: Optional[str | Path] = None,
) -> logging.Logger:
    """Return a configured logger with console and optional file handlers.

    Also ensures the root logger has at least a basic handler so that
    child loggers in other modules (e.g. ``src.train.validate``,
    ``src.eval.metrics_image``) can propagate their output.

    Parameters
    ----------
    name : str
        Logger name.
    level : int
        Logging level (default ``INFO``).
    log_file : str | Path | None
        If provided, a ``FileHandler`` is added writing to this path.

    Returns
    -------
    logging.Logger
    """
    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    root = logging.getLogger()
    if not root.handlers:
        root.setLevel(level)
        console = logging.StreamHandler(sys.stdout)
        console.setLevel(level)
        console.setFormatter(formatter)
        root.addHandler(console)

    logger = logging.getLogger(name)
    if logger.handlers:
        return logger

    logger.setLevel(level)

    if log_file is not None:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(str(log_path), encoding="utf-8")
        fh.setLevel(level)
        fh.setFormatter(formatter)
        logger.addHandler(fh)
        root.addHandler(fh)

    return logger


def setup_tb_writer(log_dir: str | Path, cfg: dict[str, Any]) -> Optional["SummaryWriter"]:
    """Create a TensorBoard ``SummaryWriter`` if the backend is available and requested.

    Parameters
    ----------
    log_dir : str | Path
        Directory for TensorBoard event files.
    cfg : dict
        Full configuration dict.  Checks ``cfg["logging_backend"]``.

    Returns
    -------
    SummaryWriter | None
    """
    backend = cfg.get("logging_backend", "none")
    if backend == "tensorboard":
        if not _TB_AVAILABLE:
            logging.getLogger(__name__).warning(
                "TensorBoard requested but torch.utils.tensorboard is not installed. "
                "Falling back to no visual logging."
            )
            return None
        log_dir = Path(log_dir)
        log_dir.mkdir(parents=True, exist_ok=True)
        return SummaryWriter(log_dir=str(log_dir))

    if backend == "wandb":
        logging.getLogger(__name__).info(
            "W&B backend requested – initialise wandb.init() in the training script."
        )

    return None
