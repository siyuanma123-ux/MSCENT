"""Reproducibility utilities.

Calling :func:`seed_everything` at the start of training seeds Python, NumPy,
and PyTorch (CPU + CUDA) for deterministic behaviour.  Note that perfect
reproducibility also depends on ``torch.backends.cudnn`` settings, which are
configured here as well.
"""

from __future__ import annotations

import os
import random
import logging

import numpy as np
import torch

logger = logging.getLogger(__name__)


def seed_everything(seed: int = 42, deterministic: bool = True) -> None:
    """Seed all random number generators for reproducibility.

    Parameters
    ----------
    seed : int
        Global random seed.
    deterministic : bool
        If ``True``, enable CuDNN deterministic mode and disable benchmarking.
        This may reduce performance slightly but improves reproducibility.
    """
    logger.info("Setting global seed to %d (deterministic=%s)", seed, deterministic)

    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    else:
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = True
