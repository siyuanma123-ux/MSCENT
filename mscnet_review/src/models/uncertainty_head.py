"""Optional per-voxel uncertainty prediction head.

When enabled via config, this module takes the final decoder feature map
and predicts a single-channel log-variance (σ²) map.  The training loss
can then be weighted by ``exp(-log_var) * loss + β * log_var`` following
Kendall & Gal (CVPR 2018) homoscedastic uncertainty.

The head is deliberately lightweight and can be bolted onto any backbone
without affecting the main reconstruction path when disabled.
"""

from __future__ import annotations

from typing import Any, Optional

import torch
import torch.nn as nn


class UncertaintyHead(nn.Module):
    """Predict per-voxel log-variance from decoder features.

    Parameters
    ----------
    in_channels : int
        Number of input feature channels (from the decoder).
    hidden_dim : int
        Intermediate channel count.
    """

    def __init__(self, in_channels: int, hidden_dim: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv3d(in_channels, hidden_dim, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm3d(hidden_dim, affine=True),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv3d(hidden_dim, 1, kernel_size=1),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """Return log-variance map ``[B, 1, H, W, D]``."""
        return self.net(features)


def build_uncertainty_head(
    model_cfg: dict[str, Any],
    decoder_out_channels: int,
) -> Optional[UncertaintyHead]:
    """Factory that returns an :class:`UncertaintyHead` if enabled in config.

    Parameters
    ----------
    model_cfg : dict
        The ``model`` sub-dict from the YAML config.
    decoder_out_channels : int
        Number of channels in the decoder's output feature map (before the
        final 1×1 prediction conv).

    Returns
    -------
    UncertaintyHead | None
    """
    unc_cfg = model_cfg.get("uncertainty_head", {})
    if not unc_cfg.get("enabled", False):
        return None
    hidden = unc_cfg.get("hidden_dim", 64)
    return UncertaintyHead(in_channels=decoder_out_channels, hidden_dim=hidden)
