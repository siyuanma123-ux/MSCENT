"""Single-task 3-D baseline model for prostate MRI sequence completion.

Wraps MONAI's :class:`~monai.networks.nets.DynUNet` with an optional
per-voxel uncertainty prediction head.

Architecture
~~~~~~~~~~~~

When **uncertainty is disabled** (default, Stage 1):

.. code-block:: text

    input [B, C_in, H, W, D]
      → DynUNet(out_channels=1)
      → pred [B, 1, H, W, D]

When **uncertainty is enabled** (Stage 2):

.. code-block:: text

    input [B, C_in, H, W, D]
      → DynUNet(out_channels=feat_dim)   ← feat_dim = filters[0]
      → features [B, feat_dim, H, W, D]
        ├─ Conv3d(1×1×1) → pred    [B, 1, H, W, D]
        └─ UncertaintyHead → log_var [B, 1, H, W, D]

The split design gives the uncertainty head access to rich multi-channel
decoder features rather than the single-channel prediction.

Usage::

    model = build_single_task_model(cfg["model"])
    out   = model(x)          # → {"pred": ..., "log_var": ... | absent}
"""

from __future__ import annotations

import logging
from typing import Any, Optional

import torch
import torch.nn as nn
from monai.networks.nets import DynUNet

from src.models.uncertainty_head import UncertaintyHead, build_uncertainty_head

logger = logging.getLogger(__name__)


class DynUNetBaseline(nn.Module):
    """DynUNet-based single-task regression model.

    Parameters
    ----------
    in_channels : int
        Number of input channels (sum of input modalities).
    out_channels : int
        Number of final output channels (typically 1).
    spatial_dims : int
        ``3`` for volumetric data.
    kernel_size : list
        Per-level kernel sizes.
    strides : list
        Per-level strides.
    upsample_kernel_size : list
        Per-level upsampling kernel sizes.
    filters : list[int] | None
        Per-level channel counts.
    norm_name : str
        ``"instance"`` or ``"batch"``.
    deep_supervision : bool
        Enable deep-supervision outputs during training.
    uncertainty_head : UncertaintyHead | None
        When provided the backbone outputs intermediate features and two
        separate heads produce prediction + log-variance.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int = 1,
        spatial_dims: int = 3,
        kernel_size: list | None = None,
        strides: list | None = None,
        upsample_kernel_size: list | None = None,
        filters: list[int] | None = None,
        norm_name: str = "instance",
        deep_supervision: bool = False,
        uncertainty_head: Optional[UncertaintyHead] = None,
    ) -> None:
        super().__init__()

        kernel_size = kernel_size or [[3, 3, 3]] * 5
        strides = strides or [[1, 1, 1], [2, 2, 1], [2, 2, 2], [2, 2, 2], [2, 2, 2]]
        upsample_kernel_size = upsample_kernel_size or strides[1:]
        self._has_uncertainty = uncertainty_head is not None

        if self._has_uncertainty:
            feat_dim = (filters or [32])[0]
            backbone_out = feat_dim
        else:
            backbone_out = out_channels

        self.backbone = DynUNet(
            spatial_dims=spatial_dims,
            in_channels=in_channels,
            out_channels=backbone_out,
            kernel_size=kernel_size,
            strides=strides,
            upsample_kernel_size=upsample_kernel_size,
            filters=filters,
            norm_name=norm_name,
            deep_supervision=deep_supervision,
        )

        if self._has_uncertainty:
            feat_dim = (filters or [32])[0]
            self.pred_head = nn.Conv3d(feat_dim, out_channels, kernel_size=1)
            self.uncertainty_head: Optional[UncertaintyHead] = uncertainty_head
        else:
            self.pred_head = None
            self.uncertainty_head = None

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """Forward pass.

        Parameters
        ----------
        x : torch.Tensor
            ``[B, C_in, H, W, D]``

        Returns
        -------
        dict[str, Tensor]
            Always contains ``"pred"`` ``[B, C_out, H, W, D]``.
            Contains ``"log_var"`` only when the uncertainty head is active.
        """
        features = self.backbone(x)

        out: dict[str, torch.Tensor] = {}

        if self._has_uncertainty and self.pred_head is not None:
            out["pred"] = self.pred_head(features)
            assert self.uncertainty_head is not None
            out["log_var"] = self.uncertainty_head(features)
        else:
            out["pred"] = features

        return out


# =========================================================================
#  Factory
# =========================================================================


def build_single_task_model(model_cfg: dict[str, Any]) -> DynUNetBaseline:
    """Construct a :class:`DynUNetBaseline` from a config dict.

    Parameters
    ----------
    model_cfg : dict
        The ``model`` sub-section of the YAML config.

    Returns
    -------
    DynUNetBaseline
    """
    filters = model_cfg.get("filters")
    feat_dim = (filters or [32])[0]

    unc_head = build_uncertainty_head(model_cfg, decoder_out_channels=feat_dim)

    model = DynUNetBaseline(
        in_channels=model_cfg["in_channels"],
        out_channels=model_cfg.get("out_channels", 1),
        spatial_dims=model_cfg.get("spatial_dims", 3),
        kernel_size=model_cfg.get("kernel_size"),
        strides=model_cfg.get("strides"),
        upsample_kernel_size=model_cfg.get("upsample_kernel_size"),
        filters=filters,
        norm_name=model_cfg.get("norm_name", "instance"),
        deep_supervision=model_cfg.get("deep_supervision", False),
        uncertainty_head=unc_head,
    )

    n_params = sum(p.numel() for p in model.parameters())
    logger.info(
        "Built DynUNetBaseline  in=%d  out=%d  params=%.2fM  uncertainty=%s",
        model_cfg["in_channels"],
        model_cfg.get("out_channels", 1),
        n_params / 1e6,
        unc_head is not None,
    )
    return model
