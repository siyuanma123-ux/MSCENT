"""Multi-task Multi-Sequence Completion Network (MSC-Net) prototype.

Architecture overview (Stage 3):

1. **Per-task input projection** – a 1×1×1 conv maps variable-channel
   task inputs to a common feature dimension.
2. **Shared encoder** – a standard 3-D encoder backbone (ResBlock-based)
   produces hierarchical features.
3. **Task-specific decoders** – lightweight decoder heads (one per task)
   produce the target modality reconstruction.
4. **Optional uncertainty head** – per-task uncertainty prediction.

This is a *minimal, usable prototype* for v1.  The architecture is kept
intentionally simple so that it can be extended with:
- task / modality embedding tokens
- attention-based fusion across modalities
- dynamic task routing

Example::

    model = MultiTaskMSCNet.from_config(cfg["model"], cfg["tasks"])
"""

from __future__ import annotations

from typing import Any, Sequence

import torch
import torch.nn as nn

from src.models.blocks import ConvBlock3D, ResBlock3D, ModalityProjection
from src.models.uncertainty_head import UncertaintyHead, build_uncertainty_head


class _EncoderStage(nn.Module):
    """One encoder stage: optional downsample → ResBlock."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        stride: Sequence[int] = (2, 2, 2),
        norm: str = "instance",
        downsample: bool = True,
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        if downsample:
            layers.append(
                nn.Conv3d(in_ch, in_ch, kernel_size=stride, stride=stride, bias=False)
            )
            layers.append(
                nn.InstanceNorm3d(in_ch, affine=True) if norm == "instance"
                else nn.BatchNorm3d(in_ch)
            )
            layers.append(nn.LeakyReLU(0.2, inplace=True))
        layers.append(ResBlock3D(in_ch, out_ch, norm=norm))
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class _DecoderStage(nn.Module):
    """One decoder stage: upsample → concat skip → ConvBlock."""

    def __init__(
        self,
        in_ch: int,
        skip_ch: int,
        out_ch: int,
        upsample_kernel: Sequence[int] = (2, 2, 2),
        norm: str = "instance",
    ) -> None:
        super().__init__()
        self.up = nn.ConvTranspose3d(
            in_ch, in_ch, kernel_size=upsample_kernel, stride=upsample_kernel, bias=False,
        )
        self.conv = ConvBlock3D(in_ch + skip_ch, out_ch, kernel_size=3, norm=norm)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.up(x)
        diff = [s - x_ for s, x_ in zip(skip.shape[2:], x.shape[2:])]
        if any(d != 0 for d in diff):
            pad = []
            for d in reversed(diff):
                pad.extend([d // 2, d - d // 2])
            x = nn.functional.pad(x, pad)
        return self.conv(torch.cat([x, skip], dim=1))


class MultiTaskMSCNet(nn.Module):
    """Multi-task model with shared encoder and task-specific decoders.

    Parameters
    ----------
    task_input_channels : dict[str, int]
        Mapping ``task_name → input_channels`` for each task.
    shared_channels : list[int]
        Per-level channel counts for the shared encoder.
    out_channels : int
        Output channels per task (typically 1).
    strides : list
        Per-level strides.
    upsample_kernel_size : list
        Per-level upsampling kernel sizes.
    norm_name : str
        Normalisation layer type.
    uncertainty_heads : dict[str, UncertaintyHead] | None
        Optional per-task uncertainty heads.
    """

    def __init__(
        self,
        task_input_channels: dict[str, int],
        shared_channels: list[int],
        out_channels: int = 1,
        strides: list | None = None,
        upsample_kernel_size: list | None = None,
        norm_name: str = "instance",
        uncertainty_heads: dict[str, UncertaintyHead] | None = None,
    ) -> None:
        super().__init__()
        self.task_names = sorted(task_input_channels.keys())
        strides = strides or [[1, 1, 1], [2, 2, 1], [2, 2, 2], [2, 2, 2], [2, 2, 2]]
        upsample_kernel_size = upsample_kernel_size or strides[1:]
        ch = shared_channels

        self.input_projections = nn.ModuleDict(
            {name: ModalityProjection(in_ch, ch[0]) for name, in_ch in task_input_channels.items()}
        )

        self.encoder_stages = nn.ModuleList()
        for i in range(len(ch)):
            in_c = ch[0] if i == 0 else ch[i - 1]
            self.encoder_stages.append(
                _EncoderStage(in_c, ch[i], stride=strides[i], norm=norm_name, downsample=(i > 0))
            )

        self.decoders: nn.ModuleDict = nn.ModuleDict()
        self.heads: nn.ModuleDict = nn.ModuleDict()
        for task in self.task_names:
            dec_stages = nn.ModuleList()
            for i in range(len(ch) - 1):
                dec_idx = len(ch) - 2 - i
                in_c = ch[dec_idx + 1]
                skip_c = ch[dec_idx]
                out_c = ch[dec_idx]
                dec_stages.append(
                    _DecoderStage(in_c, skip_c, out_c, upsample_kernel=upsample_kernel_size[dec_idx], norm=norm_name)
                )
            self.decoders[task] = dec_stages
            self.heads[task] = nn.Conv3d(ch[0], out_channels, kernel_size=1)

        self.uncertainty_heads: nn.ModuleDict | None = None
        if uncertainty_heads:
            self.uncertainty_heads = nn.ModuleDict(uncertainty_heads)

    def forward(
        self,
        x: torch.Tensor,
        task_name: str,
    ) -> dict[str, torch.Tensor]:
        """Forward pass for a specific task.

        Parameters
        ----------
        x : torch.Tensor
            Input ``[B, C_task, H, W, D]``.
        task_name : str
            Which task to route through.

        Returns
        -------
        dict[str, Tensor]
            ``"pred"`` and optionally ``"log_var"``.
        """
        feat = self.input_projections[task_name](x)

        skips: list[torch.Tensor] = []
        for stage in self.encoder_stages:
            feat = stage(feat)
            skips.append(feat)

        dec_feat = skips[-1]
        for i, dec_stage in enumerate(self.decoders[task_name]):
            skip_idx = len(skips) - 2 - i
            dec_feat = dec_stage(dec_feat, skips[skip_idx])

        pred = self.heads[task_name](dec_feat)
        out: dict[str, torch.Tensor] = {"pred": pred}

        if self.uncertainty_heads is not None and task_name in self.uncertainty_heads:
            out["log_var"] = self.uncertainty_heads[task_name](dec_feat)

        return out

    @classmethod
    def from_config(
        cls,
        model_cfg: dict[str, Any],
        tasks_cfg: list[dict[str, Any]],
    ) -> "MultiTaskMSCNet":
        """Build from merged config dicts.

        Parameters
        ----------
        model_cfg : dict
            ``model`` section of the config.
        tasks_cfg : list[dict]
            ``tasks`` section – list of task descriptors, each with
            ``name`` and ``input_channels``.
        """
        task_in_ch = {t["name"]: t["input_channels"] for t in tasks_cfg}
        shared_ch = model_cfg.get("shared_encoder_channels", [32, 64, 128, 256, 512])
        out_ch = tasks_cfg[0].get("output_channels", 1)

        unc_heads: dict[str, UncertaintyHead] | None = None
        unc_cfg = model_cfg.get("uncertainty_head", {})
        if unc_cfg.get("enabled", False):
            hidden = unc_cfg.get("hidden_dim", 64)
            unc_heads = {
                t["name"]: UncertaintyHead(in_channels=shared_ch[0], hidden_dim=hidden)
                for t in tasks_cfg
            }

        return cls(
            task_input_channels=task_in_ch,
            shared_channels=shared_ch,
            out_channels=out_ch,
            strides=model_cfg.get("strides"),
            upsample_kernel_size=model_cfg.get("upsample_kernel_size"),
            norm_name=model_cfg.get("norm_name", "instance"),
            uncertainty_heads=unc_heads,
        )
