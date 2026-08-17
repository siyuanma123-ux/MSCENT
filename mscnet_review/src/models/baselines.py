"""Comparison baseline architectures for ablation / benchmark.

Implements simpler models to compare against the DynUNet baseline and
MSC-Net v2, following standard practice for Nature-tier ablation studies:

1. **PlainConvRegressor** — No skip connections, plain stacked 3-D
   convolution regression network.
2. **Pix2Pix3DGenerator** — Classic pix2pix U-Net style generator
   adapted to 3-D, without MONAI dependency.
3. **ResNetGenerator3D** — 9-block 3-D ResNet generator (CycleGAN-style).
"""

from __future__ import annotations

from typing import Any, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.blocks import ConvBlock3D, ResBlock3D


class PlainConvRegressor(nn.Module):
    """No-skip-connection baseline: stacked conv blocks → 1×1 output.

    Serves as a lower bound to demonstrate the value of U-Net skip
    connections in medical image-to-image translation.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int = 1,
        channels: list[int] | None = None,
        norm: str = "instance",
    ) -> None:
        super().__init__()
        channels = channels or [32, 64, 128, 256, 128, 64, 32]
        layers: list[nn.Module] = [ConvBlock3D(in_channels, channels[0], 3, norm=norm)]
        for i in range(1, len(channels)):
            layers.append(ConvBlock3D(channels[i - 1], channels[i], 3, norm=norm))
        layers.append(nn.Conv3d(channels[-1], out_channels, kernel_size=1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        return {"pred": self.net(x)}


class _UNetDown(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, norm: str = "instance") -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv3d(in_ch, out_ch, 3, stride=2, padding=1, bias=False),
            nn.InstanceNorm3d(out_ch, affine=True) if norm == "instance" else nn.BatchNorm3d(out_ch),
            nn.LeakyReLU(0.2, inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class _UNetUp(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, norm: str = "instance", dropout: float = 0.0) -> None:
        super().__init__()
        layers: list[nn.Module] = [
            nn.ConvTranspose3d(in_ch, out_ch, 3, stride=2, padding=1, output_padding=1, bias=False),
            nn.InstanceNorm3d(out_ch, affine=True) if norm == "instance" else nn.BatchNorm3d(out_ch),
            nn.ReLU(inplace=True),
        ]
        if dropout > 0:
            layers.append(nn.Dropout3d(dropout))
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.block(x)
        diff = [s - x_ for s, x_ in zip(skip.shape[2:], x.shape[2:])]
        if any(d != 0 for d in diff):
            pad: list[int] = []
            for d in reversed(diff):
                pad.extend([d // 2, d - d // 2])
            x = F.pad(x, pad)
        return torch.cat([x, skip], dim=1)


class Pix2Pix3DGenerator(nn.Module):
    """3-D pix2pix U-Net generator (Isola et al. 2017, adapted to 3D).

    Uses 3x3 kernels with stride 2 (instead of 4x4) to handle anisotropic
    medical imaging volumes where the z-dimension is typically much smaller.
    Configurable depth via ``n_down`` (default 4).
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int = 1,
        base_filters: int = 64,
        n_down: int = 4,
        norm: str = "instance",
    ) -> None:
        super().__init__()
        nf = base_filters
        self.n_down = n_down

        # Build encoder dynamically
        self.encoders = nn.ModuleList()
        self.encoders.append(nn.Sequential(
            nn.Conv3d(in_channels, nf, 3, 2, 1), nn.LeakyReLU(0.2, True),
        ))
        ch_in = nf
        for i in range(1, n_down):
            ch_out = min(ch_in * 2, nf * 8)
            self.encoders.append(_UNetDown(ch_in, ch_out, norm))
            ch_in = ch_out

        self.bottleneck = nn.Sequential(
            nn.Conv3d(ch_in, ch_in, 3, 2, 1),
            nn.ReLU(inplace=True),
        )

        # Build decoder dynamically (mirrors encoder)
        self.decoders = nn.ModuleList()
        dec_in = ch_in
        for i in range(n_down):
            enc_idx = n_down - 1 - i
            if enc_idx == 0:
                enc_ch = nf
            else:
                enc_ch = min(nf * (2 ** enc_idx), nf * 8)
            dec_out = enc_ch
            drop = 0.5 if i < 2 else 0.0
            self.decoders.append(_UNetUp(dec_in, dec_out, norm, dropout=drop))
            dec_in = dec_out + enc_ch  # concat with skip

        self.final = nn.Sequential(
            nn.ConvTranspose3d(dec_in, out_channels, 3, 2, 1, output_padding=1),
        )

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        skips: list[torch.Tensor] = []
        h = x
        for enc in self.encoders:
            h = enc(h)
            skips.append(h)
        h = self.bottleneck(h)
        for i, dec in enumerate(self.decoders):
            skip = skips[self.n_down - 1 - i]
            h = dec(h, skip)
        return {"pred": self.final(h)}


class _ResBlk(nn.Module):
    def __init__(self, ch: int, norm: str = "instance") -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv3d(ch, ch, 3, 1, 1, bias=False),
            nn.InstanceNorm3d(ch, affine=True) if norm == "instance" else nn.BatchNorm3d(ch),
            nn.ReLU(inplace=True),
            nn.Conv3d(ch, ch, 3, 1, 1, bias=False),
            nn.InstanceNorm3d(ch, affine=True) if norm == "instance" else nn.BatchNorm3d(ch),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


class ResNetGenerator3D(nn.Module):
    """3-D ResNet generator (Johnson et al. / CycleGAN style).

    Down-sample → 9 residual blocks → Up-sample.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int = 1,
        base_filters: int = 64,
        n_blocks: int = 9,
        norm: str = "instance",
    ) -> None:
        super().__init__()
        nf = base_filters
        model: list[nn.Module] = [
            nn.Conv3d(in_channels, nf, 7, 1, 3, bias=False),
            nn.InstanceNorm3d(nf, affine=True),
            nn.ReLU(inplace=True),
        ]
        for i in range(2):
            mult = 2 ** i
            model += [
                nn.Conv3d(nf * mult, nf * mult * 2, 3, 2, 1, bias=False),
                nn.InstanceNorm3d(nf * mult * 2, affine=True),
                nn.ReLU(inplace=True),
            ]
        mult = 2 ** 2
        for _ in range(n_blocks):
            model.append(_ResBlk(nf * mult, norm))
        for i in range(2):
            mult = 2 ** (2 - i)
            model += [
                nn.ConvTranspose3d(nf * mult, nf * mult // 2, 3, 2, 1, output_padding=1, bias=False),
                nn.InstanceNorm3d(nf * mult // 2, affine=True),
                nn.ReLU(inplace=True),
            ]
        model += [nn.Conv3d(nf, out_channels, 7, 1, 3), nn.Tanh()]
        self.model = nn.Sequential(*model)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        return {"pred": self.model(x)}


def build_baseline_model(
    model_cfg: dict[str, Any],
) -> nn.Module:
    """Factory for baseline comparison models."""
    arch = model_cfg.get("architecture", "plain_conv")
    in_ch = model_cfg.get("in_channels", 2)
    out_ch = model_cfg.get("out_channels", 1)

    if arch == "plain_conv":
        return PlainConvRegressor(in_ch, out_ch)
    if arch == "pix2pix":
        return Pix2Pix3DGenerator(
            in_ch, out_ch,
            base_filters=model_cfg.get("base_filters", 64),
            n_down=model_cfg.get("n_down", 4),
        )
    if arch == "resnet":
        return ResNetGenerator3D(in_ch, out_ch, base_filters=model_cfg.get("base_filters", 64))
    raise ValueError(f"Unknown baseline architecture: {arch}")
