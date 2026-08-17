"""Reusable building blocks for 3-D medical image models.

Contains lightweight modules shared across :mod:`dynunet_baseline` and
:mod:`multitask_mscnet`.
"""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn


class ConvBlock3D(nn.Module):
    """Conv3d → InstanceNorm → LeakyReLU block.

    Parameters
    ----------
    in_ch : int
        Input channels.
    out_ch : int
        Output channels.
    kernel_size : int | Sequence[int]
        Convolution kernel size.
    stride : int | Sequence[int]
        Convolution stride.
    norm : str
        ``"instance"`` or ``"batch"``.
    """

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        kernel_size: int | Sequence[int] = 3,
        stride: int | Sequence[int] = 1,
        norm: str = "instance",
    ) -> None:
        super().__init__()
        if isinstance(kernel_size, int):
            padding = kernel_size // 2
        else:
            padding = tuple(k // 2 for k in kernel_size)

        self.conv = nn.Conv3d(in_ch, out_ch, kernel_size, stride=stride, padding=padding, bias=False)
        self.norm = (
            nn.InstanceNorm3d(out_ch, affine=True)
            if norm == "instance"
            else nn.BatchNorm3d(out_ch)
        )
        self.act = nn.LeakyReLU(0.2, inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.norm(self.conv(x)))


class ResBlock3D(nn.Module):
    """Residual block with two 3-D convolutions and a skip connection.

    If *in_ch* ≠ *out_ch* a 1×1×1 projection is applied to the skip path.
    """

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        kernel_size: int = 3,
        norm: str = "instance",
    ) -> None:
        super().__init__()
        self.conv1 = ConvBlock3D(in_ch, out_ch, kernel_size, norm=norm)
        self.conv2 = nn.Sequential(
            nn.Conv3d(out_ch, out_ch, kernel_size, padding=kernel_size // 2, bias=False),
            nn.InstanceNorm3d(out_ch, affine=True) if norm == "instance" else nn.BatchNorm3d(out_ch),
        )
        self.act = nn.LeakyReLU(0.2, inplace=True)
        self.skip = (
            nn.Conv3d(in_ch, out_ch, 1, bias=False) if in_ch != out_ch else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.conv2(self.conv1(x)) + self.skip(x))


class ModalityProjection(nn.Module):
    """Lightweight 1×1×1 convolution to project variable-channel input to a
    fixed feature dimension.  Used in multi-task models where different tasks
    have different numbers of input modalities.
    """

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.proj = nn.Sequential(
            nn.Conv3d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.InstanceNorm3d(out_channels, affine=True),
            nn.LeakyReLU(0.2, inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x)


class SqueezeExcite3D(nn.Module):
    """3-D squeeze-and-excitation channel recalibration."""

    def __init__(self, channels: int, reduction: int = 4) -> None:
        super().__init__()
        mid = max(channels // reduction, 1)
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool3d(1),
            nn.Flatten(),
            nn.Linear(channels, mid),
            nn.ReLU(inplace=True),
            nn.Linear(mid, channels),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.fc(x).unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
        return x * w
