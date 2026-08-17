"""3D PatchGAN discriminator for adversarial MRI sequence completion.

Implements the multi-scale patch-based discriminator used in
conditional image-to-image translation (pix2pix 3D variant).
The discriminator receives ``[condition, real/fake]`` concatenated
along the channel axis and produces a patch-wise probability map.

Supports:
    * Spectral normalisation for stable GAN training
    * Configurable depth (n_layers)
    * Multi-scale discrimination via ``MultiScaleDiscriminator``

Usage::

    D = PatchGAN3D(in_channels=4, base_filters=64, n_layers=3)
    real_patch = D(torch.cat([cond, real], dim=1))  # → [B, 1, h, w, d]
    fake_patch = D(torch.cat([cond, fake], dim=1))
"""

from __future__ import annotations

import functools
from typing import Any, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


def _get_norm(name: str, channels: int) -> nn.Module:
    if name == "instance":
        return nn.InstanceNorm3d(channels, affine=True)
    if name == "batch":
        return nn.BatchNorm3d(channels)
    if name == "none":
        return nn.Identity()
    raise ValueError(f"Unknown norm: {name}")


class PatchGAN3D(nn.Module):
    """3-D PatchGAN discriminator.

    Parameters
    ----------
    in_channels : int
        Number of input channels (condition + target channels).
    base_filters : int
        Filter count for the first layer (doubled each subsequent layer).
    n_layers : int
        Number of strided conv layers (controls receptive field).
    norm_name : str
        Normalisation type.
    use_spectral_norm : bool
        Apply spectral normalisation to all conv layers.
    """

    def __init__(
        self,
        in_channels: int = 4,
        base_filters: int = 64,
        n_layers: int = 3,
        norm_name: str = "instance",
        use_spectral_norm: bool = True,
    ) -> None:
        super().__init__()
        sn = nn.utils.spectral_norm if use_spectral_norm else (lambda x: x)

        layers: list[nn.Module] = [
            sn(nn.Conv3d(in_channels, base_filters, kernel_size=4, stride=2, padding=1)),
            nn.LeakyReLU(0.2, inplace=True),
        ]

        nf = base_filters
        for i in range(1, n_layers):
            nf_prev = nf
            nf = min(nf * 2, 512)
            layers += [
                sn(nn.Conv3d(nf_prev, nf, kernel_size=4, stride=2, padding=1, bias=False)),
                _get_norm(norm_name, nf),
                nn.LeakyReLU(0.2, inplace=True),
            ]

        nf_prev = nf
        nf = min(nf * 2, 512)
        layers += [
            sn(nn.Conv3d(nf_prev, nf, kernel_size=4, stride=1, padding=1, bias=False)),
            _get_norm(norm_name, nf),
            nn.LeakyReLU(0.2, inplace=True),
        ]

        layers.append(sn(nn.Conv3d(nf, 1, kernel_size=4, stride=1, padding=1)))

        self.model = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)


class MultiScaleDiscriminator(nn.Module):
    """Multi-scale PatchGAN: two discriminators at different resolutions.

    The input is processed at full resolution by D1 and at half resolution
    by D2, improving both local texture and global structure fidelity.
    """

    def __init__(
        self,
        in_channels: int = 4,
        base_filters: int = 64,
        n_layers: int = 3,
        norm_name: str = "instance",
        use_spectral_norm: bool = True,
        num_scales: int = 2,
    ) -> None:
        super().__init__()
        self.discriminators = nn.ModuleList()
        for _ in range(num_scales):
            self.discriminators.append(
                PatchGAN3D(in_channels, base_filters, n_layers, norm_name, use_spectral_norm)
            )
        self.downsample = nn.AvgPool3d(kernel_size=3, stride=2, padding=1, count_include_pad=False)

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        outputs: list[torch.Tensor] = []
        for i, D in enumerate(self.discriminators):
            if i > 0:
                x = self.downsample(x)
            outputs.append(D(x))
        return outputs


def build_discriminator(disc_cfg: dict[str, Any]) -> nn.Module:
    """Factory to construct a discriminator from config.

    Parameters
    ----------
    disc_cfg : dict
        The ``discriminator`` section from the YAML config.

    Returns
    -------
    PatchGAN3D or MultiScaleDiscriminator
    """
    arch = disc_cfg.get("architecture", "patchgan3d")
    in_ch = disc_cfg.get("in_channels", 4)
    nf = disc_cfg.get("base_filters", 64)
    n_layers = disc_cfg.get("n_layers", 3)
    norm = disc_cfg.get("norm_name", "instance")
    sn = disc_cfg.get("use_spectral_norm", True)
    num_scales = disc_cfg.get("num_scales", 1)

    if arch == "patchgan3d":
        if num_scales > 1:
            return MultiScaleDiscriminator(in_ch, nf, n_layers, norm, sn, num_scales)
        return PatchGAN3D(in_ch, nf, n_layers, norm, sn)
    raise ValueError(f"Unknown discriminator architecture: {arch}")


# =========================================================================
#  GAN loss utilities
# =========================================================================


class GANLoss(nn.Module):
    """Compute GAN loss in various modes.

    Supported modes: ``"vanilla"`` (BCE), ``"lsgan"`` (MSE), ``"wgan-gp"``.
    """

    def __init__(self, mode: str = "lsgan") -> None:
        super().__init__()
        self.mode = mode
        if mode == "vanilla":
            self.loss = nn.BCEWithLogitsLoss()
        elif mode == "lsgan":
            self.loss = nn.MSELoss()
        elif mode == "wgan-gp":
            self.loss = None
        else:
            raise ValueError(f"Unknown GAN mode: {mode}")

    def _get_target(self, pred: torch.Tensor, is_real: bool) -> torch.Tensor:
        val = 1.0 if is_real else 0.0
        return torch.full_like(pred, val)

    def forward(self, pred: torch.Tensor, is_real: bool) -> torch.Tensor:
        if isinstance(pred, list):
            return sum(self(p, is_real) for p in pred) / len(pred)

        if self.mode == "wgan-gp":
            return -pred.mean() if is_real else pred.mean()
        return self.loss(pred, self._get_target(pred, is_real))


def gradient_penalty(
    discriminator: nn.Module,
    real: torch.Tensor,
    fake: torch.Tensor,
    condition: torch.Tensor,
    lambda_gp: float = 10.0,
) -> torch.Tensor:
    """Compute WGAN-GP gradient penalty."""
    alpha = torch.rand(real.size(0), 1, 1, 1, 1, device=real.device)
    interp = (alpha * real + (1 - alpha) * fake).requires_grad_(True)
    d_input = torch.cat([condition, interp], dim=1)
    d_out = discriminator(d_input)
    if isinstance(d_out, list):
        d_out = d_out[0]

    grads = torch.autograd.grad(
        outputs=d_out, inputs=interp,
        grad_outputs=torch.ones_like(d_out),
        create_graph=True, retain_graph=True, only_inputs=True,
    )[0]
    grads = grads.reshape(grads.size(0), -1)
    penalty = lambda_gp * ((grads.norm(2, dim=1) - 1) ** 2).mean()
    return penalty
