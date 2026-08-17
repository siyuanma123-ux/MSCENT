"""3D Conditional Denoising Diffusion Probabilistic Model (DDPM) for MRI synthesis.

Implements a conditional diffusion model as a SOTA baseline (E7).
The model learns to generate target MRI sequences conditioned on
available input sequences through iterative denoising.

Architecture:
    - Conditional 3D U-Net with time-step embedding
    - Cosine noise schedule (Nichol & Dhariwal, 2021)
    - DDPM sampling + DDIM accelerated sampling

Usage::

    diffusion = GaussianDiffusion3D.from_config(model_cfg)
    loss = diffusion.training_loss(target, condition)
    samples = diffusion.ddim_sample(condition, ddim_steps=50)
"""

from __future__ import annotations

import logging
import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)


# =========================================================================
#  Noise schedules
# =========================================================================


def cosine_beta_schedule(timesteps: int, s: float = 0.008) -> torch.Tensor:
    """Cosine schedule from Nichol & Dhariwal (2021)."""
    steps = timesteps + 1
    t = torch.linspace(0, timesteps, steps) / timesteps
    alphas_cumprod = torch.cos((t + s) / (1 + s) * math.pi * 0.5) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1.0 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    return torch.clamp(betas, 0.0001, 0.9999)


def linear_beta_schedule(timesteps: int, beta_start: float = 1e-4, beta_end: float = 0.02) -> torch.Tensor:
    return torch.linspace(beta_start, beta_end, timesteps)


# =========================================================================
#  Time-step embedding
# =========================================================================


class SinusoidalTimeEmbedding(nn.Module):
    """Sinusoidal positional encoding for diffusion time steps."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        device = t.device
        half = self.dim // 2
        emb = math.log(10000) / (half - 1)
        emb = torch.exp(torch.arange(half, device=device) * -emb)
        emb = t[:, None].float() * emb[None, :]
        return torch.cat([emb.sin(), emb.cos()], dim=-1)


# =========================================================================
#  3D U-Net blocks for diffusion
# =========================================================================


class TimeCondResBlock3D(nn.Module):
    """Residual block with time-step conditioning injection."""

    def __init__(self, in_ch: int, out_ch: int, time_dim: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.norm1 = nn.GroupNorm(min(32, in_ch), in_ch)
        self.conv1 = nn.Conv3d(in_ch, out_ch, 3, padding=1, bias=False)
        self.time_proj = nn.Linear(time_dim, out_ch)
        self.norm2 = nn.GroupNorm(min(32, out_ch), out_ch)
        self.dropout = nn.Dropout3d(dropout)
        self.conv2 = nn.Conv3d(out_ch, out_ch, 3, padding=1, bias=False)
        self.skip = nn.Conv3d(in_ch, out_ch, 1, bias=False) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.norm1(x))
        h = self.conv1(h)
        h = h + self.time_proj(F.silu(t_emb))[:, :, None, None, None]
        h = F.silu(self.norm2(h))
        h = self.dropout(h)
        h = self.conv2(h)
        return h + self.skip(x)


class SelfAttention3D(nn.Module):
    """Multi-head self-attention on flattened spatial dimensions."""

    def __init__(self, channels: int, num_heads: int = 4) -> None:
        super().__init__()
        self.norm = nn.GroupNorm(min(32, channels), channels)
        self.attn = nn.MultiheadAttention(channels, num_heads, batch_first=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W, D = x.shape
        h = self.norm(x)
        h = h.reshape(B, C, -1).permute(0, 2, 1)
        h, _ = self.attn(h, h, h)
        h = h.permute(0, 2, 1).reshape(B, C, H, W, D)
        return x + h


class Downsample3D(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv = nn.Conv3d(channels, channels, 3, stride=2, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class Upsample3D(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv = nn.Conv3d(channels, channels, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, scale_factor=2, mode="trilinear", align_corners=False)
        return self.conv(x)


# =========================================================================
#  Conditional 3D U-Net
# =========================================================================


class ConditionalUNet3D(nn.Module):
    """3D U-Net conditioned on input modalities and diffusion time step.

    The condition (input MRI sequences) is concatenated channel-wise with
    the noisy target before being fed into the network.

    Parameters
    ----------
    in_channels : int
        Channels of noisy target (typically 1).
    cond_channels : int
        Channels of condition input (number of input modalities).
    base_channels : int
        Base channel count; doubled at each level.
    channel_mult : tuple
        Channel multiplier at each U-Net level.
    num_res_blocks : int
        Residual blocks per level.
    attention_levels : tuple
        Which levels to apply self-attention (0-indexed from top).
    time_dim : int
        Dimensionality of time-step embedding.
    dropout : float
        Dropout rate in residual blocks.
    """

    def __init__(
        self,
        in_channels: int = 1,
        cond_channels: int = 2,
        base_channels: int = 64,
        channel_mult: tuple[int, ...] = (1, 2, 4, 8),
        num_res_blocks: int = 2,
        attention_levels: tuple[int, ...] = (2, 3),
        time_dim: int = 256,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.time_dim = time_dim

        self.time_embed = nn.Sequential(
            SinusoidalTimeEmbedding(time_dim),
            nn.Linear(time_dim, time_dim * 4),
            nn.SiLU(),
            nn.Linear(time_dim * 4, time_dim),
        )

        total_in = in_channels + cond_channels
        self.input_conv = nn.Conv3d(total_in, base_channels, 3, padding=1)

        channels = [base_channels * m for m in channel_mult]
        self.down_blocks = nn.ModuleList()
        self.down_samples = nn.ModuleList()

        ch = base_channels
        for level, out_ch in enumerate(channels):
            blocks = nn.ModuleList()
            for _ in range(num_res_blocks):
                blocks.append(TimeCondResBlock3D(ch, out_ch, time_dim, dropout))
                if level in attention_levels:
                    blocks.append(SelfAttention3D(out_ch))
                ch = out_ch
            self.down_blocks.append(blocks)
            if level < len(channels) - 1:
                self.down_samples.append(Downsample3D(ch))
            else:
                self.down_samples.append(nn.Identity())

        self.mid_block1 = TimeCondResBlock3D(ch, ch, time_dim, dropout)
        self.mid_attn = SelfAttention3D(ch)
        self.mid_block2 = TimeCondResBlock3D(ch, ch, time_dim, dropout)

        self.up_blocks = nn.ModuleList()
        self.up_samples = nn.ModuleList()

        for level in reversed(range(len(channels))):
            out_ch = channels[level]
            skip_ch = channels[level]
            blocks = nn.ModuleList()
            for i in range(num_res_blocks + 1):
                in_ch = ch + skip_ch if i == 0 else out_ch
                blocks.append(TimeCondResBlock3D(in_ch, out_ch, time_dim, dropout))
                if level in attention_levels:
                    blocks.append(SelfAttention3D(out_ch))
            ch = out_ch
            self.up_blocks.append(blocks)
            if level > 0:
                self.up_samples.append(Upsample3D(ch))
            else:
                self.up_samples.append(nn.Identity())

        self.out_norm = nn.GroupNorm(min(32, ch), ch)
        self.out_conv = nn.Conv3d(ch, in_channels, 3, padding=1)
        nn.init.zeros_(self.out_conv.weight)
        nn.init.zeros_(self.out_conv.bias)

    def forward(self, x_noisy: torch.Tensor, t: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        """Predict noise from noisy input.

        Parameters
        ----------
        x_noisy : [B, 1, H, W, D]
            Noisy target volume.
        t : [B]
            Integer time steps.
        condition : [B, C_cond, H, W, D]
            Condition input modalities.

        Returns
        -------
        [B, 1, H, W, D] predicted noise.
        """
        t_emb = self.time_embed(t)
        h = self.input_conv(torch.cat([x_noisy, condition], dim=1))

        skips = []
        for blocks, downsample in zip(self.down_blocks, self.down_samples):
            for block in blocks:
                if isinstance(block, TimeCondResBlock3D):
                    h = block(h, t_emb)
                else:
                    h = block(h)
            skips.append(h)
            if not isinstance(downsample, nn.Identity):
                h = downsample(h)

        h = self.mid_block1(h, t_emb)
        h = self.mid_attn(h)
        h = self.mid_block2(h, t_emb)

        for blocks, upsample in zip(self.up_blocks, self.up_samples):
            skip = skips.pop()
            if h.shape[2:] != skip.shape[2:]:
                h = F.interpolate(h, size=skip.shape[2:], mode="trilinear", align_corners=False)
            h = torch.cat([h, skip], dim=1)
            first = True
            for block in blocks:
                if isinstance(block, TimeCondResBlock3D):
                    h = block(h, t_emb)
                    first = False
                else:
                    h = block(h)
            if not isinstance(upsample, nn.Identity):
                h = upsample(h)

        h = F.silu(self.out_norm(h))
        return self.out_conv(h)


# =========================================================================
#  Gaussian Diffusion
# =========================================================================


class GaussianDiffusion3D(nn.Module):
    """Gaussian Diffusion wrapper for training and sampling.

    Parameters
    ----------
    model : ConditionalUNet3D
        The noise-prediction network.
    timesteps : int
        Total diffusion steps T.
    beta_schedule : str
        ``"cosine"`` or ``"linear"``.
    """

    def __init__(
        self,
        model: ConditionalUNet3D,
        timesteps: int = 1000,
        beta_schedule: str = "cosine",
    ) -> None:
        super().__init__()
        self.model = model
        self.T = timesteps

        if beta_schedule == "cosine":
            betas = cosine_beta_schedule(timesteps)
        else:
            betas = linear_beta_schedule(timesteps)

        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        alphas_cumprod_prev = F.pad(alphas_cumprod[:-1], (1, 0), value=1.0)

        self.register_buffer("betas", betas)
        self.register_buffer("alphas_cumprod", alphas_cumprod)
        self.register_buffer("alphas_cumprod_prev", alphas_cumprod_prev)
        self.register_buffer("sqrt_alphas_cumprod", torch.sqrt(alphas_cumprod))
        self.register_buffer("sqrt_one_minus_alphas_cumprod", torch.sqrt(1.0 - alphas_cumprod))
        self.register_buffer("sqrt_recip_alphas", torch.sqrt(1.0 / alphas))

        posterior_variance = betas * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod)
        self.register_buffer("posterior_variance", posterior_variance)
        self.register_buffer("posterior_log_variance_clipped",
                             torch.log(torch.clamp(posterior_variance, min=1e-20)))

    def _extract(self, a: torch.Tensor, t: torch.Tensor, x_shape: tuple) -> torch.Tensor:
        """Gather schedule values at time steps t and reshape for broadcasting."""
        out = a.gather(-1, t)
        return out.reshape(t.shape[0], *((1,) * (len(x_shape) - 1)))

    def q_sample(self, x0: torch.Tensor, t: torch.Tensor, noise: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Forward diffusion: add noise to x0 at time step t."""
        if noise is None:
            noise = torch.randn_like(x0)
        sqrt_alpha = self._extract(self.sqrt_alphas_cumprod, t, x0.shape)
        sqrt_one_minus_alpha = self._extract(self.sqrt_one_minus_alphas_cumprod, t, x0.shape)
        return sqrt_alpha * x0 + sqrt_one_minus_alpha * noise

    def training_loss(self, x0: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        """Compute simple epsilon-prediction MSE loss.

        Parameters
        ----------
        x0 : [B, 1, H, W, D]
            Clean target volume.
        condition : [B, C, H, W, D]
            Input modality condition.

        Returns
        -------
        Scalar loss tensor.
        """
        B = x0.shape[0]
        t = torch.randint(0, self.T, (B,), device=x0.device, dtype=torch.long)
        noise = torch.randn_like(x0)
        x_noisy = self.q_sample(x0, t, noise)
        predicted_noise = self.model(x_noisy, t, condition)
        return F.mse_loss(predicted_noise, noise)

    @torch.no_grad()
    def p_sample(self, x_t: torch.Tensor, t: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        """Single DDPM reverse step."""
        predicted_noise = self.model(x_t, t, condition)

        betas_t = self._extract(self.betas, t, x_t.shape)
        sqrt_one_minus_alpha = self._extract(self.sqrt_one_minus_alphas_cumprod, t, x_t.shape)
        sqrt_recip_alpha = self._extract(self.sqrt_recip_alphas, t, x_t.shape)

        mean = sqrt_recip_alpha * (x_t - betas_t * predicted_noise / sqrt_one_minus_alpha)

        if t[0] > 0:
            variance = self._extract(self.posterior_variance, t, x_t.shape)
            noise = torch.randn_like(x_t)
            return mean + torch.sqrt(variance) * noise
        return mean

    @torch.no_grad()
    def p_sample_loop(self, condition: torch.Tensor, shape: Optional[tuple] = None) -> torch.Tensor:
        """Full DDPM sampling (T steps).

        Parameters
        ----------
        condition : [B, C, H, W, D]
        shape : optional output shape; defaults to [B, 1, H, W, D].
        """
        device = condition.device
        B = condition.shape[0]
        if shape is None:
            shape = (B, 1, *condition.shape[2:])

        x = torch.randn(shape, device=device)
        for t_val in reversed(range(self.T)):
            t = torch.full((B,), t_val, device=device, dtype=torch.long)
            x = self.p_sample(x, t, condition)
        return x

    @torch.no_grad()
    def ddim_sample(
        self,
        condition: torch.Tensor,
        ddim_steps: int = 50,
        eta: float = 0.0,
        shape: Optional[tuple] = None,
    ) -> torch.Tensor:
        """DDIM accelerated sampling (Song et al., 2020).

        Parameters
        ----------
        condition : [B, C, H, W, D]
        ddim_steps : number of denoising steps (<<T).
        eta : 0 = deterministic, 1 = DDPM equivalent.
        """
        device = condition.device
        B = condition.shape[0]
        if shape is None:
            shape = (B, 1, *condition.shape[2:])

        step_size = self.T // ddim_steps
        timesteps = list(range(0, self.T, step_size))
        timesteps = list(reversed(timesteps))

        x = torch.randn(shape, device=device)

        for i, t_val in enumerate(timesteps):
            t = torch.full((B,), t_val, device=device, dtype=torch.long)
            predicted_noise = self.model(x, t, condition)

            alpha_t = self._extract(self.alphas_cumprod, t, x.shape)
            if i + 1 < len(timesteps):
                t_prev = torch.full((B,), timesteps[i + 1], device=device, dtype=torch.long)
                alpha_prev = self._extract(self.alphas_cumprod, t_prev, x.shape)
            else:
                alpha_prev = torch.ones_like(alpha_t)

            x0_pred = (x - torch.sqrt(1.0 - alpha_t) * predicted_noise) / torch.sqrt(alpha_t)
            x0_pred = torch.clamp(x0_pred, -1.0, 1.0)

            sigma = eta * torch.sqrt((1 - alpha_prev) / (1 - alpha_t) * (1 - alpha_t / alpha_prev))
            dir_xt = torch.sqrt(1.0 - alpha_prev - sigma ** 2) * predicted_noise
            noise = torch.randn_like(x) if t_val > 0 else torch.zeros_like(x)
            x = torch.sqrt(alpha_prev) * x0_pred + dir_xt + sigma * noise

        return x

    @classmethod
    def from_config(cls, model_cfg: dict) -> "GaussianDiffusion3D":
        """Build from YAML config."""
        diff_cfg = model_cfg.get("diffusion", {})

        unet = ConditionalUNet3D(
            in_channels=model_cfg.get("out_channels", 1),
            cond_channels=model_cfg.get("in_channels", 2),
            base_channels=diff_cfg.get("base_channels", 64),
            channel_mult=tuple(diff_cfg.get("channel_mult", [1, 2, 4, 8])),
            num_res_blocks=diff_cfg.get("num_res_blocks", 2),
            attention_levels=tuple(diff_cfg.get("attention_levels", [2, 3])),
            time_dim=diff_cfg.get("time_dim", 256),
            dropout=diff_cfg.get("dropout", 0.1),
        )

        model = cls(
            model=unet,
            timesteps=diff_cfg.get("timesteps", 1000),
            beta_schedule=diff_cfg.get("beta_schedule", "cosine"),
        )

        n_params = sum(p.numel() for p in model.parameters()) / 1e6
        logger.info("Built GaussianDiffusion3D: %.2f M params, T=%d, schedule=%s",
                     n_params, model.T, diff_cfg.get("beta_schedule", "cosine"))
        return model
