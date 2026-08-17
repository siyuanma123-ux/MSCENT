"""MSC-Net v3 — Multi-Sequence Completion Network (Nature BME edition).

Architecture: Wavelet-Aware Dual-Encoder with Mamba-Attention Hybrid
              and Adaptive Cross-Modal Fusion.

Key improvements over v2:

1. **Wavelet frequency branch** — parallel 3-D Haar DWT/IDWT path that
   explicitly separates low-frequency structure from high-frequency detail.
   Enables targeted supervision on HF subbands (critical for T2).
2. **Mamba-Attention hybrid bottleneck** — selective state-space block
   (linear complexity) combined with multi-head self-attention for both
   efficient long-range modeling and precise spatial reasoning.
3. **Adaptive cross-modal attention fusion** — replaces pairwise gating with
   cross-attention + learnable per-modality importance weights.  Scales to
   any number of input modalities without combinatorial explosion.
4. **Multi-scale window attention in decoder** — adds windowed self-attention
   at the two finest decoder levels for high-resolution detail recovery.
5. **Learnable modality embeddings** — each input modality receives a
   distinct embedding, letting the network reason about *which* modality
   it is processing.
6. **Full 3-D Sobel edge detector** — computes gradients along all three
   spatial axes (x, y, z) for volumetric edge preservation.

Single-task interface::

    model = MSCNetV3.from_config(model_cfg)
    out   = model(x)   # x: [B, C_in, H, W, D]
    # out["pred"]:  [B, C_out, H, W, D]
    # out["ds1"], out["ds2"]: deep supervision (training only)
    # out["hf_pred"], out["hf_target"]: wavelet HF maps (training only)
"""

from __future__ import annotations

import logging
import math
from typing import Any, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
#  Normalization helper
# ---------------------------------------------------------------------------

class _Norm(nn.Module):
    def __init__(self, ch: int, kind: str = "instance") -> None:
        super().__init__()
        self.norm = (
            nn.InstanceNorm3d(ch, affine=True)
            if kind == "instance"
            else nn.BatchNorm3d(ch)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(x)


# ---------------------------------------------------------------------------
#  Basic blocks
# ---------------------------------------------------------------------------

class ConvBN(nn.Module):
    def __init__(self, inc: int, outc: int, k: int = 3,
                 s: int | Sequence[int] = 1, norm: str = "instance") -> None:
        super().__init__()
        self.conv = nn.Conv3d(inc, outc, k, stride=s, padding=k // 2, bias=False)
        self.bn = _Norm(outc, norm)
        self.act = nn.LeakyReLU(0.2, inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn(self.conv(x)))


class SEBlock(nn.Module):
    def __init__(self, ch: int, r: int = 4) -> None:
        super().__init__()
        mid = max(ch // r, 8)
        self.pool = nn.AdaptiveAvgPool3d(1)
        self.fc = nn.Sequential(
            nn.Linear(ch, mid, bias=False), nn.ReLU(inplace=True),
            nn.Linear(mid, ch, bias=False), nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c = x.shape[:2]
        w = self.fc(self.pool(x).view(b, c)).view(b, c, 1, 1, 1)
        return x * w


class ResBlock(nn.Module):
    def __init__(self, ch: int, norm: str = "instance", se: bool = True) -> None:
        super().__init__()
        self.body = nn.Sequential(
            _Norm(ch, norm), nn.LeakyReLU(0.2, inplace=True),
            nn.Conv3d(ch, ch, 3, padding=1, bias=False),
            _Norm(ch, norm), nn.LeakyReLU(0.2, inplace=True),
            nn.Conv3d(ch, ch, 3, padding=1, bias=False),
        )
        self.se = SEBlock(ch) if se else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.se(self.body(x))


# ---------------------------------------------------------------------------
#  3-D Haar Wavelet Transform (no extra dependencies)
# ---------------------------------------------------------------------------

class HaarDWT3D(nn.Module):
    """Forward 3-D Haar discrete wavelet transform.

    Splits input into 8 subbands: LLL, LLH, LHL, LHH, HLL, HLH, HHL, HHH.
    Returns (low_freq [B,C,H/2,W/2,D/2], high_freq [B,7C,H/2,W/2,D/2]).
    """

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        B, C, H, W, D = x.shape
        h = H - H % 2
        w = W - W % 2
        d = D - D % 2
        x = x[:, :, :h, :w, :d]

        x_ll = (x[:, :, 0::2, :, :] + x[:, :, 1::2, :, :]) * 0.5
        x_lh = (x[:, :, 0::2, :, :] - x[:, :, 1::2, :, :]) * 0.5

        ll_l = (x_ll[:, :, :, 0::2, :] + x_ll[:, :, :, 1::2, :]) * 0.5
        ll_h = (x_ll[:, :, :, 0::2, :] - x_ll[:, :, :, 1::2, :]) * 0.5
        lh_l = (x_lh[:, :, :, 0::2, :] + x_lh[:, :, :, 1::2, :]) * 0.5
        lh_h = (x_lh[:, :, :, 0::2, :] - x_lh[:, :, :, 1::2, :]) * 0.5

        lll = (ll_l[:, :, :, :, 0::2] + ll_l[:, :, :, :, 1::2]) * 0.5
        llh = (ll_l[:, :, :, :, 0::2] - ll_l[:, :, :, :, 1::2]) * 0.5
        lhl = (ll_h[:, :, :, :, 0::2] + ll_h[:, :, :, :, 1::2]) * 0.5
        lhh = (ll_h[:, :, :, :, 0::2] - ll_h[:, :, :, :, 1::2]) * 0.5
        hll = (lh_l[:, :, :, :, 0::2] + lh_l[:, :, :, :, 1::2]) * 0.5
        hlh = (lh_l[:, :, :, :, 0::2] - lh_l[:, :, :, :, 1::2]) * 0.5
        hhl = (lh_h[:, :, :, :, 0::2] + lh_h[:, :, :, :, 1::2]) * 0.5
        hhh = (lh_h[:, :, :, :, 0::2] - lh_h[:, :, :, :, 1::2]) * 0.5

        low = lll
        high = torch.cat([llh, lhl, lhh, hll, hlh, hhl, hhh], dim=1)
        return low, high


class HaarIDWT3D(nn.Module):
    """Inverse 3-D Haar discrete wavelet transform."""

    def forward(self, low: torch.Tensor, high: torch.Tensor) -> torch.Tensor:
        C = low.shape[1]
        llh, lhl, lhh, hll, hlh, hhl, hhh = high.chunk(7, dim=1)
        lll = low

        ll_l = torch.stack([lll + llh, lll - llh], dim=-1).reshape(
            lll.shape[0], C, lll.shape[2], lll.shape[3], lll.shape[4] * 2)
        ll_h = torch.stack([lhl + lhh, lhl - lhh], dim=-1).reshape(
            lhl.shape[0], C, lhl.shape[2], lhl.shape[3], lhl.shape[4] * 2)
        lh_l = torch.stack([hll + hlh, hll - hlh], dim=-1).reshape(
            hll.shape[0], C, hll.shape[2], hll.shape[3], hll.shape[4] * 2)
        lh_h = torch.stack([hhl + hhh, hhl - hhh], dim=-1).reshape(
            hhl.shape[0], C, hhl.shape[2], hhl.shape[3], hhl.shape[4] * 2)

        x_ll = torch.stack([ll_l + ll_h, ll_l - ll_h], dim=4).reshape(
            ll_l.shape[0], C, ll_l.shape[2], ll_l.shape[3] * 2, ll_l.shape[4])
        x_lh = torch.stack([lh_l + lh_h, lh_l - lh_h], dim=4).reshape(
            lh_l.shape[0], C, lh_l.shape[2], lh_l.shape[3] * 2, lh_l.shape[4])

        x = torch.stack([x_ll + x_lh, x_ll - x_lh], dim=3).reshape(
            x_ll.shape[0], C, x_ll.shape[2] * 2, x_ll.shape[3], x_ll.shape[4])
        return x


# ---------------------------------------------------------------------------
#  Wavelet Feature Processor
# ---------------------------------------------------------------------------

class WaveletFeatureProcessor(nn.Module):
    """Process features in wavelet domain with separate HF/LF paths."""

    def __init__(self, ch: int, norm: str = "instance") -> None:
        super().__init__()
        self.dwt = HaarDWT3D()
        self.idwt = HaarIDWT3D()
        self.lf_proc = nn.Sequential(
            ConvBN(ch, ch, 3, norm=norm),
            ResBlock(ch, norm=norm),
        )
        self.hf_proc = nn.Sequential(
            ConvBN(ch * 7, ch * 7, 3, norm=norm),
            nn.Conv3d(ch * 7, ch * 7, 3, padding=1, bias=False),
            _Norm(ch * 7, norm),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.gate = nn.Sequential(
            nn.Conv3d(ch * 8, ch, 1, bias=False),
            nn.Sigmoid(),
        )
        self.merge = ConvBN(ch, ch, 1, norm=norm)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        low, high = self.dwt(x)
        low_proc = self.lf_proc(low)
        high_proc = self.hf_proc(high)

        recon = self.idwt(low_proc, high_proc)
        if recon.shape[2:] != x.shape[2:]:
            recon = F.interpolate(recon, size=x.shape[2:], mode="trilinear",
                                  align_corners=False)

        gate_input = torch.cat([
            low_proc,
            F.adaptive_avg_pool3d(high_proc, low_proc.shape[2:])
        ], dim=1)
        g = self.gate(gate_input)
        g_up = F.interpolate(g, size=x.shape[2:], mode="trilinear",
                             align_corners=False)

        out = x + g_up * self.merge(recon)
        hf_energy = high_proc.abs().mean(dim=1, keepdim=True)
        return out, hf_energy


# ---------------------------------------------------------------------------
#  Selective State-Space Block (lightweight Mamba-style, no CUDA kernel)
# ---------------------------------------------------------------------------

class SelectiveSSMBlock(nn.Module):
    """Simplified selective state-space block with linear complexity.

    Captures long-range dependencies via:
    1. Depthwise 1-D conv for local context
    2. Selective gating for content-dependent filtering
    3. Bidirectional scan for spatial coverage
    """

    def __init__(self, ch: int, d_state: int = 16, expand: int = 2) -> None:
        super().__init__()
        inner = ch * expand
        self.norm = nn.LayerNorm(ch)
        self.in_proj = nn.Linear(ch, inner * 2, bias=False)
        self.conv = nn.Conv1d(inner, inner, kernel_size=4, padding=2,
                              groups=inner, bias=True)
        self.act = nn.SiLU(inplace=False)
        self.dt_proj = nn.Linear(inner, inner, bias=True)
        self.A_log = nn.Parameter(torch.randn(inner, d_state) * 0.1)
        self.D = nn.Parameter(torch.ones(inner))
        self.out_proj = nn.Linear(inner, ch, bias=False)

    def _ssm_scan(self, u: torch.Tensor) -> torch.Tensor:
        B, L, D = u.shape
        d_state = self.A_log.shape[1]
        A = -torch.exp(self.A_log.float())

        dt = self.dt_proj(u).float()
        dt = F.softplus(dt)

        dA = torch.einsum("bld,dn->bldn", dt, A).exp()
        dB = dt.unsqueeze(-1).expand(-1, -1, -1, d_state) * 0.1

        h = torch.zeros(B, D, d_state, device=u.device, dtype=u.dtype)
        ys = []
        for i in range(L):
            h = dA[:, i] * h + dB[:, i] * u[:, i].unsqueeze(-1)
            y = (h.sum(dim=-1))
            ys.append(y)

        return torch.stack(ys, dim=1) + u * self.D.unsqueeze(0).unsqueeze(0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C = x.shape[:2]
        spatial = x.shape[2:]
        tokens = x.reshape(B, C, -1).permute(0, 2, 1)

        residual = tokens
        tokens = self.norm(tokens)
        xz = self.in_proj(tokens)
        x_branch, z = xz.chunk(2, dim=-1)

        x_conv = self.conv(x_branch.transpose(1, 2))[:, :, :x_branch.shape[1]]
        x_conv = x_conv.transpose(1, 2)
        x_conv = self.act(x_conv)

        y_fwd = self._ssm_scan(x_conv)
        y_bwd = self._ssm_scan(x_conv.flip(1)).flip(1)
        y = (y_fwd + y_bwd) * 0.5

        out = y * self.act(z)
        out = self.out_proj(out)
        out = out + residual

        return out.permute(0, 2, 1).reshape(B, C, *spatial)


# ---------------------------------------------------------------------------
#  Multi-Head Self-Attention (for bottleneck)
# ---------------------------------------------------------------------------

class TransformerBlock(nn.Module):
    def __init__(self, ch: int, num_heads: int = 8, dropout: float = 0.1) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(ch)
        self.attn = nn.MultiheadAttention(ch, num_heads, dropout=dropout,
                                          batch_first=True)
        self.ff = nn.Sequential(
            nn.LayerNorm(ch),
            nn.Linear(ch, ch * 4), nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ch * 4, ch),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C = x.shape[:2]
        spatial = x.shape[2:]
        tokens = x.reshape(B, C, -1).permute(0, 2, 1)

        normed = self.norm(tokens)
        attn_out, _ = self.attn(normed, normed, normed)
        tokens = tokens + attn_out
        tokens = tokens + self.ff(tokens)

        return tokens.permute(0, 2, 1).reshape(B, C, *spatial)


# ---------------------------------------------------------------------------
#  Window Attention for high-resolution decoder levels
# ---------------------------------------------------------------------------

class WindowAttention3D(nn.Module):
    """Windowed self-attention for 3-D feature maps.

    Partitions the volume into non-overlapping windows, applies MHSA within
    each window, and reassembles.  Keeps cost manageable at high resolution.
    """

    def __init__(self, ch: int, window_size: tuple[int, ...] = (4, 4, 4),
                 num_heads: int = 4) -> None:
        super().__init__()
        self.window_size = window_size
        self.norm = nn.LayerNorm(ch)
        self.attn = nn.MultiheadAttention(ch, num_heads, batch_first=True)
        self.ff = nn.Sequential(
            nn.LayerNorm(ch), nn.Linear(ch, ch * 2), nn.GELU(),
            nn.Linear(ch * 2, ch),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W, D = x.shape
        wh, ww, wd = self.window_size

        ph = (wh - H % wh) % wh
        pw = (ww - W % ww) % ww
        pd = (wd - D % wd) % wd
        if ph > 0 or pw > 0 or pd > 0:
            x = F.pad(x, (0, pd, 0, pw, 0, ph))

        _, _, Hp, Wp, Dp = x.shape
        nh, nw, nd = Hp // wh, Wp // ww, Dp // wd

        windows = x.reshape(B, C, nh, wh, nw, ww, nd, wd)
        windows = windows.permute(0, 2, 4, 6, 3, 5, 7, 1)
        windows = windows.reshape(B * nh * nw * nd, wh * ww * wd, C)

        normed = self.norm(windows)
        attn_out, _ = self.attn(normed, normed, normed)
        windows = windows + attn_out
        windows = windows + self.ff(windows)

        windows = windows.reshape(B, nh, nw, nd, wh, ww, wd, C)
        windows = windows.permute(0, 7, 1, 4, 2, 5, 3, 6)
        out = windows.reshape(B, C, Hp, Wp, Dp)

        if ph > 0 or pw > 0 or pd > 0:
            out = out[:, :, :H, :W, :D]
        return out


# ---------------------------------------------------------------------------
#  Adaptive Cross-Modal Attention Fusion
# ---------------------------------------------------------------------------

class AdaptiveCrossModalFusion(nn.Module):
    """Cross-attention fusion with learnable modality importance.

    Unlike v2's pairwise gating + averaging, this module:
    1. Learns a per-modality importance score (adaptive to content)
    2. Uses cross-attention where a shared query attends to all modalities
    3. Applies SE recalibration on the fused result
    """

    def __init__(self, ch: int, max_modalities: int = 4,
                 num_heads: int = 4, norm: str = "instance") -> None:
        super().__init__()
        self.ch = ch
        self.importance_net = nn.Sequential(
            nn.AdaptiveAvgPool3d(1),
            nn.Flatten(),
            nn.Linear(ch, ch // 4),
            nn.ReLU(inplace=True),
            nn.Linear(ch // 4, 1),
        )
        self.query_proj = nn.Conv3d(ch, ch, 1, bias=False)
        self.key_proj = nn.Conv3d(ch, ch, 1, bias=False)
        self.value_proj = nn.Conv3d(ch, ch, 1, bias=False)
        self.num_heads = num_heads

        self.merge = nn.Sequential(
            ConvBN(ch, ch, 3, norm=norm),
            SEBlock(ch),
        )
        self.gate = nn.Sequential(
            nn.Conv3d(ch * 2, ch, 1, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, features: list[torch.Tensor]) -> torch.Tensor:
        n = len(features)
        if n == 1:
            return features[0]

        weights = []
        for f in features:
            w = self.importance_net(f)
            weights.append(w)
        weights = torch.softmax(torch.cat(weights, dim=-1), dim=-1)

        weighted_sum = sum(
            w.view(-1, 1, 1, 1, 1) * f
            for w, f in zip(weights.unbind(dim=-1), features)
        )

        B, C, H, W, D = weighted_sum.shape
        head_dim = C // self.num_heads

        q_pool = F.adaptive_avg_pool3d(self.query_proj(weighted_sum), 1)
        k_list = [F.adaptive_avg_pool3d(self.key_proj(f), 1) for f in features]
        v_list = [F.adaptive_avg_pool3d(self.value_proj(f), 1) for f in features]

        q_h = q_pool.flatten(2).reshape(B, self.num_heads, 1, head_dim)
        k_h = (torch.stack(k_list, dim=1).flatten(3)
               .reshape(B, n, self.num_heads, head_dim)
               .permute(0, 2, 1, 3))
        v_h = (torch.stack(v_list, dim=1).flatten(3)
               .reshape(B, n, self.num_heads, head_dim)
               .permute(0, 2, 1, 3))

        scale = head_dim ** -0.5
        attn = torch.matmul(q_h, k_h.transpose(-2, -1)) * scale
        attn = attn.softmax(dim=-1)
        out = torch.matmul(attn, v_h)

        channel_attn = out.reshape(B, C, 1, 1, 1)
        modulated = weighted_sum * channel_attn
        fused = self.merge(modulated)

        g = self.gate(torch.cat([fused, weighted_sum], dim=1))
        return g * fused + (1 - g) * weighted_sum


# ---------------------------------------------------------------------------
#  Encoder stage
# ---------------------------------------------------------------------------

class EncoderStage(nn.Module):
    def __init__(self, inc: int, outc: int, stride: Sequence[int],
                 n_res: int = 2, norm: str = "instance") -> None:
        super().__init__()
        layers: list[nn.Module] = []
        if any(s > 1 for s in stride):
            layers.append(nn.Conv3d(inc, outc, kernel_size=stride, stride=stride,
                                    bias=False))
            layers.append(_Norm(outc, norm))
            layers.append(nn.LeakyReLU(0.2, inplace=True))
        else:
            layers.append(ConvBN(inc, outc, 3, norm=norm))
        for _ in range(n_res):
            layers.append(ResBlock(outc, norm=norm))
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


# ---------------------------------------------------------------------------
#  Decoder stage with attention gating + optional window attention
# ---------------------------------------------------------------------------

class AttentionGate(nn.Module):
    def __init__(self, g_ch: int, x_ch: int, inter_ch: int) -> None:
        super().__init__()
        self.wg = nn.Conv3d(g_ch, inter_ch, 1, bias=False)
        self.wx = nn.Conv3d(x_ch, inter_ch, 1, bias=False)
        self.psi = nn.Sequential(nn.Conv3d(inter_ch, 1, 1, bias=False), nn.Sigmoid())
        self.act = nn.ReLU(inplace=True)

    def forward(self, g: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        g_up = F.interpolate(self.wg(g), size=x.shape[2:], mode="trilinear",
                             align_corners=False)
        return x * self.psi(self.act(g_up + self.wx(x)))


class DecoderStage(nn.Module):
    def __init__(self, inc: int, skip_ch: int, outc: int,
                 up_kernel: Sequence[int], norm: str = "instance",
                 use_window_attn: bool = False,
                 window_size: tuple[int, ...] = (4, 4, 4)) -> None:
        super().__init__()
        self.up = nn.ConvTranspose3d(inc, inc, kernel_size=up_kernel,
                                     stride=up_kernel, bias=False)
        self.att_gate = AttentionGate(inc, skip_ch, skip_ch // 2)
        self.conv = nn.Sequential(
            ConvBN(inc + skip_ch, outc, 3, norm=norm),
            ResBlock(outc, norm=norm),
        )
        self.win_attn = (
            WindowAttention3D(outc, window_size=window_size, num_heads=4)
            if use_window_attn else None
        )

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.up(x)
        if x.shape[2:] != skip.shape[2:]:
            diff = [s - xd for s, xd in zip(skip.shape[2:], x.shape[2:])]
            pad: list[int] = []
            for d in reversed(diff):
                pad.extend([d // 2, d - d // 2])
            x = F.pad(x, pad)

        skip = self.att_gate(x, skip)
        out = self.conv(torch.cat([x, skip], dim=1))

        if self.win_attn is not None:
            out = out + self.win_attn(out)
        return out


# ---------------------------------------------------------------------------
#  Full 3-D Sobel Edge Detector
# ---------------------------------------------------------------------------

class SobelEdge3DFull(nn.Module):
    """3-D Sobel edge detector computing gradients along all three axes."""

    def __init__(self) -> None:
        super().__init__()
        k = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]],
                         dtype=torch.float32)
        kx = k.unsqueeze(0).unsqueeze(0).unsqueeze(-1)
        ky = k.T.unsqueeze(0).unsqueeze(0).unsqueeze(-1)
        kz = k.unsqueeze(0).unsqueeze(0).unsqueeze(2)
        self.register_buffer("kx", kx)
        self.register_buffer("ky", ky)
        self.register_buffer("kz", kz)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        p = 1
        x_pad_xy = F.pad(x, [0, 0, p, p, p, p], mode="replicate")
        ex = F.conv3d(x_pad_xy, self.kx)
        ey = F.conv3d(x_pad_xy, self.ky)

        x_pad_z = F.pad(x, [p, p, 0, 0, 0, 0], mode="replicate")
        ez = F.conv3d(x_pad_z, self.kz)

        if ez.shape[2:] != ex.shape[2:]:
            ez = F.interpolate(ez, size=ex.shape[2:], mode="trilinear",
                               align_corners=False)

        return torch.sqrt(ex ** 2 + ey ** 2 + ez ** 2 + 1e-6)


# ---------------------------------------------------------------------------
#  Main Model: MSCNet v3
# ---------------------------------------------------------------------------

class MSCNetV3(nn.Module):
    """Multi-Sequence Completion Network v3.

    Parameters
    ----------
    in_channels : int
        Number of input modalities (each treated as 1-channel volume).
    out_channels : int
        Output channels (typically 1).
    channels : list[int]
        Feature channels per encoder level, e.g. [32, 64, 128, 256, 512].
    strides : list[list[int]]
        Downsampling strides per level.
    n_res_per_level : int
        ResBlocks per encoder level.
    use_mamba : bool
        Use selective SSM block in bottleneck.
    use_transformer : bool
        Use transformer attention in bottleneck.
    transformer_heads : int
        Number of attention heads.
    use_wavelet : bool
        Enable wavelet frequency branch.
    wavelet_levels : list[int]
        Which encoder levels get wavelet processing (0-indexed).
    window_attn_levels : list[int]
        Which decoder levels (0=finest) get window attention.
    deep_supervision : bool
        Return auxiliary outputs at intermediate scales.
    norm : str
        Normalization type.
    """

    def __init__(
        self,
        in_channels: int = 2,
        out_channels: int = 1,
        channels: list[int] | None = None,
        strides: list[list[int]] | None = None,
        upsample_kernel_size: list[list[int]] | None = None,
        n_res_per_level: int = 2,
        use_mamba: bool = True,
        use_transformer: bool = True,
        transformer_heads: int = 8,
        use_wavelet: bool = True,
        wavelet_levels: list[int] | None = None,
        window_attn_levels: list[int] | None = None,
        deep_supervision: bool = True,
        norm: str = "instance",
    ) -> None:
        super().__init__()
        ch = channels or [32, 64, 128, 256, 512]
        strides = strides or [[1, 1, 1], [2, 2, 1], [2, 2, 2], [2, 2, 2], [2, 2, 2]]
        upsample_kernel_size = upsample_kernel_size or strides[1:]
        assert len(ch) == len(strides)

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.n_levels = len(ch)
        self.deep_supervision = deep_supervision
        self.use_wavelet = use_wavelet

        n_mods = in_channels
        wavelet_levels = wavelet_levels if wavelet_levels is not None else [0, 1]
        window_attn_levels = window_attn_levels if window_attn_levels is not None else [0, 1]

        # --- Learnable modality embeddings ---
        self.mod_embeddings = nn.ParameterList([
            nn.Parameter(torch.randn(1, 1, 1, 1, 1) * 0.02)
            for _ in range(n_mods)
        ])

        # --- Modality-specific encoders ---
        self.mod_encoders = nn.ModuleList()
        for _ in range(n_mods):
            enc = nn.ModuleList()
            for lvl in range(self.n_levels):
                inc = 1 if lvl == 0 else ch[lvl - 1]
                enc.append(EncoderStage(inc, ch[lvl], strides[lvl],
                                        n_res=n_res_per_level, norm=norm))
            self.mod_encoders.append(enc)

        # --- Adaptive cross-modal fusion at each level ---
        self.fusions = nn.ModuleList([
            AdaptiveCrossModalFusion(ch[lvl], max_modalities=n_mods,
                                     num_heads=max(ch[lvl] // 32, 2), norm=norm)
            for lvl in range(self.n_levels)
        ])

        # --- Wavelet processors at selected levels ---
        self.wavelet_procs = nn.ModuleDict()
        if use_wavelet:
            for lvl in wavelet_levels:
                if lvl < self.n_levels:
                    self.wavelet_procs[str(lvl)] = WaveletFeatureProcessor(
                        ch[lvl], norm=norm)

        # --- Hybrid bottleneck (Mamba + Transformer) ---
        bottleneck_layers: list[nn.Module] = [ResBlock(ch[-1], norm=norm)]
        if use_mamba:
            bottleneck_layers.append(SelectiveSSMBlock(ch[-1], d_state=16, expand=2))
        if use_transformer:
            bottleneck_layers.append(TransformerBlock(ch[-1],
                                                      num_heads=transformer_heads))
        bottleneck_layers.append(ResBlock(ch[-1], norm=norm))
        self.bottleneck = nn.Sequential(*bottleneck_layers)

        # --- Decoder with optional window attention ---
        self.decoders = nn.ModuleList()
        for i in range(self.n_levels - 1):
            dec_idx = self.n_levels - 2 - i
            decoder_level_from_finest = self.n_levels - 2 - dec_idx
            use_wa = decoder_level_from_finest in window_attn_levels
            self.decoders.append(
                DecoderStage(ch[dec_idx + 1], ch[dec_idx], ch[dec_idx],
                             upsample_kernel_size[dec_idx], norm=norm,
                             use_window_attn=use_wa,
                             window_size=(4, 4, 4))
            )

        # --- Output head ---
        self.head = nn.Sequential(
            ConvBN(ch[0], ch[0], 3, norm=norm),
            nn.Conv3d(ch[0], out_channels, 1),
        )

        # --- Deep supervision heads ---
        if deep_supervision:
            self.ds_heads = nn.ModuleList([
                nn.Conv3d(ch[1], out_channels, 1),
                nn.Conv3d(ch[2], out_channels, 1),
            ])

        # --- Edge detector ---
        self.sobel = SobelEdge3DFull()

        self._log_params()

    def _log_params(self) -> None:
        n = sum(p.numel() for p in self.parameters()) / 1e6
        logger.info("Built MSCNetV3: %.2f M params, %d levels, "
                     "wavelet=%s, mamba+attn bottleneck",
                     n, self.n_levels, self.use_wavelet)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        B = x.shape[0]
        n_mods = min(x.shape[1], len(self.mod_encoders))

        modalities = []
        for i in range(n_mods):
            vol = x[:, i:i+1] + self.mod_embeddings[i]
            modalities.append(vol)

        all_feats: list[list[torch.Tensor]] = [[] for _ in range(self.n_levels)]
        for m_idx, mod_vol in enumerate(modalities):
            feat = mod_vol
            for lvl in range(self.n_levels):
                feat = self.mod_encoders[m_idx][lvl](feat)
                all_feats[lvl].append(feat)

        fused_skips: list[torch.Tensor] = []
        hf_maps: list[torch.Tensor] = []
        for lvl in range(self.n_levels):
            fused = self.fusions[lvl](all_feats[lvl])

            if self.use_wavelet and str(lvl) in self.wavelet_procs:
                fused, hf = self.wavelet_procs[str(lvl)](fused)
                hf_maps.append(hf)

            fused_skips.append(fused)

        bn = self.bottleneck(fused_skips[-1])

        dec = bn
        dec_outputs: list[torch.Tensor] = []
        for i, dec_stage in enumerate(self.decoders):
            skip_idx = self.n_levels - 2 - i
            dec = dec_stage(dec, fused_skips[skip_idx])
            dec_outputs.append(dec)

        out: dict[str, torch.Tensor] = {"pred": self.head(dec)}

        if self.training:
            if self.deep_supervision and hasattr(self, "ds_heads"):
                target_size = x.shape[2:]
                n_dec = len(dec_outputs)
                ds_indices = [n_dec - 2, n_dec - 3]
                for k, (idx, ds_head) in enumerate(zip(ds_indices, self.ds_heads)):
                    if 0 <= idx < n_dec:
                        ds_pred = ds_head(dec_outputs[idx])
                        ds_pred = F.interpolate(ds_pred, size=target_size,
                                                mode="trilinear",
                                                align_corners=False)
                        out[f"ds{k + 1}"] = ds_pred

            if hf_maps:
                out["hf_pred"] = hf_maps

            out["edge_pred"] = self.sobel(out["pred"])

        return out

    def forward_multitask(
        self,
        modality_volumes: dict[str, torch.Tensor],
        task_name: str,
        input_modalities: list[str] | None = None,
    ) -> dict[str, torch.Tensor]:
        if input_modalities:
            vols = [modality_volumes[m] for m in input_modalities
                    if m in modality_volumes]
        else:
            vols = list(modality_volumes.values())
        x = torch.cat(vols, dim=1)
        return self.forward(x)

    @classmethod
    def from_config(cls, model_cfg: dict[str, Any]) -> "MSCNetV3":
        return cls(
            in_channels=model_cfg.get("in_channels", 2),
            out_channels=model_cfg.get("out_channels", 1),
            channels=model_cfg.get("channels", [32, 64, 128, 256, 512]),
            strides=model_cfg.get("strides"),
            upsample_kernel_size=model_cfg.get("upsample_kernel_size"),
            n_res_per_level=model_cfg.get("n_res_per_level", 2),
            use_mamba=model_cfg.get("use_mamba", True),
            use_transformer=model_cfg.get("use_transformer", True),
            transformer_heads=model_cfg.get("transformer_heads", 8),
            use_wavelet=model_cfg.get("use_wavelet", True),
            wavelet_levels=model_cfg.get("wavelet_levels", [0, 1]),
            window_attn_levels=model_cfg.get("window_attn_levels", [0, 1]),
            deep_supervision=model_cfg.get("deep_supervision", True),
            norm=model_cfg.get("norm_name", "instance"),
        )
