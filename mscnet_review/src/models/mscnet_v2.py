"""MSC-Net v2 — Multi-Sequence Completion Network (high-performance).

Architecture: Dual-Encoder Cross-Gated Fusion U-Net with Transformer Bottleneck.

Key design features for SSIM ≥ 0.90 (highb/ADC) and ≥ 0.80 (T2):

1. **Modality-specific hierarchical encoders** — separate 5-level encoder per
   input modality, preserving modality-specific tissue contrast information
   across all spatial scales.
2. **Cross-modal gated fusion at every scale** — cross-gating mechanism where
   each modality learns to selectively attend to the other modality's features
   at every encoder level. Combined with channel recalibration (SE).
3. **Transformer bottleneck** — multi-head self-attention at the coarsest scale
   for global spatial context (critical for large-structure consistency in T2).
4. **Dense skip-connected decoder** with attention gating and deep supervision.
5. **Edge-aware output branch** — auxiliary Sobel edge loss for structural
   preservation (especially important for T2 reconstruction).

Single-task interface::

    model = MSCNetV2.from_config(model_cfg)
    out   = model(x)  # x: [B, 2, H, W, D]  →  out["pred"]: [B, 1, H, W, D]

Multi-task interface::

    out = model.forward_multitask(modality_volumes, task_name)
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
#  Building blocks
# ---------------------------------------------------------------------------

class _Norm(nn.Module):
    """Instance or batch norm selector."""

    def __init__(self, ch: int, kind: str = "instance") -> None:
        super().__init__()
        self.norm = (
            nn.InstanceNorm3d(ch, affine=True)
            if kind == "instance"
            else nn.BatchNorm3d(ch)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(x)


class ConvBN(nn.Module):
    """Conv3d → Norm → LeakyReLU."""

    def __init__(self, inc: int, outc: int, k: int = 3, s: int | Sequence[int] = 1,
                 norm: str = "instance") -> None:
        super().__init__()
        pad = k // 2
        self.conv = nn.Conv3d(inc, outc, k, stride=s, padding=pad, bias=False)
        self.bn = _Norm(outc, norm)
        self.act = nn.LeakyReLU(0.2, inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn(self.conv(x)))


class SEBlock(nn.Module):
    """Squeeze-and-Excitation channel recalibration."""

    def __init__(self, ch: int, r: int = 4) -> None:
        super().__init__()
        mid = max(ch // r, 8)
        self.pool = nn.AdaptiveAvgPool3d(1)
        self.fc = nn.Sequential(
            nn.Linear(ch, mid, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(mid, ch, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c = x.shape[:2]
        w = self.fc(self.pool(x).view(b, c)).view(b, c, 1, 1, 1)
        return x * w


class ResBlock(nn.Module):
    """Pre-activation residual block with SE."""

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
#  Cross-Modal Gated Fusion
# ---------------------------------------------------------------------------

class CrossModalGatedFusion(nn.Module):
    """Cross-gating fusion: each modality gates the other, then SE merge.

    Given features f1, f2 from two modalities::

        g1 = σ(W_g1([f1; f2]))   →  f2_gated = f2 * g1
        g2 = σ(W_g2([f1; f2]))   →  f1_gated = f1 * g2
        out = SE(Conv([f1_gated; f2_gated]))

    This cross-gating lets each modality selectively highlight useful
    features from the other modality — crucial when combining functional
    (DWI/ADC) with anatomical (T2) information.
    """

    def __init__(self, ch: int, norm: str = "instance") -> None:
        super().__init__()
        self.gate1 = nn.Sequential(
            nn.Conv3d(ch * 2, ch, 1, bias=False), nn.Sigmoid(),
        )
        self.gate2 = nn.Sequential(
            nn.Conv3d(ch * 2, ch, 1, bias=False), nn.Sigmoid(),
        )
        self.merge = nn.Sequential(
            ConvBN(ch * 2, ch, 3, norm=norm),
            ResBlock(ch, norm=norm),
        )

    def forward(self, f1: torch.Tensor, f2: torch.Tensor) -> torch.Tensor:
        cat = torch.cat([f1, f2], dim=1)
        g1 = self.gate1(cat)
        g2 = self.gate2(cat)
        return self.merge(torch.cat([f1 * g2, f2 * g1], dim=1))


# ---------------------------------------------------------------------------
#  Encoder stage
# ---------------------------------------------------------------------------

class EncoderStage(nn.Module):
    """One level of a modality-specific encoder."""

    def __init__(self, inc: int, outc: int, stride: Sequence[int],
                 n_res: int = 2, norm: str = "instance") -> None:
        super().__init__()
        layers: list[nn.Module] = []
        if any(s > 1 for s in stride):
            layers.append(nn.Conv3d(inc, outc, kernel_size=stride, stride=stride, bias=False))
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
#  Transformer Bottleneck
# ---------------------------------------------------------------------------

class TransformerBottleneck(nn.Module):
    """Multi-head self-attention bottleneck for global context.

    Reshapes the 3D feature map to a sequence of spatial tokens,
    applies transformer encoder layers, and reshapes back.
    At bottleneck resolution (e.g. 12×12×4 = 576 tokens), this is
    computationally efficient.
    """

    def __init__(self, ch: int, num_heads: int = 8, num_layers: int = 2,
                 dropout: float = 0.1) -> None:
        super().__init__()
        self.norm_in = nn.LayerNorm(ch)
        layer = nn.TransformerEncoderLayer(
            d_model=ch, nhead=num_heads,
            dim_feedforward=ch * 4, dropout=dropout,
            activation="gelu", batch_first=True, norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.norm_out = nn.LayerNorm(ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C = x.shape[:2]
        spatial = x.shape[2:]
        tokens = x.reshape(B, C, -1).permute(0, 2, 1)  # [B, N, C]
        tokens = self.norm_in(tokens)
        tokens = self.transformer(tokens)
        tokens = self.norm_out(tokens)
        return tokens.permute(0, 2, 1).reshape(B, C, *spatial)


# ---------------------------------------------------------------------------
#  Decoder stage with attention gating
# ---------------------------------------------------------------------------

class AttentionGate(nn.Module):
    """Additive attention gate for skip connections."""

    def __init__(self, g_ch: int, x_ch: int, inter_ch: int) -> None:
        super().__init__()
        self.wg = nn.Conv3d(g_ch, inter_ch, 1, bias=False)
        self.wx = nn.Conv3d(x_ch, inter_ch, 1, bias=False)
        self.psi = nn.Sequential(
            nn.Conv3d(inter_ch, 1, 1, bias=False),
            nn.Sigmoid(),
        )
        self.act = nn.ReLU(inplace=True)

    def forward(self, g: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        g_up = F.interpolate(self.wg(g), size=x.shape[2:], mode="trilinear",
                             align_corners=False)
        att = self.psi(self.act(g_up + self.wx(x)))
        return x * att


class DecoderStage(nn.Module):
    """Upsample + attention-gated skip concat + ResBlock."""

    def __init__(self, inc: int, skip_ch: int, outc: int,
                 up_kernel: Sequence[int], norm: str = "instance",
                 use_att_gate: bool = True) -> None:
        super().__init__()
        self.up = nn.ConvTranspose3d(inc, inc, kernel_size=up_kernel,
                                     stride=up_kernel, bias=False)
        self.att_gate = (AttentionGate(inc, skip_ch, skip_ch // 2)
                         if use_att_gate else None)
        self.conv = nn.Sequential(
            ConvBN(inc + skip_ch, outc, 3, norm=norm),
            ResBlock(outc, norm=norm),
        )

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.up(x)
        if x.shape[2:] != skip.shape[2:]:
            diff = [s - xd for s, xd in zip(skip.shape[2:], x.shape[2:])]
            pad: list[int] = []
            for d in reversed(diff):
                pad.extend([d // 2, d - d // 2])
            x = F.pad(x, pad)
        if self.att_gate is not None:
            skip = self.att_gate(x, skip)
        return self.conv(torch.cat([x, skip], dim=1))


# ---------------------------------------------------------------------------
#  Edge-aware loss helper
# ---------------------------------------------------------------------------

class SobelEdge3D(nn.Module):
    """Differentiable 3D Sobel edge detector (spatial dims only)."""

    def __init__(self) -> None:
        super().__init__()
        k = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32)
        kx = k.unsqueeze(0).unsqueeze(0).unsqueeze(-1)   # [1,1,3,3,1]
        ky = k.T.unsqueeze(0).unsqueeze(0).unsqueeze(-1)  # [1,1,3,3,1]
        self.register_buffer("kx", kx)
        self.register_buffer("ky", ky)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        px = 1
        ex = F.conv3d(F.pad(x, [0, 0, px, px, px, px], mode="replicate"),
                       self.kx)
        ey = F.conv3d(F.pad(x, [0, 0, px, px, px, px], mode="replicate"),
                       self.ky)
        return torch.sqrt(ex ** 2 + ey ** 2 + 1e-6)


# ---------------------------------------------------------------------------
#  Main model
# ---------------------------------------------------------------------------

class MSCNetV2(nn.Module):
    """Multi-Sequence Completion Network v2 (high-performance).

    Parameters
    ----------
    in_channels : int
        Total input channels (e.g. 2 for two stacked modalities).
    out_channels : int
        Output channels (typically 1).
    channels : list[int]
        Feature channels per encoder level, e.g. [32, 64, 128, 256, 512].
    strides : list[list[int]]
        Downsampling strides per level.
    n_res_per_level : int
        Number of ResBlocks per encoder level.
    transformer_heads : int
        Number of attention heads in the bottleneck.
    transformer_layers : int
        Number of transformer encoder layers at bottleneck.
    deep_supervision : bool
        If True, return auxiliary outputs at intermediate scales.
    norm : str
        Normalization type: "instance" or "batch".
    """

    def __init__(
        self,
        in_channels: int = 2,
        out_channels: int = 1,
        channels: list[int] | None = None,
        strides: list[list[int]] | None = None,
        upsample_kernel_size: list[list[int]] | None = None,
        n_res_per_level: int = 2,
        transformer_heads: int = 8,
        transformer_layers: int = 2,
        deep_supervision: bool = True,
        norm: str = "instance",
        edge_loss_weight: float = 0.0,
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
        self.edge_loss_weight = edge_loss_weight

        n_mods = in_channels  # each input channel = one modality

        # --- Modality-specific encoders (separate params per modality) ---
        self.mod_encoders = nn.ModuleList()
        for _ in range(n_mods):
            enc = nn.ModuleList()
            for lvl in range(self.n_levels):
                inc = 1 if lvl == 0 else ch[lvl - 1]
                enc.append(EncoderStage(inc, ch[lvl], strides[lvl],
                                        n_res=n_res_per_level, norm=norm))
            self.mod_encoders.append(enc)

        # --- Cross-modal fusion at each level ---
        self.fusions = nn.ModuleList([
            CrossModalGatedFusion(ch[lvl], norm=norm) for lvl in range(self.n_levels)
        ])

        # --- Transformer bottleneck ---
        self.bottleneck = nn.Sequential(
            ResBlock(ch[-1], norm=norm),
            TransformerBottleneck(ch[-1], num_heads=transformer_heads,
                                 num_layers=transformer_layers),
            ResBlock(ch[-1], norm=norm),
        )

        # --- Decoder ---
        self.decoders = nn.ModuleList()
        for i in range(self.n_levels - 1):
            dec_idx = self.n_levels - 2 - i
            self.decoders.append(
                DecoderStage(ch[dec_idx + 1], ch[dec_idx], ch[dec_idx],
                             upsample_kernel_size[dec_idx], norm=norm)
            )

        # --- Output head ---
        self.head = nn.Conv3d(ch[0], out_channels, 1)

        # --- Deep supervision heads ---
        if deep_supervision:
            self.ds_heads = nn.ModuleList([
                nn.Conv3d(ch[1], out_channels, 1),
                nn.Conv3d(ch[2], out_channels, 1),
            ])

        # --- Edge detector for edge loss ---
        if edge_loss_weight > 0:
            self.sobel = SobelEdge3D()

        self._log_params()

    def _log_params(self) -> None:
        n = sum(p.numel() for p in self.parameters()) / 1e6
        logger.info("Built MSCNetV2: %.2f M params, %d encoder levels, "
                     "deep_sup=%s", n, self.n_levels, self.deep_supervision)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """Single-task forward.

        Parameters
        ----------
        x : Tensor [B, C_in, H, W, D]
            Stacked input modalities (C_in channels, one per modality).

        Returns
        -------
        dict with "pred" [B, C_out, H, W, D], and optionally "ds1", "ds2"
        for deep supervision, and "edge_pred"/"edge_target" for edge loss.
        """
        B = x.shape[0]
        n_mods = min(x.shape[1], len(self.mod_encoders))

        # Split input into per-modality volumes
        modalities = [x[:, i : i + 1] for i in range(n_mods)]

        # Encode each modality hierarchically
        all_feats: list[list[torch.Tensor]] = [[] for _ in range(self.n_levels)]
        for m_idx, mod_vol in enumerate(modalities):
            feat = mod_vol
            for lvl in range(self.n_levels):
                feat = self.mod_encoders[m_idx][lvl](feat)
                all_feats[lvl].append(feat)

        # Cross-modal fusion at each level
        fused_skips: list[torch.Tensor] = []
        for lvl in range(self.n_levels):
            if n_mods == 2:
                fused = self.fusions[lvl](all_feats[lvl][0], all_feats[lvl][1])
            elif n_mods == 1:
                fused = all_feats[lvl][0]
            else:
                # >2 modalities: pairwise fusion then average
                pair_results = []
                for i in range(n_mods):
                    for j in range(i + 1, n_mods):
                        pair_results.append(
                            self.fusions[lvl](all_feats[lvl][i], all_feats[lvl][j])
                        )
                fused = sum(pair_results) / len(pair_results)
            fused_skips.append(fused)

        # Bottleneck
        bn = self.bottleneck(fused_skips[-1])

        # Decode
        dec = bn
        dec_outputs: list[torch.Tensor] = []
        for i, dec_stage in enumerate(self.decoders):
            skip_idx = self.n_levels - 2 - i
            dec = dec_stage(dec, fused_skips[skip_idx])
            dec_outputs.append(dec)

        out: dict[str, torch.Tensor] = {"pred": self.head(dec)}

        # Deep supervision from intermediate decoder levels
        if self.deep_supervision and self.training and hasattr(self, "ds_heads"):
            target_size = x.shape[2:]
            n_dec = len(dec_outputs)
            ds_indices = [n_dec - 2, n_dec - 3]
            for k, (idx, ds_head) in enumerate(zip(ds_indices, self.ds_heads)):
                if 0 <= idx < n_dec:
                    ds_pred = ds_head(dec_outputs[idx])
                    ds_pred = F.interpolate(ds_pred, size=target_size,
                                            mode="trilinear", align_corners=False)
                    out[f"ds{k + 1}"] = ds_pred

        return out

    # -- Multi-task interface (for train_multitask.py compatibility) ----------

    def forward_multitask(
        self,
        modality_volumes: dict[str, torch.Tensor],
        task_name: str,
        input_modalities: list[str] | None = None,
    ) -> dict[str, torch.Tensor]:
        """Multi-task forward (stacks modalities and delegates to forward)."""
        if input_modalities:
            vols = [modality_volumes[m] for m in input_modalities
                    if m in modality_volumes]
        else:
            vols = list(modality_volumes.values())
        x = torch.cat(vols, dim=1)
        return self.forward(x)

    # -- Factory ---------------------------------------------------------------

    @classmethod
    def from_config(cls, model_cfg: dict[str, Any]) -> "MSCNetV2":
        return cls(
            in_channels=model_cfg.get("in_channels", 2),
            out_channels=model_cfg.get("out_channels", 1),
            channels=model_cfg.get("channels", [32, 64, 128, 256, 512]),
            strides=model_cfg.get("strides"),
            upsample_kernel_size=model_cfg.get("upsample_kernel_size"),
            n_res_per_level=model_cfg.get("n_res_per_level", 2),
            transformer_heads=model_cfg.get("transformer_heads", 8),
            transformer_layers=model_cfg.get("transformer_layers", 2),
            deep_supervision=model_cfg.get("deep_supervision", True),
            norm=model_cfg.get("norm_name", "instance"),
            edge_loss_weight=model_cfg.get("edge_loss_weight", 0.0),
        )
