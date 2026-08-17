"""Comprehensive loss functions for prostate MRI sequence completion.

Components
----------

==========================  ====================================================
``L1``                      Standard pixel-wise mean absolute error.
``CharbonnierLoss``         Smooth L1: ``√((p−t)² + ε²)``.
``SSIMLoss``                MONAI structural-similarity loss (3-D).
``MultiScaleSSIMLoss``      Multi-scale SSIM (MS-SSIM) for 3-D volumes.
``LesionAwareLoss``         Up-weights reconstruction error inside lesion mask.
``UncertaintyLoss``         Kendall & Gal (2018) heteroscedastic uncertainty.
``AdversarialLoss``         Wrapper for GAN-based adversarial objectives.
``CrossSequenceConsistency``Enforces consistency when multiple tasks predict
                            related modalities (e.g. ADC ↔ DWI).
``PerceptualLoss3D``        VGG-style perceptual loss adapted to 3-D slices.
``CombinedLoss``            Composes all of the above.
==========================  ====================================================

Factory: :func:`build_loss_function` constructs a :class:`CombinedLoss`.

Forward contract::

    loss_dict = loss_fn(pred, target, lesion_mask=..., log_var=...)
    total     = loss_dict["total"]
"""

from __future__ import annotations

import logging
from typing import Any, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)

_MONAI_SSIM = False
try:
    from monai.losses import SSIMLoss as _MonaiSSIM
    _MONAI_SSIM = True
except ImportError:
    _MonaiSSIM = None  # type: ignore[misc,assignment]


# =========================================================================
#  Primary pixel-wise losses
# =========================================================================


class CharbonnierLoss(nn.Module):
    """Charbonnier loss: ``mean(√((pred − target)² + ε²))``."""

    def __init__(self, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return torch.mean(torch.sqrt((pred - target) ** 2 + self.eps ** 2))


class _PerVoxelL1(nn.Module):
    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return torch.abs(pred - target)


class _PerVoxelCharbonnier(nn.Module):
    def __init__(self, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return torch.sqrt((pred - target) ** 2 + self.eps ** 2)


class _PerVoxelMSE(nn.Module):
    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return (pred - target) ** 2


# =========================================================================
#  Multi-scale SSIM (MS-SSIM) for 3-D volumes
# =========================================================================


def _gaussian_kernel_1d(size: int, sigma: float) -> torch.Tensor:
    coords = torch.arange(size, dtype=torch.float32) - size // 2
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    return g / g.sum()


def _ssim_components(
    x: torch.Tensor, y: torch.Tensor,
    win_size: int = 7, data_range: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return per-pixel (luminance*contrast, structure) for SSIM / MS-SSIM."""
    C1 = (0.01 * data_range) ** 2
    C2 = (0.03 * data_range) ** 2

    k = _gaussian_kernel_1d(win_size, 1.5).to(x.device)
    k3d = (k.view(1, 1, -1, 1, 1) * k.view(1, 1, 1, -1, 1) * k.view(1, 1, 1, 1, -1))
    k3d = k3d.expand(x.shape[1], -1, -1, -1, -1)
    pad = win_size // 2

    mu_x = F.conv3d(x, k3d, padding=pad, groups=x.shape[1])
    mu_y = F.conv3d(y, k3d, padding=pad, groups=x.shape[1])
    mu_x2 = mu_x ** 2
    mu_y2 = mu_y ** 2
    mu_xy = mu_x * mu_y

    sigma_x2 = F.conv3d(x * x, k3d, padding=pad, groups=x.shape[1]) - mu_x2
    sigma_y2 = F.conv3d(y * y, k3d, padding=pad, groups=x.shape[1]) - mu_y2
    sigma_xy = F.conv3d(x * y, k3d, padding=pad, groups=x.shape[1]) - mu_xy

    cs = (2 * sigma_xy + C2) / (sigma_x2 + sigma_y2 + C2)
    l_ = (2 * mu_xy + C1) / (mu_x2 + mu_y2 + C1)
    return l_, cs


class MultiScaleSSIMLoss(nn.Module):
    """Multi-scale structural similarity loss for 3-D volumes.

    MS-SSIM computes SSIM at multiple scales, combining the contrast-
    structure (CS) maps from coarser levels with the full SSIM at the
    finest level.  This captures both fine-detail and large-structure
    quality.

    Parameters
    ----------
    weights : list[float] | None
        Per-scale weights (finest → coarsest).
    data_range : float
        Expected dynamic range of the input.
    """

    def __init__(
        self,
        weights: list[float] | None = None,
        data_range: float = 1.0,
        win_size: int = 7,
    ) -> None:
        super().__init__()
        self.weights = weights or [0.0448, 0.2856, 0.3001, 0.2363, 0.1333]
        self.data_range = data_range
        self.win_size = win_size

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        levels = len(self.weights)
        cs_list: list[torch.Tensor] = []
        x, y = pred, target

        for i in range(levels):
            l_map, cs_map = _ssim_components(x, y, self.win_size, self.data_range)
            cs_list.append(cs_map.mean())
            if i < levels - 1:
                x = F.avg_pool3d(x, kernel_size=2, stride=2)
                y = F.avg_pool3d(y, kernel_size=2, stride=2)

        ms_ssim = l_map.mean()
        for i, w in enumerate(self.weights):
            ms_ssim = ms_ssim * cs_list[i].clamp(min=1e-8) ** w

        return 1.0 - ms_ssim


# =========================================================================
#  Lesion-aware weighting
# =========================================================================


class LesionAwareLoss(nn.Module):
    """Spatially-weighted reconstruction loss — up-weights lesion regions.

    Weight map::

        w = 1 + (lesion_weight − 1) × lesion_mask
    """

    def __init__(self, base_loss: nn.Module, lesion_weight: float = 5.0) -> None:
        super().__init__()
        self.base_loss = base_loss
        self.lesion_weight = lesion_weight

    def forward(
        self, pred: torch.Tensor, target: torch.Tensor,
        lesion_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        per_voxel = self.base_loss(pred, target)

        if lesion_mask is None or self.lesion_weight <= 1.0:
            return per_voxel.mean()

        if lesion_mask.shape[2:] != per_voxel.shape[2:]:
            lesion_mask = F.interpolate(
                lesion_mask.float(), size=per_voxel.shape[2:], mode="nearest",
            )

        w = 1.0 + (self.lesion_weight - 1.0) * lesion_mask.float()
        return (per_voxel * w).sum() / w.sum().clamp(min=1.0)


# =========================================================================
#  Uncertainty-aware loss
# =========================================================================


class UncertaintyLoss(nn.Module):
    """Heteroscedastic uncertainty (Kendall & Gal, CVPR 2018).

    ``L = mean(exp(−log_var) × base_loss + β × log_var)``
    """

    def __init__(self, beta: float = 0.5) -> None:
        super().__init__()
        self.beta = beta

    def forward(self, per_voxel_loss: torch.Tensor, log_var: torch.Tensor) -> torch.Tensor:
        precision = torch.exp(-log_var)
        return torch.mean(precision * per_voxel_loss + self.beta * log_var)


# =========================================================================
#  Cross-sequence consistency loss
# =========================================================================


class CrossSequenceConsistencyLoss(nn.Module):
    """Enforce physical consistency between predicted related modalities.

    If the model predicts both ADC and DWI for the same anatomy, the
    predicted ADC should be derivable from the predicted DWI (mono-
    exponential decay model):

        ADC_approx = −ln(S_highb / S_lowb) / (b_high − b_low)

    This loss penalises deviations from that physical relationship.
    When exact b-values are unavailable, a simpler L1 consistency
    between normalised signals is used.

    Parameters
    ----------
    mode : str
        ``"l1"`` — simple L1 between cross-predicted pairs.
        ``"physical"`` — ADC-DWI mono-exponential consistency.
    """

    def __init__(self, mode: str = "l1") -> None:
        super().__init__()
        self.mode = mode

    def forward(
        self,
        pred_a: torch.Tensor,
        pred_b: torch.Tensor,
        b_high: float = 1500.0,
        b_low: float = 50.0,
    ) -> torch.Tensor:
        if self.mode == "physical":
            eps = 1e-6
            ratio = (pred_b.clamp(min=eps)) / (pred_a.clamp(min=eps))
            adc_approx = -torch.log(ratio) / (b_high - b_low)
            return F.l1_loss(adc_approx, pred_a)
        return F.l1_loss(pred_a, pred_b)


# =========================================================================
#  Perceptual loss (slice-wise, uses a frozen feature extractor)
# =========================================================================


# =========================================================================
#  Wavelet-domain L1 loss (HF subband emphasis)
# =========================================================================


class WaveletLoss(nn.Module):
    """L1 loss in Haar wavelet domain with higher weight on HF subbands.

    Decomposes pred and target via 3-D Haar DWT, computes L1 on the
    low-frequency (LLL) and high-frequency (7 subbands) separately,
    then combines with ``hf_weight`` on the HF components.
    """

    def __init__(self, hf_weight: float = 3.0) -> None:
        super().__init__()
        self.hf_weight = hf_weight

    @staticmethod
    def _haar_dwt3d(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = x.shape[2] - x.shape[2] % 2
        w = x.shape[3] - x.shape[3] % 2
        d = x.shape[4] - x.shape[4] % 2
        x = x[:, :, :h, :w, :d]

        x_ll = (x[:, :, 0::2] + x[:, :, 1::2]) * 0.5
        x_lh = (x[:, :, 0::2] - x[:, :, 1::2]) * 0.5
        ll_l = (x_ll[:, :, :, 0::2] + x_ll[:, :, :, 1::2]) * 0.5
        ll_h = (x_ll[:, :, :, 0::2] - x_ll[:, :, :, 1::2]) * 0.5
        lh_l = (x_lh[:, :, :, 0::2] + x_lh[:, :, :, 1::2]) * 0.5
        lh_h = (x_lh[:, :, :, 0::2] - x_lh[:, :, :, 1::2]) * 0.5

        lll = (ll_l[:, :, :, :, 0::2] + ll_l[:, :, :, :, 1::2]) * 0.5
        llh = (ll_l[:, :, :, :, 0::2] - ll_l[:, :, :, :, 1::2]) * 0.5
        lhl = (ll_h[:, :, :, :, 0::2] + ll_h[:, :, :, :, 1::2]) * 0.5
        lhh = (ll_h[:, :, :, :, 0::2] - ll_h[:, :, :, :, 1::2]) * 0.5
        hll = (lh_l[:, :, :, :, 0::2] + lh_l[:, :, :, :, 1::2]) * 0.5
        hlh = (lh_l[:, :, :, :, 0::2] - lh_l[:, :, :, :, 1::2]) * 0.5
        hhl = (lh_h[:, :, :, :, 0::2] + lh_h[:, :, :, :, 1::2]) * 0.5
        hhh = (lh_h[:, :, :, :, 0::2] - lh_h[:, :, :, :, 1::2]) * 0.5

        return lll, torch.cat([llh, lhl, lhh, hll, hlh, hhl, hhh], dim=1)

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast("cuda", enabled=False):
            pred, target = pred.float(), target.float()
            lf_p, hf_p = self._haar_dwt3d(pred)
            lf_t, hf_t = self._haar_dwt3d(target)
            lf_loss = F.l1_loss(lf_p, lf_t)
            hf_loss = F.l1_loss(hf_p, hf_t)
            return lf_loss + self.hf_weight * hf_loss


# =========================================================================
#  3-D Sobel edge loss (all three axes)
# =========================================================================


class SobelEdgeLoss3D(nn.Module):
    """Edge-preserving loss using 3-D Sobel gradients along x, y, and z."""

    def __init__(self) -> None:
        super().__init__()
        k = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]],
                         dtype=torch.float32)
        self.register_buffer("kx", k.unsqueeze(0).unsqueeze(0).unsqueeze(-1))
        self.register_buffer("ky", k.T.unsqueeze(0).unsqueeze(0).unsqueeze(-1))
        self.register_buffer("kz", k.unsqueeze(0).unsqueeze(0).unsqueeze(2))

    def _edges(self, x: torch.Tensor) -> torch.Tensor:
        p = 1
        xy_pad = F.pad(x, [0, 0, p, p, p, p], mode="replicate")
        ex = F.conv3d(xy_pad, self.kx)
        ey = F.conv3d(xy_pad, self.ky)
        z_pad = F.pad(x, [p, p, 0, 0, 0, 0], mode="replicate")
        ez = F.conv3d(z_pad, self.kz)
        if ez.shape != ex.shape:
            ez = F.interpolate(ez, size=ex.shape[2:], mode="trilinear",
                               align_corners=False)
        return torch.sqrt(ex**2 + ey**2 + ez**2 + 1e-6)

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast("cuda", enabled=False):
            return F.l1_loss(self._edges(pred.float()), self._edges(target.float()))


# =========================================================================
#  Focal Frequency Loss (adaptive frequency-domain emphasis)
# =========================================================================


class FocalFrequencyLoss(nn.Module):
    """Focal frequency loss — adaptively emphasizes hard-to-reconstruct
    frequency components in the FFT domain.

    Reference: Jiang et al., "Focal Frequency Loss for Image Reconstruction
    and Synthesis", ICCV 2021.
    """

    def __init__(self, alpha: float = 1.0) -> None:
        super().__init__()
        self.alpha = alpha

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast("cuda", enabled=False):
            pred, target = pred.float(), target.float()
            f_pred = torch.fft.rfftn(pred, dim=(-3, -2, -1))
            f_target = torch.fft.rfftn(target, dim=(-3, -2, -1))

            diff = torch.abs(f_pred - f_target)
            weight = diff.detach() ** self.alpha
            weight = weight / (weight.mean() + 1e-8)

            return (weight * diff).mean()


class PerceptualLoss3D(nn.Module):
    """Perceptual loss computed slice-by-slice using VGG-16 features.

    Since VGG operates on 2-D RGB images, we extract axial slices,
    replicate them across 3 channels, and compare intermediate features.
    """

    def __init__(self, layers: list[int] | None = None) -> None:
        super().__init__()
        self.layers = layers or [3, 8, 15]

        try:
            from torchvision.models import vgg16, VGG16_Weights
            vgg = vgg16(weights=VGG16_Weights.IMAGENET1K_V1).features
        except ImportError:
            logger.warning("torchvision not available; PerceptualLoss disabled.")
            self._enabled = False
            return

        self._enabled = True
        self.slices = nn.ModuleList()
        prev = 0
        for l in sorted(self.layers):
            self.slices.append(nn.Sequential(*list(vgg.children())[prev:l + 1]))
            prev = l + 1
        for p in self.parameters():
            p.requires_grad = False

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if not self._enabled:
            return torch.tensor(0.0, device=pred.device)

        with torch.amp.autocast("cuda", enabled=False):
            pred = pred.float()
            target = target.float()
            loss = torch.tensor(0.0, device=pred.device)
            D = pred.shape[-1]
            n_slices = min(D, 8)
            indices = torch.linspace(0, D - 1, n_slices, device=pred.device).long()

            for z in indices:
                p_slice = pred[..., z].expand(-1, 3, -1, -1)
                t_slice = target[..., z].expand(-1, 3, -1, -1)
                for block in self.slices:
                    p_slice = block(p_slice)
                    t_slice = block(t_slice)
                    loss = loss + F.l1_loss(p_slice, t_slice)

        return loss / n_slices


# =========================================================================
#  Combined loss
# =========================================================================


class CombinedLoss(nn.Module):
    """Composite loss combining all components.

    Constructed via :func:`build_loss_function`.
    """

    def __init__(
        self,
        primary: nn.Module,
        per_voxel_base: nn.Module,
        ssim_loss: Optional[nn.Module] = None,
        ssim_weight: float = 0.0,
        ms_ssim_loss: Optional[nn.Module] = None,
        ms_ssim_weight: float = 0.0,
        lesion_aware: Optional[LesionAwareLoss] = None,
        uncertainty_loss: Optional[UncertaintyLoss] = None,
        perceptual_loss: Optional[PerceptualLoss3D] = None,
        perceptual_weight: float = 0.0,
        cross_seq_loss: Optional[CrossSequenceConsistencyLoss] = None,
        cross_seq_weight: float = 0.0,
        use_lesion: bool = False,
        use_uncertainty: bool = False,
        primary_weight: float = 1.0,
        wavelet_loss: Optional[WaveletLoss] = None,
        wavelet_weight: float = 0.0,
        edge_loss: Optional[SobelEdgeLoss3D] = None,
        edge_weight: float = 0.0,
        focal_freq_loss: Optional[FocalFrequencyLoss] = None,
        focal_freq_weight: float = 0.0,
    ) -> None:
        super().__init__()
        self.primary = primary
        self.per_voxel_base = per_voxel_base
        self.ssim_loss = ssim_loss
        self.ssim_weight = ssim_weight
        self.ms_ssim_loss = ms_ssim_loss
        self.ms_ssim_weight = ms_ssim_weight
        self.lesion_aware = lesion_aware
        self.uncertainty_loss = uncertainty_loss
        self.perceptual_loss = perceptual_loss
        self.perceptual_weight = perceptual_weight
        self.cross_seq_loss = cross_seq_loss
        self.cross_seq_weight = cross_seq_weight
        self.use_lesion = use_lesion
        self.use_uncertainty = use_uncertainty
        self.primary_weight = primary_weight
        self.wavelet_loss = wavelet_loss
        self.wavelet_weight = wavelet_weight
        self.edge_loss = edge_loss
        self.edge_weight = edge_weight
        self.focal_freq_loss = focal_freq_loss
        self.focal_freq_weight = focal_freq_weight

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        lesion_mask: Optional[torch.Tensor] = None,
        log_var: Optional[torch.Tensor] = None,
        cross_pred: Optional[torch.Tensor] = None,
    ) -> dict[str, torch.Tensor]:
        """Compute all loss components.

        Returns
        -------
        dict[str, Tensor]
            ``"total"`` for backprop plus individual named components.
        """
        losses: dict[str, torch.Tensor] = {}

        if self.use_lesion and self.lesion_aware is not None:
            recon = self.lesion_aware(pred, target, lesion_mask)
        else:
            recon = self.primary(pred, target)
        losses["recon"] = recon
        total = self.primary_weight * recon

        if self.ssim_loss is not None and self.ssim_weight > 0:
            with torch.amp.autocast("cuda", enabled=False):
                ssim_val = self.ssim_loss(pred.float(), target.float())
            losses["ssim"] = ssim_val
            total = total + self.ssim_weight * ssim_val

        if self.ms_ssim_loss is not None and self.ms_ssim_weight > 0:
            with torch.amp.autocast("cuda", enabled=False):
                ms_ssim_val = self.ms_ssim_loss(pred.float(), target.float())
            losses["ms_ssim"] = ms_ssim_val
            total = total + self.ms_ssim_weight * ms_ssim_val

        if self.use_uncertainty and self.uncertainty_loss is not None and log_var is not None:
            per_voxel = self.per_voxel_base(pred, target)
            unc = self.uncertainty_loss(per_voxel, log_var)
            losses["uncertainty"] = unc
            total = total + unc

        if self.perceptual_loss is not None and self.perceptual_weight > 0:
            perc = self.perceptual_loss(pred, target)
            losses["perceptual"] = perc
            total = total + self.perceptual_weight * perc

        if (
            self.cross_seq_loss is not None
            and self.cross_seq_weight > 0
            and cross_pred is not None
        ):
            cs = self.cross_seq_loss(pred, cross_pred)
            losses["cross_seq"] = cs
            total = total + self.cross_seq_weight * cs

        if self.wavelet_loss is not None and self.wavelet_weight > 0:
            wl = self.wavelet_loss(pred, target)
            losses["wavelet"] = wl
            total = total + self.wavelet_weight * wl

        if self.edge_loss is not None and self.edge_weight > 0:
            el = self.edge_loss(pred, target)
            losses["edge"] = el
            total = total + self.edge_weight * el

        if self.focal_freq_loss is not None and self.focal_freq_weight > 0:
            ff = self.focal_freq_loss(pred, target)
            losses["focal_freq"] = ff
            total = total + self.focal_freq_weight * ff

        losses["total"] = total
        return losses


# =========================================================================
#  Factory
# =========================================================================


def build_loss_function(loss_cfg: dict[str, Any]) -> CombinedLoss:
    """Construct a :class:`CombinedLoss` from config."""
    primary_name = loss_cfg.get("primary", "l1")
    if primary_name == "l1":
        primary: nn.Module = nn.L1Loss()
        per_voxel: nn.Module = _PerVoxelL1()
    elif primary_name == "charbonnier":
        primary = CharbonnierLoss()
        per_voxel = _PerVoxelCharbonnier()
    elif primary_name == "mse":
        primary = nn.MSELoss()
        per_voxel = _PerVoxelMSE()
    else:
        raise ValueError(f"Unknown primary loss: '{primary_name}'")

    # SSIM
    ssim_weight = float(loss_cfg.get("ssim_weight", 0.0))
    ssim_loss: nn.Module | None = None
    if ssim_weight > 0:
        if _MONAI_SSIM:
            ssim_loss = _MonaiSSIM(spatial_dims=3)
        else:
            logger.warning("SSIM requested but monai.losses.SSIMLoss unavailable; skipping.")
            ssim_weight = 0.0

    # MS-SSIM
    ms_ssim_weight = float(loss_cfg.get("ms_ssim_weight", 0.0))
    ms_ssim_loss: nn.Module | None = None
    if ms_ssim_weight > 0:
        ms_ssim_loss = MultiScaleSSIMLoss()

    # Lesion-aware
    la_cfg = loss_cfg.get("lesion_aware", {})
    use_lesion = bool(la_cfg.get("enabled", False))
    lesion_aware: LesionAwareLoss | None = None
    if use_lesion:
        lesion_aware = LesionAwareLoss(
            base_loss=per_voxel,
            lesion_weight=float(la_cfg.get("lesion_weight", 5.0)),
        )

    # Uncertainty
    unc_cfg = loss_cfg.get("uncertainty", {})
    use_uncertainty = bool(unc_cfg.get("enabled", False))
    uncertainty_loss: UncertaintyLoss | None = None
    if use_uncertainty:
        uncertainty_loss = UncertaintyLoss(beta=float(unc_cfg.get("beta", 0.5)))

    # Perceptual
    perc_cfg = loss_cfg.get("perceptual", {})
    perc_weight = float(perc_cfg.get("weight", 0.0))
    perc_loss: PerceptualLoss3D | None = None
    if perc_weight > 0 and perc_cfg.get("enabled", False):
        perc_loss = PerceptualLoss3D()

    # Cross-sequence consistency
    cs_cfg = loss_cfg.get("cross_sequence_consistency", {})
    cs_weight = float(cs_cfg.get("weight", 0.0))
    cs_loss: CrossSequenceConsistencyLoss | None = None
    if cs_weight > 0 and cs_cfg.get("enabled", False):
        cs_loss = CrossSequenceConsistencyLoss(mode=cs_cfg.get("mode", "l1"))

    primary_weight = float(loss_cfg.get("primary_weight", 1.0))

    # Wavelet loss
    wav_cfg = loss_cfg.get("wavelet", {})
    wav_weight = float(wav_cfg.get("weight", 0.0))
    wav_loss: WaveletLoss | None = None
    if wav_weight > 0 and wav_cfg.get("enabled", False):
        wav_loss = WaveletLoss(hf_weight=float(wav_cfg.get("hf_weight", 3.0)))

    # 3D Sobel edge loss
    edge_cfg = loss_cfg.get("edge", {})
    edge_weight = float(edge_cfg.get("weight", 0.0))
    edge_loss: SobelEdgeLoss3D | None = None
    if edge_weight > 0 and edge_cfg.get("enabled", False):
        edge_loss = SobelEdgeLoss3D()

    # Focal frequency loss
    ff_cfg = loss_cfg.get("focal_frequency", {})
    ff_weight = float(ff_cfg.get("weight", 0.0))
    ff_loss: FocalFrequencyLoss | None = None
    if ff_weight > 0 and ff_cfg.get("enabled", False):
        ff_loss = FocalFrequencyLoss(alpha=float(ff_cfg.get("alpha", 1.0)))

    logger.info(
        "Loss: primary=%s(w=%.2f)  ssim_w=%.2f  ms_ssim_w=%.2f  lesion=%s  "
        "uncertainty=%s  perceptual_w=%.3f  cross_seq_w=%.3f  "
        "wavelet_w=%.3f  edge_w=%.3f  focal_freq_w=%.3f",
        primary_name, primary_weight, ssim_weight, ms_ssim_weight, use_lesion,
        use_uncertainty, perc_weight, cs_weight, wav_weight, edge_weight, ff_weight,
    )

    return CombinedLoss(
        primary=primary,
        per_voxel_base=per_voxel,
        ssim_loss=ssim_loss,
        ssim_weight=ssim_weight,
        ms_ssim_loss=ms_ssim_loss,
        ms_ssim_weight=ms_ssim_weight,
        lesion_aware=lesion_aware,
        uncertainty_loss=uncertainty_loss,
        perceptual_loss=perc_loss,
        perceptual_weight=perc_weight,
        cross_seq_loss=cs_loss,
        cross_seq_weight=cs_weight,
        use_lesion=use_lesion,
        use_uncertainty=use_uncertainty,
        primary_weight=primary_weight,
        wavelet_loss=wav_loss,
        wavelet_weight=wav_weight,
        edge_loss=edge_loss,
        edge_weight=edge_weight,
        focal_freq_loss=ff_loss,
        focal_freq_weight=ff_weight,
    )
