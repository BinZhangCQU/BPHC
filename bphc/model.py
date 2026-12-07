"""Core BPHC architecture.

The module consumes only:
    PAN P, upsampled LMS L, and a frozen-backbone output Y_B.

It predicts:
    a convex combination over a fixed displacement basis,
    a single warped-LMS cue L_w,
    a bounded residual proposal A_theta,
    and a bounded input-conditioned gain gamma.

The final pre-clipping output is Y_B + gamma * A_theta.
"""

from __future__ import annotations

import math
from numbers import Real
from typing import Dict, Optional

import torch
from torch import Tensor, nn
import torch.nn.functional as F

from .basis import build_basis_tensor, pixel_offset_to_grid_offset
from .gain_selector import BPHCGainSelector, diagnostics_to_scalars


def validate_gamma_override(value: Optional[float], maximum: float, allow_unbounded: bool = False) -> None:
    if value is None:
        return
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
        raise ValueError("gamma_override must be a finite real number")
    if not allow_unbounded and not 0.0 <= value <= maximum:
        raise ValueError(f"gamma_override must be in [0, {maximum}]")


def _group_count(channels: int, preferred: int = 4) -> int:
    for groups in (preferred, 8, 4, 2, 1):
        if channels % groups == 0:
            return groups
    return 1


def _finite(
    x: Tensor,
    *,
    nan: float = 0.0,
    posinf: float = 1.0,
    neginf: float = 0.0,
) -> Tensor:
    return torch.nan_to_num(x, nan=nan, posinf=posinf, neginf=neginf)


def _base_grid(
    batch: int,
    height: int,
    width: int,
    device: torch.device,
    dtype: torch.dtype,
) -> Tensor:
    ys = torch.linspace(-1.0, 1.0, height, device=device, dtype=dtype)
    xs = torch.linspace(-1.0, 1.0, width, device=device, dtype=dtype)
    try:
        yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    except TypeError:
        yy, xx = torch.meshgrid(ys, xs)
    return torch.stack([xx, yy], dim=-1).unsqueeze(0).repeat(
        batch, 1, 1, 1
    )


def warp_lms(lms: Tensor, offset_px: Tensor) -> Tensor:
    batch, _, height, width = lms.shape
    offset_grid = pixel_offset_to_grid_offset(offset_px, height, width)
    grid = _base_grid(batch, height, width, lms.device, lms.dtype)
    grid = torch.clamp(grid + offset_grid, -1.05, 1.05)
    return F.grid_sample(
        lms,
        grid,
        mode="bilinear",
        padding_mode="border",
        align_corners=True,
    )


class StableConvBlock(nn.Module):
    def __init__(self, channels: int, use_group_norm: bool = True):
        super().__init__()
        norm = (
            nn.GroupNorm(_group_count(channels), channels)
            if use_group_norm
            else nn.Identity()
        )
        self.net = nn.Sequential(
            nn.Conv2d(channels, channels, 3, 1, 1),
            norm,
            nn.SiLU(inplace=True),
            nn.Conv2d(channels, channels, 3, 1, 1),
        )
        self.scale = nn.Parameter(torch.tensor(0.1, dtype=torch.float32))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x: Tensor) -> Tensor:
        return x + torch.clamp(self.scale, 0.0, 1.0) * self.net(x)


class VectorComposedShiftAdapter4(nn.Module):
    """Four-band local correspondence probe and residual proposal network."""

    def __init__(
        self,
        pan_channels: int = 1,
        lms_channels: int = 4,
        hidden_channels: int = 32,
        num_blocks: int = 2,
        max_offset: float = 0.75,
        basis_mode: str = "13",
        basis_scale: float = 1.0,
        basis_json: Optional[str] = None,
        residual_bound: float = 1.0,
        gate_temperature: float = 0.85,
        center_init_bias: float = 2.0,
        use_gn: bool = True,
    ):
        super().__init__()
        if lms_channels != 4:
            raise ValueError(
                f"The shared adapter expects four bands, got {lms_channels}"
            )
        self.max_offset = float(max_offset)
        self.residual_bound = float(residual_bound)
        self.gate_temperature = float(gate_temperature)
        self.basis_mode = str(basis_mode)

        basis = build_basis_tensor(
            mode=basis_mode,
            basis_scale=basis_scale,
            basis_json=basis_json,
        )
        self.register_buffer("basis_px", basis, persistent=False)
        k = int(basis.shape[0])

        encoder_input = pan_channels + 3 * lms_channels
        norm = lambda: (
            nn.GroupNorm(_group_count(hidden_channels), hidden_channels)
            if use_gn
            else nn.Identity()
        )
        self.encoder = nn.Sequential(
            nn.Conv2d(encoder_input, hidden_channels, 3, 1, 1),
            norm(),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden_channels, hidden_channels, 3, 1, 1),
            norm(),
            nn.SiLU(inplace=True),
        )
        self.alpha_head = nn.Sequential(
            nn.Conv2d(hidden_channels, hidden_channels, 3, 1, 1),
            norm(),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden_channels, k, 3, 1, 1),
        )

        residual_input = pan_channels + 5 * lms_channels
        self.res_in = nn.Sequential(
            nn.Conv2d(residual_input, hidden_channels, 3, 1, 1),
            norm(),
            nn.SiLU(inplace=True),
        )
        self.blocks = nn.Sequential(
            *[
                StableConvBlock(hidden_channels, use_gn)
                for _ in range(num_blocks)
            ]
        )
        self.out_proj = nn.Conv2d(hidden_channels, lms_channels, 3, 1, 1)

        self.last_alpha: Optional[Tensor] = None
        self.last_offset_px: Optional[Tensor] = None
        self.last_warped_lms: Optional[Tensor] = None
        self.last_residual_raw: Optional[Tensor] = None
        self.last_residual: Optional[Tensor] = None
        self._initialize_identity(center_init_bias)

    def _initialize_identity(self, center_init_bias: float) -> None:
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)
        final_assignment = self.alpha_head[-1]
        nn.init.zeros_(final_assignment.weight)
        nn.init.zeros_(final_assignment.bias)
        with torch.no_grad():
            final_assignment.bias[0] = float(center_init_bias)

    def _compose_offset(self, alpha: Tensor) -> Tensor:
        basis = self.basis_px.to(device=alpha.device, dtype=alpha.dtype)
        offset = torch.einsum("bkhw,kd->bdhw", alpha, basis)
        return self.max_offset * offset

    def forward(self, pan: Tensor, lms: Tensor, frozen: Tensor) -> Tensor:
        pan, lms, frozen = _finite(pan), _finite(lms), _finite(frozen)
        frozen_minus_lms = frozen - lms

        encoded = self.encoder(
            torch.cat([pan, lms, frozen, frozen_minus_lms], dim=1)
        )
        logits = self.alpha_head(encoded)
        logits = torch.clamp(
            logits / max(self.gate_temperature, 1e-6), -10.0, 10.0
        )
        alpha = torch.softmax(logits, dim=1)
        offset_px = _finite(
            self._compose_offset(alpha),
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )
        warped = _finite(warp_lms(lms, offset_px))

        residual_features = self.res_in(
            torch.cat(
                [
                    pan,
                    lms,
                    warped,
                    frozen,
                    warped - lms,
                    frozen_minus_lms,
                ],
                dim=1,
            )
        )
        residual_features = self.blocks(residual_features)
        residual_raw = self.out_proj(residual_features)
        residual = self.residual_bound * torch.tanh(residual_raw)
        residual = _finite(
            residual, nan=0.0, posinf=0.0, neginf=0.0
        )

        self.last_alpha = alpha
        self.last_offset_px = offset_px
        self.last_warped_lms = warped
        self.last_residual_raw = residual_raw
        self.last_residual = residual
        return residual

    def geometric_regularization(
        self,
        tv_weight: float = 1e-3,
        l1_weight: float = 1e-4,
        l2_weight: float = 0.0,
    ) -> Tensor:
        if self.last_offset_px is None:
            return next(self.parameters()).new_tensor(0.0)
        offset = self.last_offset_px
        l1 = offset.abs().mean()
        l2 = (offset**2).mean()
        tv = (
            (offset[:, :, :, 1:] - offset[:, :, :, :-1]).abs().mean()
            + (offset[:, :, 1:, :] - offset[:, :, :-1, :]).abs().mean()
        )
        return (
            float(tv_weight) * tv
            + float(l1_weight) * l1
            + float(l2_weight) * l2
        )

    def diagnostics(self) -> Dict[str, float]:
        result: Dict[str, float] = {}
        if self.last_alpha is not None:
            alpha = self.last_alpha.detach()
            entropy = (
                -alpha * torch.log(alpha.clamp_min(1e-8))
            ).sum(dim=1)
            result.update(
                {
                    "center_alpha_mean": float(alpha[:, 0].mean().cpu()),
                    "noncenter_alpha_mean": float(
                        (1.0 - alpha[:, 0]).mean().cpu()
                    ),
                    "alpha_entropy_mean": float(entropy.mean().cpu()),
                    "alpha_max_mean": float(
                        alpha.max(dim=1).values.mean().cpu()
                    ),
                }
            )
        if self.last_offset_px is not None:
            magnitude = torch.sqrt(
                torch.sum(self.last_offset_px.detach() ** 2, dim=1) + 1e-12
            )
            result.update(
                {
                    "offset_mag_mean": float(magnitude.mean().cpu()),
                    "offset_mag_p95": float(
                        torch.quantile(magnitude.flatten(), 0.95).cpu()
                    ),
                    "offset_mag_max": float(magnitude.max().cpu()),
                }
            )
        if self.last_residual is not None:
            residual = self.last_residual.detach().abs()
            result.update(
                {
                    "residual_abs_mean": float(residual.mean().cpu()),
                    "residual_abs_p95": float(
                        torch.quantile(residual.flatten(), 0.95).cpu()
                    ),
                }
            )
        return result


class BackboneAdaptiveGamma(nn.Module):
    """Legacy source-indexed gain table retained for checkpoint compatibility."""

    def __init__(
        self,
        num_backbones: int,
        init_gamma: float = 0.05,
        gamma_max: float = 0.10,
        unknown_mode: str = "mean",
    ):
        super().__init__()
        self.num_backbones = int(num_backbones)
        self.gamma_max = float(gamma_max)
        self.init_gamma = float(init_gamma)
        self.unknown_mode = str(unknown_mode)
        ratio = max(
            min(self.init_gamma / max(self.gamma_max, 1e-8), 0.999), 1e-4
        )
        initial_logit = torch.logit(torch.tensor(ratio, dtype=torch.float32))
        self.gamma_logits = nn.Parameter(
            torch.ones(self.num_backbones, dtype=torch.float32)
            * initial_logit
        )

    def all_gammas(self) -> Tensor:
        return self.gamma_max * torch.sigmoid(self.gamma_logits)

    def forward(self, backbone_id: Tensor) -> Tensor:
        if backbone_id.ndim == 0:
            backbone_id = backbone_id.view(1)
        backbone_id = backbone_id.to(
            device=self.gamma_logits.device, dtype=torch.long
        )
        gammas = self.all_gammas()
        fallback = (
            self.gamma_logits.new_tensor(self.init_gamma)
            if self.unknown_mode == "init"
            else gammas.mean()
        )
        output = torch.empty(
            backbone_id.shape[0],
            device=self.gamma_logits.device,
            dtype=gammas.dtype,
        )
        valid = (backbone_id >= 0) & (
            backbone_id < self.num_backbones
        )
        if valid.any():
            output[valid] = gammas[backbone_id[valid]]
        if (~valid).any():
            output[~valid] = fallback
        return output.view(-1, 1, 1, 1)


class BPHCModel(nn.Module):
    """Shared four-band BPHC model with legacy checkpoint-compatible names."""

    def __init__(
        self,
        num_backbones: int,
        pan_channels: int = 1,
        lms_channels: int = 4,
        hidden_channels: int = 32,
        num_blocks: int = 2,
        max_offset: float = 0.75,
        basis_mode: str = "13",
        basis_scale: float = 1.0,
        basis_json: Optional[str] = None,
        residual_bound: float = 1.0,
        gate_temperature: float = 0.85,
        center_init_bias: float = 2.0,
        init_gamma: float = 0.03,
        gamma_max: float = 0.08,
        unknown_gamma_mode: str = "mean",
        gamma_mode: str = "selector",
        gamma_min: float = 0.0,
        gamma_safe: Optional[float] = None,
        gamma_selector_hidden: int = 64,
        gamma_selector_dropout: float = 0.0,
        use_rank_features: bool = True,
        rank_tables: Optional[Dict[str, Tensor]] = None,
        rank_target: str = "uniform",
        rank_band_start: int = 0,
        use_gn: bool = True,
    ):
        super().__init__()
        self.adapter = VectorComposedShiftAdapter4(
            pan_channels=pan_channels,
            lms_channels=lms_channels,
            hidden_channels=hidden_channels,
            num_blocks=num_blocks,
            max_offset=max_offset,
            basis_mode=basis_mode,
            basis_scale=basis_scale,
            basis_json=basis_json,
            residual_bound=residual_bound,
            gate_temperature=gate_temperature,
            center_init_bias=center_init_bias,
            use_gn=use_gn,
        )

        self.gamma_mode = str(gamma_mode).lower().replace("-", "_")
        self.use_rank_features = bool(use_rank_features)
        if self.gamma_mode not in {
            "table",
            "fixed",
            "selector",
            "selector_fallback",
        }:
            raise ValueError(f"Unknown gamma_mode={gamma_mode}")

        self.init_gamma = float(init_gamma)
        self.gamma_max = float(gamma_max)
        self.gamma_min = float(gamma_min)
        self.gamma_safe = float(
            init_gamma if gamma_safe is None else gamma_safe
        )

        self.gamma = BackboneAdaptiveGamma(
            num_backbones,
            init_gamma=init_gamma,
            gamma_max=gamma_max,
            unknown_mode=unknown_gamma_mode,
        )

        self.gamma_selector: Optional[BPHCGainSelector] = None
        if self.gamma_mode in {"selector", "selector_fallback"}:
            self.gamma_selector = BPHCGainSelector(
                feature_dim=18,
                hidden_dim=int(gamma_selector_hidden),
                gamma_min=float(gamma_min),
                gamma_max=float(gamma_max),
                gamma_safe=self.gamma_safe,
                use_fallback=self.gamma_mode == "selector_fallback",
                per_group=False,
                num_groups=1,
                dropout=float(gamma_selector_dropout),
                use_rank_features=self.use_rank_features,
                rank_tables=rank_tables,
                rank_target=str(rank_target),
                lms_channels=int(lms_channels),
                band_start=int(rank_band_start),
            )

        self.last_gamma: Optional[Tensor] = None
        self.last_gamma_diag: Dict[str, float] = {}

    def _select_gamma(
        self,
        pan: Tensor,
        lms: Tensor,
        frozen: Tensor,
        residual: Tensor,
        backbone_id: Tensor,
        gamma_override: Optional[float] = None,
    ) -> Tensor:
        if gamma_override is not None:
            gamma = residual.new_full(
                (residual.shape[0], 1, 1, 1), float(gamma_override)
            )
            self.last_gamma_diag = {
                "gamma_mode_override": 1.0,
                "gamma_mean": float(gamma.mean().detach().cpu()),
            }
            return gamma

        if self.gamma_mode == "table":
            gamma = self.gamma(backbone_id)
            self.last_gamma_diag = {
                "gamma_mode_table": 1.0,
                "gamma_mean": float(gamma.mean().detach().cpu()),
            }
            return gamma

        if self.gamma_mode == "fixed":
            gamma = residual.new_full(
                (residual.shape[0], 1, 1, 1), self.gamma_safe
            )
            self.last_gamma_diag = {
                "gamma_mode_fixed": 1.0,
                "gamma_mean": float(gamma.mean().detach().cpu()),
            }
            return gamma

        if self.gamma_selector is None:
            raise RuntimeError("gamma_selector is unavailable")

        selector_output = self.gamma_selector(
            pan=pan,
            lms=lms,
            frozen=frozen,
            warped_lms=self.adapter.last_warped_lms,
            offset=self.adapter.last_offset_px,
            alpha=self.adapter.last_alpha,
            residual_raw=(
                self.adapter.last_residual_raw
                if self.adapter.last_residual_raw is not None
                else residual
            ),
        )
        gamma = selector_output.gamma[:, 0:1]
        self.last_gamma_diag = diagnostics_to_scalars(selector_output)
        self.last_gamma_diag["gamma_mode_selector"] = float(
            self.gamma_mode == "selector"
        )
        self.last_gamma_diag["gamma_mode_selector_fallback"] = float(
            self.gamma_mode == "selector_fallback"
        )
        return gamma

    def forward(
        self,
        pan: Tensor,
        lms: Tensor,
        frozen_out: Tensor,
        backbone_id: Tensor,
        gamma_override: Optional[float] = None,
        *,
        allow_unbounded_override: bool = False,
    ):
        validate_gamma_override(gamma_override, self.gamma_max, allow_unbounded_override)
        for name, values in (("pan", pan), ("lms", lms), ("frozen", frozen_out)):
            if not ((values >= 0) & (values <= 1)).all():
                raise ValueError(f"{name} must contain finite values in [0, 1]")
        residual = self.adapter(pan, lms, frozen_out)
        gamma = self._select_gamma(
            pan,
            lms,
            frozen_out,
            residual,
            backbone_id,
            gamma_override,
        )
        self.last_gamma = gamma
        prediction = frozen_out + gamma * residual
        return prediction, residual, gamma

    def diagnostics(self) -> Dict[str, float]:
        result = self.adapter.diagnostics()
        result.update(self.last_gamma_diag)
        return result

    def geometric_regularization(self, *args, **kwargs) -> Tensor:
        return self.adapter.geometric_regularization(*args, **kwargs)
