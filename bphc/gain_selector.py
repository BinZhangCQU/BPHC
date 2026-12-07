"""Input-conditioned bounded gain selector used by BPHC."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch
from torch import Tensor, nn

from .rank_features import SourceRankEvidence


def _ensure_bchw(x: Tensor) -> Tensor:
    if x.ndim == 3:
        return x.unsqueeze(1)
    if x.ndim != 4:
        raise ValueError(f"Expected [B,C,H,W] or [B,H,W], got {tuple(x.shape)}")
    return x


def _mean_std_abs(x: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
    x = _ensure_bchw(x).float()
    dims = tuple(range(1, x.ndim))
    return (
        x.mean(dim=dims),
        x.std(dim=dims, unbiased=False),
        x.abs().mean(dim=dims),
    )


def alpha_entropy(alpha: Optional[Tensor]) -> Optional[Tensor]:
    if alpha is None:
        return None
    alpha = alpha.float()
    if alpha.ndim != 4:
        raise ValueError(f"alpha must be 4D, got {tuple(alpha.shape)}")
    if alpha.shape[1] <= 128:
        k = alpha.shape[1]
        p = alpha.clamp_min(1e-8)
        denom = torch.log(
            torch.tensor(float(k), device=alpha.device)
        ).clamp_min(1e-6)
        entropy = -(p * p.log()).sum(dim=1) / denom
    else:
        k = alpha.shape[-1]
        p = alpha.clamp_min(1e-8)
        denom = torch.log(
            torch.tensor(float(k), device=alpha.device)
        ).clamp_min(1e-6)
        entropy = -(p * p.log()).sum(dim=-1) / denom
    return entropy.mean(dim=(1, 2)).unsqueeze(1)


def offset_magnitude(offset: Optional[Tensor]) -> Optional[Tensor]:
    if offset is None:
        return None
    offset = offset.float()
    if offset.ndim != 4:
        raise ValueError(f"offset must be 4D, got {tuple(offset.shape)}")
    if offset.shape[1] == 2:
        magnitude = torch.sqrt((offset**2).sum(dim=1) + 1e-12)
    elif offset.shape[-1] == 2:
        magnitude = torch.sqrt((offset**2).sum(dim=-1) + 1e-12)
    else:
        raise ValueError(
            f"Cannot infer offset-vector dimension from {tuple(offset.shape)}"
        )
    return magnitude.mean(dim=(1, 2)).unsqueeze(1)


def _feature_or_zero(
    value: Optional[Tensor],
    batch: int,
    device: torch.device,
    dtype: torch.dtype,
) -> Tensor:
    if value is None:
        return torch.zeros(batch, device=device, dtype=dtype)
    return value.reshape(batch, -1).mean(dim=1).to(device=device, dtype=dtype)


@dataclass
class GainSelectorOutput:
    gamma: Tensor
    gamma_pred: Tensor
    confidence: Optional[Tensor]
    features: Tensor
    diagnostics: Dict[str, Tensor]


class BPHCGainSelector(nn.Module):
    """Predict bounded correction gain from raw and source-referenced evidence.

    The optional interpolation branch is retained for compatibility with archived
    checkpoints.  In the reported final checkpoints its learned coefficient is
    effectively saturated near one; the operational controller is gamma_pred.
    """

    def __init__(
        self,
        feature_dim: int = 18,
        hidden_dim: int = 64,
        gamma_min: float = 0.0,
        gamma_max: float = 0.08,
        gamma_safe: float = 0.03,
        use_fallback: bool = True,
        per_group: bool = False,
        num_groups: int = 2,
        dropout: float = 0.0,
        use_rank_features: bool = False,
        rank_tables: Optional[Dict[str, Tensor]] = None,
        rank_target: str = "uniform",
        lms_channels: int = 4,
        band_start: int = 0,
    ) -> None:
        super().__init__()

        self.use_rank_features = bool(use_rank_features)
        self.rank_evidence: Optional[SourceRankEvidence] = None
        input_dim = int(feature_dim)
        if self.use_rank_features:
            if rank_tables is None:
                raise ValueError("Source quantile tables are required for rank features")
            self.rank_evidence = SourceRankEvidence(
                tables=rank_tables,
                lms_channels=int(lms_channels),
                band_start=int(band_start),
                target=str(rank_target),
            )
            input_dim += 9

        self.feature_dim = input_dim
        self.gamma_min = float(gamma_min)
        self.gamma_max = float(gamma_max)
        self.gamma_safe = float(gamma_safe)
        self.use_fallback = bool(use_fallback)
        self.per_group = bool(per_group)
        self.num_groups = int(num_groups) if self.per_group else 1
        output_dim = self.num_groups

        self.gamma_mlp = nn.Sequential(
            nn.Linear(self.feature_dim, hidden_dim),
            nn.SiLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(inplace=True),
            nn.Linear(hidden_dim, output_dim),
        )
        self.conf_mlp = (
            nn.Sequential(
                nn.Linear(self.feature_dim, hidden_dim),
                nn.SiLU(inplace=True),
                nn.Linear(hidden_dim, output_dim),
            )
            if self.use_fallback
            else None
        )
        self.last_feature_diag: Dict[str, Tensor] = {}

    def make_features(
        self,
        pan: Tensor,
        lms: Tensor,
        frozen: Tensor,
        warped_lms: Optional[Tensor] = None,
        offset: Optional[Tensor] = None,
        alpha: Optional[Tensor] = None,
        residual_raw: Optional[Tensor] = None,
    ) -> Tensor:
        pan, lms, frozen = (
            _ensure_bchw(pan),
            _ensure_bchw(lms),
            _ensure_bchw(frozen),
        )
        batch, device, dtype = pan.shape[0], pan.device, pan.dtype

        p_mean, p_std, p_abs = _mean_std_abs(pan)
        l_mean, l_std, l_abs = _mean_std_abs(lms)
        y_mean, y_std, y_abs = _mean_std_abs(frozen)
        yl_mean, yl_std, yl_abs = _mean_std_abs(frozen - lms)

        if warped_lms is not None:
            warped_lms = _ensure_bchw(warped_lms)
            lw_mean, lw_std, lw_abs = _mean_std_abs(warped_lms - lms)
        else:
            lw_mean = lw_std = lw_abs = torch.zeros(
                batch, device=device, dtype=dtype
            )

        offset_feature = _feature_or_zero(
            offset_magnitude(offset), batch, device, dtype
        )
        entropy_feature = _feature_or_zero(
            alpha_entropy(alpha), batch, device, dtype
        )
        if residual_raw is not None:
            _, _, residual_abs = _mean_std_abs(residual_raw)
        else:
            residual_abs = torch.zeros(batch, device=device, dtype=dtype)

        features = torch.stack(
            [
                p_mean,
                p_std,
                p_abs,
                l_mean,
                l_std,
                l_abs,
                y_mean,
                y_std,
                y_abs,
                yl_mean,
                yl_std,
                yl_abs,
                lw_mean,
                lw_std,
                lw_abs,
                offset_feature,
                entropy_feature,
                residual_abs,
            ],
            dim=1,
        )

        self.last_feature_diag = {}
        if self.use_rank_features and self.rank_evidence is not None:
            rank_features, rank_diag = self.rank_evidence(
                pan, lms, frozen, warped_lms
            )
            features = torch.cat(
                [features, rank_features.to(features)], dim=1
            )
            self.last_feature_diag = {
                key: value.detach() for key, value in rank_diag.items()
            }

        return torch.clamp(
            torch.nan_to_num(
                features, nan=0.0, posinf=1e4, neginf=-1e4
            ),
            -1e4,
            1e4,
        )

    def forward(
        self,
        pan: Optional[Tensor] = None,
        lms: Optional[Tensor] = None,
        frozen: Optional[Tensor] = None,
        warped_lms: Optional[Tensor] = None,
        offset: Optional[Tensor] = None,
        alpha: Optional[Tensor] = None,
        residual_raw: Optional[Tensor] = None,
    ) -> GainSelectorOutput:
        if pan is None or lms is None or frozen is None:
            raise ValueError("pan/lms/frozen inputs are required")

        features = self.make_features(
            pan,
            lms,
            frozen,
            warped_lms,
            offset,
            alpha,
            residual_raw,
        )
        logits = self.gamma_mlp(features)
        gamma_pred = self.gamma_min + (
            self.gamma_max - self.gamma_min
        ) * torch.sigmoid(logits)

        confidence = None
        if self.use_fallback and self.conf_mlp is not None:
            confidence = torch.sigmoid(self.conf_mlp(features))
            gamma = confidence * gamma_pred + (
                1.0 - confidence
            ) * torch.full_like(gamma_pred, self.gamma_safe)
        else:
            gamma = gamma_pred

        diagnostics: Dict[str, Tensor] = {
            "gamma_mean": gamma.mean().detach(),
            "gamma_std": gamma.std(unbiased=False).detach(),
            "gamma_pred_mean": gamma_pred.mean().detach(),
            "gamma_pred_std": gamma_pred.std(unbiased=False).detach(),
            "gamma_feature_dim": torch.tensor(
                float(self.feature_dim), device=gamma.device
            ),
            "gamma_use_rank": torch.tensor(
                float(self.use_rank_features), device=gamma.device
            ),
        }
        for key, value in self.last_feature_diag.items():
            diagnostics[key] = value.float().mean().detach()
        if confidence is not None:
            diagnostics["confidence_mean"] = confidence.mean().detach()
            diagnostics["confidence_std"] = confidence.std(
                unbiased=False
            ).detach()

        return GainSelectorOutput(
            gamma=gamma[:, :, None, None],
            gamma_pred=gamma_pred,
            confidence=confidence,
            features=features,
            diagnostics=diagnostics,
        )


def diagnostics_to_scalars(output: GainSelectorOutput) -> Dict[str, float]:
    result = {
        key: float(value.detach().cpu().item())
        for key, value in output.diagnostics.items()
    }
    gamma = output.gamma.detach().cpu()
    if gamma.ndim >= 2 and gamma.shape[1] >= 2:
        result["gamma_front_mean"] = float(gamma[:, 0].mean())
        result["gamma_back_mean"] = float(gamma[:, 1].mean())
    return result
