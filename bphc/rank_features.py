"""Source-referenced empirical-CDF features used by the BPHC gain predictor."""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
from torch import Tensor, nn


def _ensure_bchw(x: Tensor) -> Tensor:
    if x.ndim == 3:
        return x.unsqueeze(1)
    if x.ndim != 4:
        raise ValueError(f"Expected [B,C,H,W] or [B,H,W], got {tuple(x.shape)}")
    return x


class SourceRankEvidence(nn.Module):
    """Map observable tensors to source-relative ranks and compact discrepancies."""

    def __init__(
        self,
        tables: Dict[str, Tensor],
        lms_channels: int = 4,
        band_start: int = 0,
        target: str = "uniform",
        eps: float = 1e-6,
        max_spatial_samples: int = 512,
    ) -> None:
        super().__init__()
        self.lms_channels = int(lms_channels)
        self.band_start = int(band_start)
        self.target = str(target).lower()
        if self.target in {"u", "rank", "cdf"}:
            self.target = "uniform"
        if self.target in {"n", "gaussian"}:
            self.target = "normal"
        if self.target not in {"uniform", "normal"}:
            raise ValueError("target must be 'uniform' or 'normal'")
        self.eps = float(eps)
        self.max_spatial_samples = int(max_spatial_samples)

        for name, channels in (("pan_q", 1), ("lms_q", lms_channels), ("yb_q", lms_channels)):
            value = tables[name]
            if value.dtype != torch.float32 or tuple(value.shape) != (channels, 256):
                raise ValueError(f"{name} must be a float32 table of shape ({channels}, 256)")
            if not torch.isfinite(value).all() or (value[:, 1:] < value[:, :-1]).any():
                raise ValueError(f"{name} must be finite and nondecreasing")
            self.register_buffer(name, value.detach().clone(), persistent=True)

    @staticmethod
    def _cdf_rank_1d(x: Tensor, q: Tensor) -> Tensor:
        q = q.to(device=x.device, dtype=x.dtype).contiguous()
        count = int(q.numel())
        if count < 2:
            return torch.zeros_like(x)

        flat = x.reshape(-1).contiguous()
        idx = torch.searchsorted(q, flat, right=False)
        idx = torch.clamp(idx, 1, count - 1)
        q0, q1 = q[idx - 1], q[idx]
        denom = torch.clamp(q1 - q0, min=torch.finfo(x.dtype).eps)
        frac = torch.clamp((flat - q0) / denom, 0.0, 1.0)
        rank = (idx.to(dtype=x.dtype) - 1.0 + frac) / float(count - 1)
        rank = torch.where(flat <= q[0], torch.zeros_like(rank), rank)
        rank = torch.where(flat >= q[-1], torch.ones_like(rank), rank)
        return rank.reshape_as(x)

    def _to_target(self, rank: Tensor) -> Tensor:
        rank = torch.clamp(rank, self.eps, 1.0 - self.eps)
        if self.target == "uniform":
            return rank
        return torch.sqrt(
            torch.tensor(2.0, device=rank.device, dtype=rank.dtype)
        ) * torch.erfinv(2.0 * rank - 1.0)

    def transform(self, x: Tensor, q: Tensor) -> Tensor:
        x = _ensure_bchw(x).float()
        if q.shape[0] == 1 and x.shape[1] != 1:
            q_use = q.repeat(x.shape[1], 1)
        elif q.shape[0] == x.shape[1]:
            q_use = q
        else:
            raise ValueError(
                f"Quantile/channel mismatch: x C={x.shape[1]}, q={tuple(q.shape)}"
            )
        output = []
        for channel in range(x.shape[1]):
            rank = self._cdf_rank_1d(x[:, channel], q_use[channel])
            output.append(self._to_target(rank).unsqueeze(1))
        return torch.cat(output, dim=1)

    @staticmethod
    def _mean_std_abs(x: Tensor) -> Tuple[Tensor, Tensor]:
        dims = tuple(range(1, x.ndim))
        abs_x = x.abs()
        return abs_x.mean(dim=dims), abs_x.std(dim=dims, unbiased=False)

    @staticmethod
    def _sorted_l1(a: Tensor, b: Tensor) -> Tensor:
        a = _ensure_bchw(a).float().reshape(a.shape[0], -1)
        b = _ensure_bchw(b).float().reshape(b.shape[0], -1)
        n = min(a.shape[1], b.shape[1])
        if n <= 1:
            return torch.zeros(a.shape[0], device=a.device, dtype=a.dtype)
        a = a[:, :n]
        b = b[:, :n]
        return torch.mean(
            torch.abs(
                torch.sort(a, dim=1).values - torch.sort(b, dim=1).values
            ),
            dim=1,
        )

    def _subsample_spatial(self, x: Tensor) -> Tensor:
        x = _ensure_bchw(x)
        height, width = int(x.shape[-2]), int(x.shape[-1])
        n = height * width
        if self.max_spatial_samples <= 0 or n <= self.max_spatial_samples:
            return x
        import math

        stride = max(
            1,
            int(
                math.ceil(
                    math.sqrt(float(n) / float(self.max_spatial_samples))
                )
            ),
        )
        return x[..., ::stride, ::stride].contiguous()

    def forward(
        self,
        pan: Tensor,
        lms: Tensor,
        frozen: Tensor,
        warped_lms: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Dict[str, Tensor]]:
        pan = self._subsample_spatial(pan)
        lms = self._subsample_spatial(lms)
        frozen = self._subsample_spatial(frozen)
        if warped_lms is not None:
            warped_lms = self._subsample_spatial(warped_lms)

        t_pan = self.transform(pan, self.pan_q)
        t_lms = self.transform(lms, self.lms_q)
        t_frozen = self.transform(frozen, self.yb_q)
        t_warped = (
            self.transform(_ensure_bchw(warped_lms), self.lms_q)
            if warped_lms is not None
            else torch.zeros_like(t_lms)
        )

        lms_intensity = t_lms.mean(dim=1, keepdim=True)
        frozen_minus_lms = t_frozen - t_lms
        warped_minus_lms = t_warped - t_lms
        pan_minus_lms = t_pan - lms_intensity

        y_mean, y_std = self._mean_std_abs(frozen_minus_lms)
        w_mean, w_std = self._mean_std_abs(warped_minus_lms)
        p_mean, p_std = self._mean_std_abs(pan_minus_lms)

        d_pan_lms = self._sorted_l1(t_pan, lms_intensity)
        d_frozen_lms = self._sorted_l1(t_frozen, t_lms)
        d_warped_lms = self._sorted_l1(t_warped, t_lms)

        features = torch.stack(
            [
                y_mean,
                y_std,
                w_mean,
                w_std,
                p_mean,
                p_std,
                d_pan_lms,
                d_frozen_lms,
                d_warped_lms,
            ],
            dim=1,
        )
        features = torch.nan_to_num(
            features, nan=0.0, posinf=1e4, neginf=-1e4
        )
        diagnostics = {
            "rank_yb_l_abs_mean": y_mean.detach(),
            "rank_lw_l_abs_mean": w_mean.detach(),
            "rank_pan_l_abs_mean": p_mean.detach(),
            "rank_sort_pan_l": d_pan_lms.detach(),
            "rank_sort_yb_l": d_frozen_lms.detach(),
            "rank_sort_lw_l": d_warped_lms.detach(),
        }
        return features, diagnostics
