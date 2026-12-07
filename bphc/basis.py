"""Displacement-basis loading and grid-coordinate utilities.

Vectors use the [dx, dy] convention in high-resolution pixel units.  For
``torch.nn.functional.grid_sample``, x is the last grid coordinate and y is
the second-to-last spatial direction.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import numpy as np
import torch


GENERIC_13_DX_DY = np.asarray(
    [
        [0.0, 0.0],
        [1.0, 0.0],
        [-1.0, 0.0],
        [0.0, 1.0],
        [0.0, -1.0],
        [1.0, 1.0],
        [1.0, -1.0],
        [-1.0, 1.0],
        [-1.0, -1.0],
        [0.5, 0.0],
        [-0.5, 0.0],
        [0.0, 0.5],
        [0.0, -0.5],
    ],
    dtype=np.float32,
)


def load_basis_json(path: str | Path) -> np.ndarray:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open("r", encoding="utf-8") as handle:
        obj = json.load(handle)
    if "vectors" not in obj:
        raise ValueError(f"Basis JSON lacks 'vectors': {path}")
    basis = np.asarray(obj["vectors"], dtype=np.float32)
    if basis.ndim != 2 or basis.shape[1] != 2:
        raise ValueError(f"Expected basis shape [K,2], got {basis.shape}")
    if not np.all(np.isfinite(basis)):
        raise ValueError("Basis contains non-finite values.")
    return basis


def get_generic_basis(k: int = 13) -> np.ndarray:
    if k <= 0:
        raise ValueError("k must be positive")
    if k <= 13:
        return GENERIC_13_DX_DY[:k].copy()

    extra = []
    directions = np.asarray(
        [[1, 0], [-1, 0], [0, 1], [0, -1], [1, 1], [1, -1], [-1, 1], [-1, -1]],
        dtype=np.float32,
    )
    for radius in (1.5, 2.0, 2.5, 3.0):
        for direction in directions:
            unit = direction / max(float(np.linalg.norm(direction)), 1e-6)
            extra.append(unit * radius)
            if len(extra) + 13 >= k:
                break
        if len(extra) + 13 >= k:
            break
    return np.concatenate(
        [GENERIC_13_DX_DY, np.asarray(extra, dtype=np.float32)], axis=0
    )[:k]


def build_basis_numpy(
    mode: str = "13",
    basis_scale: float = 1.0,
    basis_json: Optional[str] = None,
) -> np.ndarray:
    raw = str(mode)
    normalized = raw.lower().replace("basis", "")

    if normalized in {
        "sensor_prior",
        "sensor-prior",
        "phys",
        "physbasis",
        "physical",
    }:
        if not basis_json:
            raise ValueError("basis_json is required for sensor_prior mode")
        basis = load_basis_json(basis_json)
    elif normalized in {"9", "base9"}:
        basis = get_generic_basis(9)
    elif normalized in {"13", "subpixel13", "generic", "generic13"}:
        basis = get_generic_basis(13)
    elif normalized in {"17", "subpixel17"}:
        base = [
            (0.0, 0.0),
            (1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0),
            (1.0, 1.0), (-1.0, 1.0), (1.0, -1.0), (-1.0, -1.0),
            (0.5, 0.0), (-0.5, 0.0), (0.0, 0.5), (0.0, -0.5),
            (0.5, 0.5), (-0.5, 0.5), (0.5, -0.5), (-0.5, -0.5),
        ]
        basis = np.asarray(base, dtype=np.float32)
    elif normalized in {"25", "grid25"}:
        values = [-1.0, -0.5, 0.0, 0.5, 1.0]
        base = [(0.0, 0.0)] + [
            (dx, dy)
            for dy in values
            for dx in values
            if not (dx == 0.0 and dy == 0.0)
        ]
        basis = np.asarray(base, dtype=np.float32)
    else:
        raise ValueError(
            f"Unknown basis mode {raw!r}; use 9, 13, 17, 25, or sensor_prior"
        )

    return basis.astype(np.float32, copy=False) * float(basis_scale)


def build_basis_tensor(
    mode: str = "13",
    basis_scale: float = 1.0,
    basis_json: Optional[str] = None,
    *,
    dtype: torch.dtype = torch.float32,
    device: Optional[torch.device | str] = None,
) -> torch.Tensor:
    basis = build_basis_numpy(mode, basis_scale, basis_json)
    return torch.as_tensor(basis, dtype=dtype, device=device)


def pixel_offset_to_grid_offset(
    offset_px: torch.Tensor,
    height: int,
    width: int,
) -> torch.Tensor:
    if offset_px.ndim != 4 or offset_px.shape[1] != 2:
        raise ValueError(
            f"Expected offset_px [B,2,H,W], got {tuple(offset_px.shape)}"
        )
    dx = offset_px[:, 0] * 2.0 / max(width - 1, 1)
    dy = offset_px[:, 1] * 2.0 / max(height - 1, 1)
    return torch.stack([dx, dy], dim=-1)
