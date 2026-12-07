"""Input validation and NumPy conversion helpers."""

from __future__ import annotations

from typing import Tuple

import numpy as np
import torch


def normalized_array(array: np.ndarray, name: str) -> np.ndarray:
    array = np.asarray(array)
    if array.dtype.kind not in "fui" or array.size == 0:
        raise ValueError(f"{name} must be a nonempty real numeric array")
    if not np.isfinite(array).all() or array.min() < 0 or array.max() > 1:
        raise ValueError(f"{name} must contain finite values in [0, 1]")
    return array.astype(np.float32, copy=False)


def ensure_bchw(
    pan: np.ndarray,
    lms: np.ndarray,
    frozen: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    pan = normalized_array(pan, "pan")
    lms = normalized_array(lms, "lms")
    frozen = normalized_array(frozen, "frozen")

    if pan.ndim == 3:
        pan = pan[None]
    if lms.ndim == 3:
        lms = lms[None]
    if frozen.ndim == 3:
        frozen = frozen[None]

    if pan.ndim != 4 or lms.ndim != 4 or frozen.ndim != 4:
        raise ValueError("Inputs must be CHW or BCHW")
    if pan.shape[1] != 1:
        raise ValueError(f"PAN must have one channel, got {pan.shape}")
    if lms.shape[1] not in {4, 8}:
        raise ValueError(f"LMS must have 4 or 8 channels, got {lms.shape}")
    if frozen.shape != lms.shape:
        raise ValueError(
            f"frozen output and LMS shapes differ: {frozen.shape} vs {lms.shape}"
        )
    if pan.shape[0] != lms.shape[0] or pan.shape[-2:] != lms.shape[-2:]:
        raise ValueError("PAN and LMS batch/spatial dimensions must match")
    return pan, lms, frozen


def to_tensor(array: np.ndarray, device: torch.device | str) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(array)).to(device)
