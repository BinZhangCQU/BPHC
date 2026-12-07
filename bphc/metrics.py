"""Reduced-resolution evaluation metrics used by the release scripts."""

from __future__ import annotations

from typing import Dict

import numpy as np


def _safe(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    return np.clip(
        np.nan_to_num(x, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0
    )


def psnr(pred: np.ndarray, target: np.ndarray) -> float:
    pred, target = _safe(pred), _safe(target)
    mse = float(np.mean((pred - target) ** 2))
    return float(-10.0 * np.log10(max(mse, 1e-12)))


def sam(pred: np.ndarray, target: np.ndarray) -> float:
    pred, target = _safe(pred), _safe(target)
    if pred.ndim != 3:
        raise ValueError("SAM expects [C,H,W]")
    p = np.moveaxis(pred, 0, -1).reshape(-1, pred.shape[0])
    t = np.moveaxis(target, 0, -1).reshape(-1, target.shape[0])
    denom = np.linalg.norm(p, axis=1) * np.linalg.norm(t, axis=1)
    cosine = np.sum(p * t, axis=1) / np.maximum(denom, 1e-12)
    angle = np.arccos(np.clip(cosine, -1.0, 1.0))
    return float(np.degrees(np.mean(angle)))


def ergas(pred: np.ndarray, target: np.ndarray, ratio: float = 4.0) -> float:
    pred, target = _safe(pred), _safe(target)
    rmse = np.sqrt(np.mean((pred - target) ** 2, axis=(1, 2)))
    means = np.mean(target, axis=(1, 2))
    value = 100.0 / float(ratio) * np.sqrt(
        np.mean((rmse / np.maximum(means, 1e-12)) ** 2)
    )
    return float(value)


def ssim(pred: np.ndarray, target: np.ndarray) -> float:
    try:
        from skimage.metrics import structural_similarity
    except ImportError as exc:
        raise ImportError(
            "scikit-image is required for SSIM evaluation"
        ) from exc

    pred, target = _safe(pred), _safe(target)
    values = []
    for channel in range(pred.shape[0]):
        values.append(
            structural_similarity(
                target[channel],
                pred[channel],
                data_range=1.0,
            )
        )
    return float(np.mean(values))


def metric_dict(pred: np.ndarray, target: np.ndarray) -> Dict[str, float]:
    return {
        "PSNR": psnr(pred, target),
        "SAM": sam(pred, target),
        "ERGAS": ergas(pred, target),
        "SSIM": ssim(pred, target),
    }
