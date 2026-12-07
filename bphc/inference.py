"""Deployment forward for a four-band image or two ordered WV3 band groups."""
from __future__ import annotations

import torch


@torch.no_grad()
def predict(model, pan, lms, frozen, source_id=-1, source_id_back=-1,
            gamma_override=None, allow_unbounded_override=False):
    if lms.ndim != 4 or lms.shape[1] not in (4, 8) or frozen.shape != lms.shape:
        raise ValueError("LMS and frozen must have identical four- or eight-band BCHW shapes")
    if pan.shape != (lms.shape[0], 1, *lms.shape[2:]):
        raise ValueError("Expected PAN with shape (batch, 1, height, width)")
    predictions, residuals, gains = [], [], []
    for group, start in enumerate(range(0, lms.shape[1], 4)):
        yb = frozen[:, start:start + 4]
        ids = torch.full((pan.shape[0],), (source_id, source_id_back)[group],
                         dtype=torch.long, device=pan.device)
        pre, residual, gain = model(pan, lms[:, start:start + 4], yb, ids,
                                    gamma_override=gamma_override,
                                    allow_unbounded_override=allow_unbounded_override)
        output = pre.clamp(0, 1)
        if not allow_unbounded_override:
            # Round toward the reference where float32 addition crosses the real-valued cap.
            past_bound = (output.double() - yb.double()).abs() > model.gamma_max
            output = torch.where(past_bound, torch.nextafter(output, yb), output)
        predictions.append(output)
        residuals.append(residual)
        gains.append(gain)
    return torch.cat(predictions, 1), torch.cat(residuals, 1), torch.cat(gains, 1)
