"""Apply the released BPHC weights to PAN, LMS and frozen predictions."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bphc.checkpoint import load_bphc_checkpoint
from bphc.inference import predict
from bphc.io import ensure_bchw, to_tensor
from bphc.model import validate_gamma_override


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--basis-json")
    parser.add_argument("--rank-stats", "--quantile-stats", dest="rank_stats")
    parser.add_argument("--source-id", type=int, default=-1)
    parser.add_argument("--source-id-back", type=int, default=-1)
    parser.add_argument("--gamma-override", type=float)
    parser.add_argument("--allow-unbounded-gamma", action="store_true",
                        help="Diagnostic only: allow finite gains outside the reported range")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    model, checkpoint = load_bphc_checkpoint(args.checkpoint, args.device,
                                             basis_json=args.basis_json, rank_stats=args.rank_stats)
    validate_gamma_override(args.gamma_override, model.gamma_max, args.allow_unbounded_gamma)
    with np.load(args.input, allow_pickle=False) as arrays:
        values = ensure_bchw(arrays["pan"], arrays["lms"], arrays["frozen"])
    tensors = [to_tensor(v, args.device) for v in values]
    output, residual, gamma = predict(model, *tensors, args.source_id, args.source_id_back,
                                      args.gamma_override, args.allow_unbounded_gamma)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("wb") as handle:
        np.savez_compressed(handle, prediction=output.cpu().numpy(), residual=residual.cpu().numpy(),
                            gamma=gamma.cpu().numpy())
    info = {"input": args.input.name, "checkpoint": args.checkpoint.name, "seed": checkpoint.get("seed"),
            "device": str(output.device), "input_channels": values[1].shape[1],
            "gamma_override": args.gamma_override, "allow_unbounded_gamma": args.allow_unbounded_gamma}
    args.output.with_suffix(".json").write_text(json.dumps(info, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
