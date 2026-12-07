"""Evaluate BPHC on one frozen-output HDF5 cache.

Expected cache layout:
    pan [N,1,H,W]
    gt [N,C,H,W]
    <severity>/lms [N,C,H,W]
    <severity>/<frozen_key> [N,C,H,W]
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import h5py
import numpy as np
import torch
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bphc.inference import predict
from bphc.model import validate_gamma_override
from bphc.checkpoint import load_bphc_checkpoint
from bphc.io import ensure_bchw, normalized_array
from bphc.metrics import metric_dict


def save_csv(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def first_output(group: h5py.Group, preferred: str) -> str:
    candidates = [
        preferred,
        "base_out",
        "frozen_out",
        "pred",
        "output",
        "out",
    ]
    for key in candidates:
        if key and key in group and isinstance(group[key], h5py.Dataset):
            return key
    for key in group.keys():
        if key.endswith("_out") and isinstance(group[key], h5py.Dataset):
            return key
    raise KeyError(f"No frozen output in {group.name}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--severities", default="clean")
    parser.add_argument("--frozen-key", default="base_out")
    parser.add_argument("--basis-json", default="")
    parser.add_argument("--rank-stats", "--quantile-stats", dest="rank_stats")
    parser.add_argument("--source-id", type=int, default=-1)
    parser.add_argument("--source-id-back", type=int, default=-1)
    parser.add_argument("--gamma-override", type=float, default=None)
    parser.add_argument("--allow-unbounded-gamma", action="store_true", help="Diagnostic only")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--skip-missing", action="store_true")
    args = parser.parse_args()

    device = torch.device(args.device)
    model, _ = load_bphc_checkpoint(
        args.checkpoint,
        device,
        basis_json=args.basis_json or None,
        rank_stats=args.rank_stats,
    )

    validate_gamma_override(args.gamma_override, model.gamma_max, args.allow_unbounded_gamma)
    severities = [x.strip() for x in args.severities.split(",") if x.strip()]
    per_sample = []
    summary = []

    with h5py.File(args.cache, "r") as handle:
        n = int(handle["gt"].shape[0])
        channels = int(handle["gt"].shape[1])
        if channels not in {4, 8}:
            raise ValueError(f"Expected 4 or 8 GT channels, got {channels}")

        for severity in severities:
            if severity not in handle:
                if args.skip_missing:
                    print(f"[SKIP] {severity}")
                    continue
                raise KeyError(severity)
            group = handle[severity]
            frozen_key = first_output(group, args.frozen_key)
            current_rows = []

            for start in tqdm(
                range(0, n, args.batch_size), desc=severity
            ):
                end = min(start + args.batch_size, n)
                pan_np, lms_np, frozen_np = ensure_bchw(
                    handle["pan"][start:end], group["lms"][start:end], group[frozen_key][start:end]
                )
                gt = normalized_array(handle["gt"][start:end], "gt")
                if gt.shape != frozen_np.shape:
                    raise ValueError("GT and frozen predictions must have identical BCHW shapes")
                pan, lms, frozen = (torch.from_numpy(x).to(device) for x in (pan_np, lms_np, frozen_np))
                prediction, _, gamma = predict(model, pan, lms, frozen, args.source_id,
                                               args.source_id_back, args.gamma_override,
                                               args.allow_unbounded_gamma)
                prediction_np = prediction.cpu().numpy()

                for local_index in range(end - start):
                    baseline_metrics = metric_dict(
                        frozen_np[local_index], gt[local_index]
                    )
                    corrected_metrics = metric_dict(
                        prediction_np[local_index], gt[local_index]
                    )
                    row = {
                        "severity": severity,
                        "index": start + local_index,
                        "frozen_key": frozen_key,
                        "gamma_mean": float(
                            gamma[local_index].mean().cpu()
                        ),
                    }
                    for key, value in baseline_metrics.items():
                        row[f"baseline_{key}"] = value
                    for key, value in corrected_metrics.items():
                        row[f"corrected_{key}"] = value
                    row["Delta_PSNR"] = (
                        corrected_metrics["PSNR"]
                        - baseline_metrics["PSNR"]
                    )
                    row["SAM_gain"] = (
                        baseline_metrics["SAM"]
                        - corrected_metrics["SAM"]
                    )
                    current_rows.append(row)
                    per_sample.append(row)

            delta = np.asarray(
                [row["Delta_PSNR"] for row in current_rows],
                dtype=np.float64,
            )
            summary.append(
                {
                    "severity": severity,
                    "N": int(delta.size),
                    "Delta_PSNR_mean": float(np.mean(delta)),
                    "Delta_PSNR_std": float(np.std(delta)),
                    "PSNR_win_rate": float(np.mean(delta > 0.0)),
                    "gamma_mean": float(
                        np.mean([r["gamma_mean"] for r in current_rows])
                    ),
                }
            )

    output = Path(args.output_dir)
    save_csv(output / "per_sample.csv", per_sample)
    save_csv(output / "summary.csv", summary)
    print(f"[SAVED] {output / 'per_sample.csv'}")
    print(f"[SAVED] {output / 'summary.csv'}")


if __name__ == "__main__":
    main()
