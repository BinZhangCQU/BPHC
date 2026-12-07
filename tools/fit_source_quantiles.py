"""Fit generic four-band reference tables from frozen-output HDF5 caches.

This tool reads the first four bands of each supplied cache. It does not
reproduce the official multisensor fit with separate front/back WV3 groups.
For reported inference, use the frozen Q256 tables distributed with BPHC.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import h5py
import numpy as np


def safe01(x):
    return np.clip(
        np.nan_to_num(
            np.asarray(x, dtype=np.float32),
            nan=0.0,
            posinf=1.0,
            neginf=0.0,
        ),
        0.0,
        1.0,
    )


def sample_channels(x, max_pixels, rng):
    x = safe01(x).reshape(x.shape[0], -1)
    count = min(int(max_pixels), x.shape[1])
    indices = (
        rng.choice(x.shape[1], size=count, replace=False)
        if count < x.shape[1]
        else np.arange(x.shape[1])
    )
    return x[:, indices]


def parse_cache_specs(spec):
    result = []
    for item in [x.strip() for x in spec.split(",") if x.strip()]:
        name, path = item.split("=", 1)
        result.append((name, path))
    return result


def first_output(group, preferred):
    for key in [preferred, "base_out", "frozen_out", "pred", "output"]:
        if key and key in group:
            return key
    for key in group.keys():
        if key.endswith("_out"):
            return key
    raise KeyError(group.name)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--caches",
        required=True,
        help="name=cache_a.h5,name2=cache_b.h5",
    )
    parser.add_argument("--severities", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--frozen-key", default="base_out")
    parser.add_argument("--num-quantiles", type=int, default=256)
    parser.add_argument("--images-per-source-severity", type=int, default=256)
    parser.add_argument("--pixels-per-image", type=int, default=1024)
    parser.add_argument("--max-values-per-channel", type=int, default=2000000)
    parser.add_argument("--seed", type=int, default=123)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    severities = [x.strip() for x in args.severities.split(",") if x.strip()]
    pan_values, lms_values, frozen_values = [[]], [[], [], [], []], [[], [], [], []]
    metadata = []

    for name, path in parse_cache_specs(args.caches):
        with h5py.File(path, "r") as handle:
            n = int(handle["gt"].shape[0])
            for severity in severities:
                group = handle[severity]
                frozen_key = first_output(group, args.frozen_key)
                count = min(args.images_per_source_severity, n)
                chosen = rng.choice(n, size=count, replace=False)
                for index in chosen:
                    pan = sample_channels(
                        handle["pan"][index],
                        args.pixels_per_image,
                        rng,
                    )
                    lms = sample_channels(
                        group["lms"][index, :4],
                        args.pixels_per_image,
                        rng,
                    )
                    frozen = sample_channels(
                        group[frozen_key][index, :4],
                        args.pixels_per_image,
                        rng,
                    )
                    pan_values[0].append(pan[0])
                    for channel in range(4):
                        lms_values[channel].append(lms[channel])
                        frozen_values[channel].append(frozen[channel])
                metadata.append(
                    {
                        "source": name,
                        "severity": severity,
                        "sampled_images": int(count),
                        "frozen_key": frozen_key,
                    }
                )

    levels = np.linspace(0.0, 1.0, args.num_quantiles, dtype=np.float32)

    def table(store):
        rows = []
        for chunks in store:
            values = np.concatenate(chunks).astype(np.float32)
            if values.size > args.max_values_per_channel:
                values = values[
                    rng.choice(
                        values.size,
                        args.max_values_per_channel,
                        replace=False,
                    )
                ]
            rows.append(np.quantile(values, levels).astype(np.float32))
        return np.stack(rows)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        output,
        pan_q=table(pan_values),
        lms_q=table(lms_values),
        yb_q=table(frozen_values),
        quantile_levels=levels,
        source_meta_json=np.asarray(json.dumps(metadata)),
    )
    print(f"[SAVED] {output}")


if __name__ == "__main__":
    main()
