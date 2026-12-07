"""Create deterministic synthetic inputs to exercise the public interfaces."""
import argparse
from pathlib import Path

import numpy as np


def example_arrays(bands):
    rng = np.random.default_rng(123)
    lms = rng.random((1, bands, 32, 32)).astype(np.float32)
    pan = (0.8 * lms.mean(axis=1, keepdims=True) +
           0.2 * rng.random((1, 1, 32, 32))).astype(np.float32)
    frozen = np.clip(lms + rng.normal(0, 0.20, lms.shape), 0, 1).astype(np.float32)
    return {"pan": pan, "lms": lms, "frozen": frozen}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bands", choices=(4, 8), type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    arrays = example_arrays(args.bands)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.suffix == ".npz":
        np.savez(args.output, **arrays)
    elif args.output.suffix == ".h5":
        import h5py
        with h5py.File(args.output, "w") as cache:
            cache["pan"] = arrays["pan"]
            cache["gt"] = arrays["lms"]
            clean = cache.create_group("clean")
            clean["lms"] = arrays["lms"]
            clean["base_out"] = arrays["frozen"]
    else:
        parser.error("Use an .npz or .h5 output")


if __name__ == "__main__":
    main()
