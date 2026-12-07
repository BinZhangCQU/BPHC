"""Run all six pretrained CLI cases on CPU with deterministic synthetic inputs."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bphc.checkpoint import load_bphc_checkpoint
from bphc.inference import predict
from bphc.io import ensure_bchw
from scripts.make_example import example_arrays


def run_cli(seed, bands, directory, *extra):
    return subprocess.run(
        [sys.executable, "-B", str(ROOT / "scripts" / "infer_npz.py"), "--checkpoint",
         str(ROOT / "checkpoints" / f"seed{seed}" / "best.pth"), "--input",
         str(directory / f"image{bands}.npz"), "--output", str(directory / "result.npz"),
         "--device", "cpu", *extra],
        cwd=directory, capture_output=True, text=True,
        env={**os.environ, "CUDA_VISIBLE_DEVICES": "-1", "OMP_NUM_THREADS": "1",
             "MKL_NUM_THREADS": "1", "PYTHONDONTWRITEBYTECODE": "1"},
    )


def main():
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        for bands in (4, 8):
            arrays = example_arrays(bands)
            np.savez(directory / f"image{bands}.npz", **arrays)
            for seed in (123, 456, 789):
                result = run_cli(seed, bands, directory)
                if result.returncode:
                    raise RuntimeError(result.stderr)
                with np.load(directory / "result.npz", allow_pickle=False) as data:
                    out, residual, gamma = (data[k] for k in ("prediction", "residual", "gamma"))
                assert out.shape == residual.shape == arrays["frozen"].shape
                assert gamma.shape == (1, bands // 4, 1, 1)
                assert all(np.isfinite(x).all() for x in (out, residual, gamma))
                assert out.min() >= 0 and out.max() <= 1
                assert np.abs(residual).max() <= 1 and gamma.min() >= 0 and gamma.max() <= 0.08
                ref = np.clip(arrays["frozen"] + residual * np.repeat(gamma, 4, axis=1), 0, 1)
                np.testing.assert_allclose(out, ref, rtol=0, atol=np.finfo(np.float32).eps)
                delta = np.max(np.abs(out.astype(np.float64) - arrays["frozen"].astype(np.float64)))
                assert 0 < delta <= 0.08
                info = json.loads((directory / "result.json").read_text(encoding="utf-8"))
                assert info["input"] == f"image{bands}.npz" and info["checkpoint"] == "best.pth"
                print(f"PASS seed={seed} bands={bands} max_abs_change={delta:.12f}")

        for value in ("-0.01", "0.2"):
            failed = run_cli(123, 4, directory, "--gamma-override", value)
            assert failed.returncode and "ValueError: gamma_override" in failed.stderr
        diagnostic = run_cli(123, 4, directory, "--gamma-override", "0.2", "--allow-unbounded-gamma")
        assert diagnostic.returncode == 0, diagnostic.stderr
        with np.load(directory / "result.npz") as data:
            np.testing.assert_allclose(data["gamma"], 0.2)
        model, _ = load_bphc_checkpoint(ROOT / "checkpoints" / "seed123" / "best.pth")
        arrays = example_arrays(4)
        inputs = [torch.from_numpy(arrays[k]) for k in ("pan", "lms", "frozen")]
        for value in (float("nan"), float("inf")):
            try:
                predict(model, *inputs, gamma_override=value, allow_unbounded_override=True)
            except ValueError as error:
                assert "finite" in str(error)
            else:
                raise AssertionError("Nonfinite override was accepted")
        arrays["pan"][0, 0, 0, 0] = np.nan
        try:
            ensure_bchw(arrays["pan"], arrays["lms"], arrays["frozen"])
        except ValueError as error:
            assert "finite" in str(error)
        else:
            raise AssertionError("Nonfinite input was accepted")
    print("6/6 pretrained CLI cases and input/gain checks passed")


if __name__ == "__main__":
    main()
