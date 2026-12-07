# BPHC: Bounded Post-Hoc Correction for Frozen Pansharpening Backbones with Locally Misaligned Inputs (AAAI 2027 Main Technical Track)

Haijun Liu, Bin Zhang, Jing Nie, Xichuan Zhou, Lihui Chen<sup>*</sup>

Chongqing University · <sup>*</sup>Corresponding author

Contact: 202412021002@stu.cqu.edu.cn and lihuichen@126.com

BPHC corrects a prediction from a frozen pansharpening backbone using high-resolution PAN, upsampled multispectral data and the backbone prediction. Applying the correction requires neither ground truth nor access to the backbone's internal features.

## Scope

The release includes the correction model, official epoch-120 inference weights for seeds 123, 456 and 789, the full-precision 13-vector displacement basis, and the fixed source-domain Q256 reference. The NPZ interface supports four bands (GF2/QB) and the two four-band groups of eight-band WV3. The HDF5 interface computes reduced-resolution metrics on prepared caches with a reference image.

The full trainer, frozen backbone weights, raw GF2/WV3/QB imagery and the real full-resolution GF2 ECC pipeline are outside this release. Obtain external models and imagery from their respective authors and providers under their own terms. The examples below check the software on synthetic inputs. Reproducing the paper's scores requires the corresponding data, splits, frozen backbone outputs and evaluation protocol.

## Installation

Run the following commands from the repository root in a Python environment. CPU inference is the default. For a specific accelerator, first install the corresponding PyTorch build using the [official PyTorch installer](https://pytorch.org/get-started/locally/).

```sh
python -m pip install -r requirements.txt
python tests/smoke_test.py
```

CPU acceptance on Windows used Python 3.8.20, PyTorch 2.4.1+cpu and NumPy 1.24.4 for the three-seed NPZ tests. The HDF5 example was also exercised on CPU with Python 3.8.19, PyTorch 2.3.1, NumPy 1.24.3, h5py 3.11.0, tqdm 4.65.2 and scikit-image 0.21.0. These are tested combinations. The dependency list allows compatible builds for other platforms.

## Quickstart

Create two synthetic inputs, then apply the same checkpoint to both. Replace the three arrays with normalized observations and the prediction from your own frozen backbone to process a real image.

```sh
python scripts/make_example.py --bands 4 --output outputs/example4.npz
python scripts/infer_npz.py --input outputs/example4.npz --checkpoint checkpoints/seed123/best.pth --output outputs/result4.npz
python scripts/make_example.py --bands 8 --output outputs/example8.npz
python scripts/infer_npz.py --input outputs/example8.npz --checkpoint checkpoints/seed123/best.pth --output outputs/result8.npz
```

For a reduced-resolution evaluation, supply a cache containing root datasets `pan` and `gt`, and a group per severity containing `lms` and the frozen output (default key `base_out`). All arrays use BCHW layout and share the high-resolution grid. This example creates a synthetic reference solely to exercise the evaluator.

```sh
python scripts/make_example.py --bands 8 --output outputs/example.h5
python scripts/evaluate_h5.py --cache outputs/example.h5 --checkpoint checkpoints/seed123/best.pth --severities clean --output-dir outputs/rr
```

The evaluator writes `per_sample.csv` with frozen and corrected PSNR, SAM in degrees, ERGAS (scale ratio 4), and mean bandwise SSIM. `Delta_PSNR` is corrected minus frozen. Positive `SAM_gain` means angular error decreased. `summary.csv` reports the mean and population standard deviation of PSNR changes, PSNR win rate and mean gain per severity. Use matching GT and the intended ROI when preparing your cache.

## Inputs, outputs and bounds

| NPZ key | Shape | Meaning |
|---|---|---|
| `pan` | N×1×H×W | PAN on the fusion grid |
| `lms` | N×C×H×W | Upsampled MS aligned to that grid, C = 4 or 8 |
| `frozen` | Same as `lms` | Frozen backbone prediction in the same spectral order |

A single CHW image is also accepted. Supply finite reflectance/intensity values normalized to [0, 1] using the same preprocessing as the backbone. The CLI rejects invalid inputs; it does not infer radiometric scaling or band order. For WV3, preserve the original eight-band order. The shared adapter processes channels 0–3 and 4–7 separately before concatenation.

The output NPZ contains `prediction` (clipped BCHW image), `residual` (signed, normalized proposal in [−1, 1]) and `gamma` (one scalar per four-band group and image). The JSON sidecar records file basenames, seed, device and run settings. The Python model's `forward()` returns the pre-clipping sum, residual and gain. Deployment projects the sum to [0, 1]; it rounds toward the frozen reference if finite-precision addition crosses the bound. For a normalized frozen prediction the maximum absolute change is at most 0.08.

Both CLIs accept a finite `--gamma-override` in [0, 0.08]. The model accepts the same range. The explicit diagnostic options `--allow-unbounded-gamma` and `allow_unbounded_override=True` permit finite overrides outside this interval and remove the 0.08 guarantee. Output image clipping still applies. Nonfinite overrides are always rejected.

## Model and fixed source assets

The offset predictor uses [P, L, YB, YB−L]. The residual head uses **[P, L, Lw, YB, Lw−L, YB−L]**, the training order in Eq. (5). Read Figure 2 panel 2(c) in this order. In panel 3(b), only the two PAN-to-MS comparisons use channel-averaged MS ranks. Comparisons of the warped or frozen output to MS retain all MS channels, as in Eq. (9). The interpolation in panel 3(c) produces scalar gain γ; the final image is computed in panel 3(d).

The loader reads model settings and the three quantile buffers directly from the checkpoint and resolves the packaged basis relative to the code. The three seeds share the same source reference, including on zero-shot QB. No target-domain fitting is needed. `--rank-stats` can explicitly supply an external Q256 file; `--basis-json` overrides the basis. Changing either asset changes the inference configuration. Use the supplied defaults for reported-model inference. `configs/reported.json` documents the architecture; the loader uses the checkpoint configuration.

`tests/smoke_test.py` exercises all six seed/band combinations through the real CLI and checks invalid gains, signed residual range and the output bound. `FILE_SHA256.json` lists release file hashes. The public technical supplement, when available, will be listed in `docs/`.

## License and assets

The implementation is released under the MIT License in `LICENSE`. The pretrained weights and K13/Q256 source-derived assets are provided for academic research subject to the applicable model and source-data terms. The code license does not grant rights to third-party weights or imagery. For other uses of the released model assets, contact the authors.

## Citation

```bibtex
@inproceedings{liu2027bphc,
  title = {{BPHC}: Bounded Post-Hoc Correction for Frozen Pansharpening Backbones with Locally Misaligned Inputs},
  author = {Liu, Haijun and Zhang, Bin and Nie, Jing and Zhou, Xichuan and Chen, Lihui},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year = {2027}
}
```

## Acknowledgments

This work was supported by the National Natural Science Foundation of China under Grant 62301093.
