# Release contents

| Location | Contents |
|---|---|
| `bphc/` | Model, fixed basis and rank lookup, gain selector, loader, bounded deployment forward, validation and RR metrics |
| `checkpoints/seed123/`, `checkpoints/seed456/`, `checkpoints/seed789/` | For each seed, epoch-120 inference tensors and a descriptive scientific configuration |
| `configs/reported.json` | Human-readable reference for the architecture embedded in each checkpoint |
| `artifacts/` | Full-precision K13 basis, frozen Q256 tables and numeric identity note |
| `scripts/` | GT-free NPZ inference, cache-based RR evaluation and synthetic example generation |
| `tools/fit_source_quantiles.py` | Generic four-band preparation utility |
| `tests/smoke_test.py` | CPU acceptance test through the public inference CLI |
| `docs/` | Technical supplement information |
| `README.md`, `requirements.txt`, `LICENSE` | Usage, runtime dependencies and code license |
| `.gitattributes`, `.gitignore` | Stable checkout bytes and exclusions for generated files |
| `FILE_SHA256.json` | File size and SHA256 of each release file except the checksum list itself |
