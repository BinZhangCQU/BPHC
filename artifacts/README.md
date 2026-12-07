# Frozen source assets

`sensor_prior_basis_K13.json` stores 13 full-precision float32 vectors in training order. Coordinates are (dx, dy) in high-resolution pixels. The first vector is zero. The array SHA256 is `277317c149af42f4f02b02e0ff357ea27ec62004020aef91fac084f7bbe2ac2e`, computed on C-order little-endian float32 vector bytes. The displacement field uses a scale of 0.75.

`source_mixture_quantiles_Q256.npz` contains only the numeric arrays `pan_q` (1×256), `lms_q` (4×256) and `yb_q` (4×256). They are identical to the three buffers in each released checkpoint. The warped MS cue shares the MS reference. All three tables remain fixed on held-out backbones and unseen sensors. The loader uses the embedded tables by default.

File hashes are listed in the root manifest. See the root README for the scope of academic use.
