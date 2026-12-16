# Run the bake-off

`rdtx bakeoff` measures every representation of the same material in one table: byte points
of BC1+BC4, Intel NTC shipped, Intel NTC fine-tuned, uncompressed RGBA8, and a visible
`block-domain model: not built` row.

## 1. Run it

```sh
RDNA_LATENT_DATA=/path/to/data target/release/rdtx bakeoff --markdown
```

The `--markdown` output is the body of `docs/BENCH.md`. `--csv` prints the
rate-distortion rows as CSV for plotting. Console output (no flag) is the same table.

Options:

- `--iterations 20`: dispatches per latent-set decode timing run.
- `--quality fast|balanced|high`: rgbcx search effort for the BC1/BC4 rows (default
  `balanced`).
- `--finetuned-mlp PATH`: second latent-set row; defaults to the checked-in
  `data/michel/bc1_mip/mlp_0_finetuned.bin` or the copy beside the latents.

## 2. Read the answer

The RD answer compares BC1+BC4 at the closest byte point above the latent set's 27,985,800 bytes:
BC1+BC4 1/2 full chain ([N-bake-bc1-half](../reference/numbers.md#n-bake-bc1-half)) is 30,758,376 bytes, 28.838 dB PSNR and 35.66 deg normal p99, against
the latent set's 33.108 dB and 21.36 deg ([N-bake-ntc](../reference/numbers.md#n-bake-ntc)). Numbers:
[N-bake-bc1-half](../reference/numbers.md#n-bake-bc1-half),
[N-bake-ntc](../reference/numbers.md#n-bake-ntc),
[N-bake-ft](../reference/numbers.md#n-bake-ft). Bytes and quality are stable across runs; timing
cells move.

## 3. Check the fine-tuned row guard

The bakeoff asserts that the fine-tuned row has identical bytes to the shipped row. It also
asserts a mean-of-lanes gain of at least +1.0 dB ([N-cited-ft](../reference/numbers.md#n-cited-ft)). The gain
itself is cited from PR #7 and PR #11.
