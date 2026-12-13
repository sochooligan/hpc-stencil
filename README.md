# stencil prototype

This is a self-contained prototype used to produce the local evidence in
`docs/申报正文.md`. It is not the final submission package; the final package
will be rebuilt on the frozen verifier host.

## What is implemented

- 5 source files / 4 stages:
  - `src/w1_io.cpp` — argument parsing, `.bin` I/O, driver
  - `src/w2_layout.cpp` — allocation and layout conversion
  - `src/w3_stencil.cpp` — stencil kernel (baseline / reference / upper)
  - `src/w4_boundary.cpp` — Dirichlet / Neumann / periodic boundary handling
  - `src/w5_temporal.cpp` — time-stepping and double-buffer management
- `baseline`: scalar, no tiling, no explicit SIMD, no temporal fusion, no
  alignment-specific path.
- `reference`: 8-wide AVX2 interior kernel, explicit SIMD; keeps the same
  semantics and the same 5-file API.
- `upper`: 16-wide AVX2/FMA unroll; used as the upper anchor.
- Counterexamples: `buffer` (wrong output buffer), `tail` (skipped vector tail),
  `overlap` (second overlapping update).
- Python tools: deterministic `.bin` generator, float64 checker, external
  wall-clock measurement, local anchors builder, scoring demo.

## Build and run

```bash
make VARIANT=baseline
make VARIANT=reference
make VARIANT=upper

./build/stencil_baseline --input data/visible/visible-small-00.bin --output out.bin
python3 tools/grade.py --instance data/visible/visible-small-00.bin --output out.bin
```

## Data

`data/` was generated with `tools/generate.py`:

- visible 20 / train 30 / eval 30
- tiers: visible/train `N,T = 260,160 / 340,210 / 420,260`
- eval extrapolation: `325,200 / 425,263 / 525,325` (+25% N and T)
- N is not a multiple of 16; `260 % 16 = 4`, `340 % 16 = 4`, `420 % 16 = 4`
- all instance payloads have pairwise distinct SHA-256
- mandatory edge tests: N=100/157, T=1/37/91 all pass

## Measurement and scoring

```bash
python3 tools/measure.py --cpu 1 \
  --instances train/train-small-00.bin train/train-medium-00.bin train/train-large-00.bin \
  --variants baseline reference upper --repeats 9 --out results/demo.json

python3 tools/make_anchors.py
python3 tools/score.py
```

`tests/anchors.json` is a **local, non-frozen** prototype artifact. It is not a
substitute for the final 8-group calibration on the frozen verifier host.

## Four-state check

```bash
bash tests/test.sh
```

This verifies nop / reference / upper all pass correctness, while the three
counterexamples are rejected by the checker.

## License and provenance

`LICENSE` and `NOTICE` are verifier-side. They contain the upstream provenance
and the upstream BSD-style non-endorsement terms. Do not copy them into the
agent-visible package or into any file exposed to the solving model; the
agent-visible package keeps only the self-developed copyright notice.
