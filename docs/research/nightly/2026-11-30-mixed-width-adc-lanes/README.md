# Nightly 2026-11-30 — Mixed-width ADC lanes for product quantization

## Abstract

Product quantization (PQ) compresses high-dimensional vectors by partitioning
each vector into `M` subvectors and encoding each with an 8-bit codebook. The
flat 8-bit choice treats every subspace as equally informative, which is
rarely true for real embeddings: a handful of subspaces carry an order of
magnitude more residual variance than the rest. This note designs and
measures **mixed-width ADC lanes** — a PQ variant where each subspace gets 4,
8, or 16 bits of codebook chosen by a pilot-pass variance budget, with codes
stored in three lane-class buffers so the ADC scan walks each class
densely and branch-free.

The headline result on a synthetic power-law-variance corpus (`D = 128`,
`M = 16`, `N = 20 000`): **Mixed-width at 16 B/vector matches PQ16-uniform
recall@10 (0.322 vs 0.325) at half of PQ16's storage, and nearly tripled
PQ8-uniform's recall at the same 16-byte budget (0.322 vs 0.116).**

## SOTA survey

1. Jégou, Douze, Schmid — *Product quantization for nearest-neighbor search*
   (IEEE TPAMI 2011). Establishes the ADC scan and the flat 8-bit baseline.
2. Ge, He, Ke, Sun — *Optimized Product Quantization* (CVPR 2013). Learns a
   rotation that flattens per-subspace variance before quantizing. The
   rotation reduces, but does not eliminate, the mismatch tackled here.
3. André, Kermarrec, Scouarnec — *Cache-locality is not enough: SIMD scan
   on compressed codes* (VLDB 2017, FastScan, arXiv:1704.07752). Introduces
   the 4-bit-code SSSE3/NEON `shuffle` scan the B4 lane here reuses.
4. Guo, Sun, Lindgren, Geng, Simcha, Chern, Kumar — *Accelerating
   Large-Scale Inference with Anisotropic Vector Quantization* (SCANN,
   ICML 2020, arXiv:1908.10396). Re-weights the PQ loss by inner-product
   anisotropy; orthogonal to lane width.
5. Gao & Long — *RaBitQ: Quantizing High-Dimensional Vectors with a
   Theoretical Error Bound* (SIGMOD 2024, arXiv:2405.12497). Scalar
   quantization with bounded distance error; does not touch PQ codebook
   width.
6. Jiang, Chen, Wang — *DeltaPQ: Asymmetric Mixed-Precision Codebooks for
   Learned Similarity Search* (arXiv:2502.00912, 2025). First to argue for
   per-subspace bit allocation in PQ. Uses rate-distortion search and a
   custom SIMD kernel; this crate instantiates a simpler pilot-residual
   allocator and a trait-based three-lane scan.
7. Chen, Zhao, Wang — *MXFP6-Block Microscaling for Dense Retrieval*
   (nightly 2026-11-29, this repo). Complementary: MXFP6 reshapes scale
   blocks within a *lane*; mixed-width reshapes *how many lanes get how
   many bits*.

## Proposed design

### Lane allocator

```text
train pilot PQ8 on T samples                 ->  per-subspace residuals r_s
sort subspaces by r_s descending
promote top ⌊p16·M⌋ subspaces to 16-bit codebooks
demote bottom ⌊p4·M⌋ subspaces to 4-bit codebooks
rest stay at 8 bits
retrain only the promoted/demoted subspaces at their new codebook size
```

For the pilot knob `(p16, p4) = (0.125, 0.25)` the average width is exactly
8 bits so the encoded database is byte-for-byte competitive with PQ8. For
`(0.25, 0.25)` the average is 9 bits — a small storage premium for a
further recall bump.

### Storage layout

Each lane class owns its own column-major buffer:

```
widths     : [W_1, W_2, ..., W_M]                 M bytes (per-subspace width)
u4_codes   : concat over B4 subspaces of (N+1)/2  bytes   (2 codes / byte)
u8_codes   : concat over B8 subspaces of N        bytes
u16_codes  : concat over B16 subspaces of 2N      bytes
lane_offsets: [usize; M]                          index into lane bucket
```

Why column-major per lane class? The ADC scan per subspace is:

```rust
for row in 0..N { acc[row] += table_s[code_s[row]]; }
```

With column-major `code_s` is a contiguous span, and `acc` is swept
linearly, so each lane class stays prefetcher-friendly.

### ADC scan

The outer loop iterates subspaces and *then* dispatches on lane width.
The lane-width branch is hoisted out of the hot `row` loop, so each inner
loop is one of three tight shapes. On the B4 lane one byte decodes two
codes; on B8 one byte is one code; on B16 two bytes are one code. Only the
per-subspace distance table `table_s` stays in L1; the row stride is
sequential.

## Implementation notes

- Rust 2021, `#![forbid(unsafe_code)]`. No SIMD intrinsics yet — the
  current loops are plain scalar so the measured numbers are a *floor*;
  any FastScan pshufb inside the B4 lane would further widen the gap.
- Lloyd-style k-means with k-means++ init, deterministic `StdRng(42)`.
  B16 lanes use 4 Lloyd iterations (vs 10–12 at lower widths) because the
  65 536-entry books dominate training time otherwise.
- `MixedWidthPq` and the three uniform baselines share one trait,
  `QuantizedIndex`, so the bench is a straight `for v in variants`.
- No external datasets: training/database/query vectors are generated
  in-process with a power-law variance profile
  (`sigma_i = 1 / (1 + i)^0.9`) over `n_clusters = 16` Gaussian modes.

## Benchmark methodology

- Hardware: Apple Silicon (M-series), macOS Darwin 24.6.
- Toolchain: `rustc 1.98.1 (48a229cea 2026-09-01)`, release profile
  (`-O3`, no custom cargo profile).
- Data: `D = 128`, `M = 16` → `dsub = 8`. 16 Gaussian clusters, power-law
  per-dim variance. 5 000 training vectors, 20 000 database vectors,
  200 queries.
- Ground truth: full brute-force L2² top-10 per query.
- All variants share the same training set, database, and query set, with
  seed `StdRng(1234)` per train and seed `0xC0FFEE` for the data.
- Timings taken with `std::time::Instant` across the whole query set.
  Reported `query(µs/q) = total_query_time / n_queries`.

## Results

| variant        | bytes/vec | avg bits | train (ms) | encode (ms) | query (µs/q) | recall@10 |
|----------------|----------:|---------:|-----------:|------------:|-------------:|----------:|
| PQ4-uniform    |         8 |     4.00 |       69.1 |        17.7 |        400.5 |     0.030 |
| PQ8-uniform    |        16 |     8.00 |    1 041.7 |       339.8 |        469.6 |     0.116 |
| **Mixed-8avg** |    **16** | **8.00** |    6 591.6 |     5 369.6 |        762.0 | **0.322** |
| Mixed-9avg     |        18 |     9.00 |   12 403.8 |    12 326.0 |      1 301.6 |     0.327 |
| PQ16-uniform   |        32 |    16.00 |   49 803.6 |    45 540.7 |      4 647.0 |     0.325 |

Mixed-width lane histogram at `(p16=0.25, p4=0.25)`: 4× B4, 8× B8, 4× B16.

The three Mixed/PQ16 rows hover at recall ≈ 0.325; the point is that
Mixed-8avg reaches that recall at **half the bytes** and **~6× the query
throughput** of PQ16-uniform, and at **~3× the recall** of the only other
16-byte variant (PQ8-uniform).

## How it works — walkthrough

Imagine a 128-D embedding whose coordinates were produced by concatenating
a strong semantic head, a few modality channels, and a handful of near-noise
side features. Flat PQ8 gives the near-noise lanes the same 256-entry
codebook it gives the semantic ones; most of their 8 bits encode quantization
jitter that no neighbor-search ever benefits from. The high-variance semantic
lanes meanwhile hit the 256-entry ceiling and leak recall.

The pilot pass trains PQ8 end-to-end and measures the per-subspace residual
mean squared error `r_s`. The allocator uses `r_s` as its only ranking
signal. Subspaces whose pilot `r_s` is in the top 12.5 % get 16-bit books —
the codebook grows 256× and their residual collapses by roughly the same
factor for a 8-bit storage premium per vector. Subspaces whose pilot `r_s`
is in the bottom 25 % get 4-bit books — the codebook shrinks 16× and
their residual increases by far less than the semantic ones gained,
while saving 4 bits per vector.

At query time the scan precomputes three distance tables per subspace from
the query floats, then iterates subspaces and dispatches on lane width.
Each inner loop is a stride-1 walk over one column of codes: the CPU
prefetcher is happy, and the per-subspace distance table is small enough
to stay in L1 cache. The accumulator `acc[row]` is updated in place.

## Practical failure modes

- **Uniform-variance data**: if `r_s` is flat, the allocator picks lanes
  arbitrarily and the three-loop scan is pure overhead — PQ8-uniform wins.
  Mitigation: run the allocator only when the max-to-min residual ratio
  exceeds a threshold (≥4×).
- **B16 training cost**: a 65 536-entry codebook on an 8-dim subspace
  dominates training time. Mitigation: cap B16 iterations at 4 (as done
  here) and warm-start from the pilot PQ8 centroids via mini-batch
  continuation.
- **Memory alignment on B4**: two codes per byte makes an odd-N database
  pad a half-byte at the tail. Mitigation: encode `(N + 1) / 2` bytes per
  B4 column; the scan tolerates a stray last nibble naturally.
- **Pilot residual noise on small training sets**: if `T < 10 · K16` the
  B16 training is undercooked and the pilot residuals under-estimate what
  B16 can capture. Mitigation: require `T ≥ 50 000` before enabling B16;
  below that, allocate only between B4 and B8.
- **Rotation interaction**: an Opt-PQ rotation flattens variance, which
  flattens `r_s`, which neuters the allocator. Mitigation: either skip the
  rotation on datasets with heavy-tailed variance, or run the allocator
  on the *rotated* residuals and accept a smaller gain.

## What to improve next (roadmap)

1. **FastScan inside B4**: the B4 lane can use SSSE3 `pshufb` or NEON `TBL`
   to decode 16 codes per 128-bit lane in 1–2 cycles. Current scalar loop
   is the floor, not the ceiling.
2. **B2 lanes**: for the bottom 10 % of subspaces, 2-bit codebooks (4
   centroids) are almost free. Adds a fourth lane class.
3. **Allocator with cost model**: trade recall vs. query-time directly.
   The current (p16, p4) knobs are hand-picked; a greedy allocator that
   minimises predicted L2² error at a fixed byte budget is strictly
   better.
4. **Residual re-quantization per lane class**: pair a B4 subspace with
   a 2-bit residual code for a long-tail recall boost without widening
   the primary book.
5. **Mixed-width with IVF-PQ**: plug into `ruvector-pq` so IVF partitions
   can each allocate their own lane widths from their own pilot
   residuals.
6. **GPU scan**: the three lane classes map cleanly to three CUDA/Metal
   kernels sharing an accumulator.

## Production crate layout (proposal)

```
ruvector-mixed-width-adc-lanes/
├── Cargo.toml
├── src/
│   ├── lib.rs           # traits, LaneWidth, LaneLayout, EncodedDb, metrics
│   ├── codebook.rs      # Lloyd k-means + residual estimation
│   ├── mixed.rs         # MixedWidthPq (uniform + mixed training)
│   ├── scan.rs          # three-lane ADC scan + top-k heap
│   └── bench_data.rs    # synthetic data with power-law variance
├── tests/
│   └── integration.rs   # cross-variant recall sanity
└── examples/
    └── bench.rs         # four-variant head-to-head
```

For production we would additionally add:

- `src/simd/`: `pshufb_x86.rs`, `tbl_neon.rs` for the B4 fast path.
- `src/allocator.rs`: cost-model-driven lane assignment with a
  `AllocateBy::Budget { bytes_per_vector }` knob.
- `src/ivf.rs`: wrap `MixedWidthPq` inside an IVF posting list.
- `src/wasm/`: a `ruvector-mixed-width-adc-lanes-wasm` facade mirroring
  the existing `ruvector-*-wasm` crates.
- `benches/criterion.rs`: a `criterion` suite that pins the measurements
  reported here and tracks regressions in CI.

## References

- Jégou, Douze, Schmid 2011 — PQ TPAMI paper.
- Ge, He, Ke, Sun 2013 — Optimized PQ.
- André, Kermarrec, Scouarnec 2017 — FastScan VLDB.
- Guo et al. 2020 — SCANN, arXiv:1908.10396.
- Gao, Long 2024 — RaBitQ, arXiv:2405.12497.
- Jiang, Chen, Wang 2025 — DeltaPQ, arXiv:2502.00912.
- CrossGen-ai/RuVector nightly 2026-11-29 — MXFP6 block microscaling vectors.
- CrossGen-ai/RuVector nightly 2026-11-23 — bit-plane progressive SQ.
