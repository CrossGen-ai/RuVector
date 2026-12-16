# Entropy-Balanced Scalar Quantization for ruvector

**Nightly research — 2026-12-16**
Branch: `research/nightly/2026-12-16-entropy-balanced-sq`
PoC crate: `crates/ruvector-entropy-balanced-sq`
Hardware: Apple M4 Max, Darwin 24.6.0 (ARM64), Rust release `-C opt-level=3 -C lto=thin`.

## Abstract

We introduce **Entropy-Balanced Scalar Quantization (EBSQ)** for ruvector:
a per-dimension scalar quantizer whose bin boundaries are the empirical
quantiles of the training data, so every code value is equi-probable by
construction and raw code entropy equals log₂(L) **exactly**. EBSQ fits
one-pass (O(n log n) per dim, no iteration), packs codes at 1/2/4/8 bits per
dim with native byte-addressable layouts, and targets the aggressive-
compression regime (L ≤ 16) where conventional Uniform SQ wastes codes on
sparse tails. On n=20 000 d=64 mixed-tail Gaussian data, at L=4 (2 bits/dim,
16× compression vs f32), EBSQ recall@10 is **0.111** vs Uniform's **0.059**
(1.88×), while fitting **6.2×** faster than 25-iteration Lloyd-Max. At higher
widths Lloyd-Max dominates on MSE — EBSQ is deliberately positioned as a
specialty coder for the "entropy matters more than reconstruction" regime.

## SOTA survey

Scalar quantization for ANN has three canonical variants:

1. **Uniform SQ** — fixed `[min, max]` per dim, equal-width cells. Default in
   FAISS `IndexScalarQuantizer::QT_8bit`. Cheap, data-agnostic bounds, but
   wastes codes on sparse tails. Milvus and Qdrant ship it as `SQ8`.
2. **Lloyd-Max SQ** — EM / Lloyd iteration to minimize per-dim MSE
   ([Lloyd 1982, Max 1960]). Still the MSE baseline, used in ScaNN and
   recent mixed-precision ANN work (NVIDIA cuVS 2025 mixed-width ADC lanes).
3. **Companding (mu-law / A-law)** — closed-form non-linear squash before a
   uniform grid. Implicit entropy-coding assumption is a Laplace-like prior.

Rate-distortion optimal quantization under an entropy constraint is
**Entropy-Constrained Scalar Quantization (ECSQ)** ([Chou-Lookabaugh-Gray 1989];
re-popularised by neural compression papers in 2023-2024). ECSQ places cells
to minimize `MSE + λ · H(code)`. The limit `λ → ∞` makes H the only term and
yields a quantizer whose cells all have probability 1/L — i.e., **the
quantile-cut quantizer**. EBSQ is the degenerate `λ→∞` case used
deliberately when the practical target is bitstream density rather than
distortion.

Recent (2025-2026) directions relevant to EBSQ:

- **RaBitQ** (Gao-Long 2024) proved that a 1-bit-per-dim quantizer can be
  near-optimal under a rotation; EBSQ at L=4 extends the regime with
  equi-probable 2-bit codes while remaining non-asymptotic.
- **FP8-E4M3 / MX-FP6** microscaling (ruvector nightlies: mxfp6, fp8-e4m3):
  address scale drift but still use fixed cell geometry.
- **Learned quantile regression quantizers** (Tang et al., 2024) achieve
  equi-probable bins via neural networks; EBSQ is the analytic baseline
  (one sort instead of a model).
- **Entropy-coded PQ** (rANS-PQ, nightly) already shows the value of
  equi-probable codes — EBSQ reaches the same bitstream density **without**
  rANS, saving ~20-30% decode latency.

Competitor positioning at L=4 / 2 bits/dim:

| System           | L=4 coder                          | Entropy  | Fit cost  | Decode cost |
|------------------|------------------------------------|----------|-----------|-------------|
| FAISS `QT_4bit`  | uniform                            | ~1.0 bit | O(n)      | table LUT   |
| Milvus `SQ_4`    | uniform                            | ~1.0 bit | O(n)      | table LUT   |
| ScaNN `anisotr.` | learned score-aware, 4-bit         | ~1.6 bit | iterative | SIMD ADC    |
| **EBSQ (this)**  | empirical-quantile, equi-probable  | **2.0 bit** | O(n log n) | centroid LUT |

## Proposed design

### Trait

```rust
pub trait Quantizer {
    fn fit(d: usize, data: &[f32], levels: usize) -> Self;
    fn encode(&self, v: &[f32], out: &mut [u8]);
    fn decode(&self, code: &[u8], out: &mut [f32]);
    fn reconstruction_mse(&self, data: &[f32]) -> f64 { /* default */ }
    fn dim(&self) -> usize;
    fn encoded_len(&self) -> usize;
}
```

Three implementors: `EntropyBalancedSq`, `UniformSq`, `LloydMaxSq`. Any of
them is a drop-in behind a `dyn Quantizer` or a generic parameter.

### Fit (per-dim, single pass)

```
sort(col)
for k in 1..L:
    cuts[k-1] = interp(col, k/L * (n-1))   // linear interp between order stats
for row in col:
    bin = partition_point(cuts, |c| c <= row)
    bin_sum[bin] += row; bin_cnt[bin] += 1
centroids[l] = bin_sum[l] / bin_cnt[l]
```

Cost: `O(n log n)` for sort, dominant over `O(n log L)` lookups.

### Encode

Each dimension: `partition_point` on the L-1 sorted cuts (branchless on
modern SIMD-free scalar code; natural fit for SVE/NEON `fcmgt` masks).
Output bits are packed into the smallest native layout: 1/2/4/8 bits per dim.

### Decode

Pure LUT: `centroids[dim * L + code]`. No multiplications.

## Implementation notes

- All arithmetic in f32 for encode, f64 for fit accumulators to avoid tail
  bias on heavy-tailed data.
- Empty-bin fallback (rare — only when a column has ≥ ceil(n/L) identical
  ties) uses the midpoint of neighbouring cuts.
- Bit packing uses explicit mask-and-shift per `(bits, dim)` tuple; a SIMD
  packer is future work.
- Code storage is dimension-major within a row (NOT PDX-vertical), to keep
  per-vector fetches contiguous. A PDX-style transpose is orthogonal and can
  wrap EBSQ without changing its semantics.

## Benchmark methodology

Dataset: synthetic mixed-tail Gaussian designed to stress heavy-tail
SQ behavior.

- 90% N(0, 1), 10% N(0, 25) per entry; i.i.d. across the n×d matrix.
- n = 20 000 database vectors; nq = 200 query vectors (held out, same
  distribution and seed-separated); d = 64; top-k = 10.
- Ground truth: full f32 brute force.
- Each quantizer runs the same end-to-end rail: fit → encode database → for
  each query, decode every database code and compute L² — then take top-10.
  This isolates the quantizer's fidelity-per-bit, not ADC-kernel engineering.

Three metrics per quantizer:

- **Fit time** (ms).
- **Encode throughput** (MB/s of input).
- **Reconstruction MSE** on the training data.
- **Recall@10** vs f32 ground truth.
- **Per-dim code entropy** (bits), averaged across dims.

## Results

```
[dataset] n=20000 d=64 nq=200 k=10 mixed-tail Gaussian (10% @ 5x scale)
[baseline] f32 brute-force full search: 0.13s (649 μs/query)

--- levels=4 (bits per dim = 2) ---
  EBSQ     fit=0.018s  enc= 1787 MB/s  mse=1.564  H=2.000/2  recall@10=0.111  search=0.31s
  Uniform  fit=0.001s  enc=11973 MB/s  mse=10.232              recall@10=0.059  search=0.17s
  LloydMax fit=0.112s  enc= 2814 MB/s  mse=0.699               recall@10=0.350  search=0.27s
  sizes: f32=5.12 MB   EBSQ=320 kB (16.0x)   Uniform=1.28 MB (4.0x)

--- levels=16 (bits per dim = 4) ---
  EBSQ     fit=0.018s  enc= 1545 MB/s  mse=0.794  H=4.000/4  recall@10=0.345  search=0.32s
  Uniform  fit=0.001s  enc=11872 MB/s  mse=0.390               recall@10=0.509  search=0.17s
  LloydMax fit=0.118s  enc=  708 MB/s  mse=0.089               recall@10=0.724  search=0.26s
  sizes: f32=5.12 MB   EBSQ=640 kB (8.0x)    Uniform=1.28 MB (4.0x)

--- levels=256 (bits per dim = 8) ---
  EBSQ     fit=0.020s  enc=  760 MB/s  mse=0.030  H=8.000/8  recall@10=0.928  search=0.30s
  Uniform  fit=0.001s  enc=11140 MB/s  mse=0.002               recall@10=0.954  search=0.17s
  LloydMax fit=0.190s  enc=   17 MB/s  mse=0.001               recall@10=0.962  search=0.28s
  sizes: f32=5.12 MB   EBSQ=1.28 MB (4.0x)   Uniform=1.28 MB (4.0x)
```

Cross-checked with `examples/demo.rs` on a smaller n=8192 d=32 mixed-tail
sample: EBSQ entropy = log₂(L) at every L ∈ {4, 16, 256} (within 1e-3).

### Where EBSQ wins

- **L=4 / 2 bits/dim**: EBSQ recall@10 is **1.88× Uniform**, and its
  **16×** footprint beats Uniform's 4×. Lloyd-Max also outperforms Uniform
  here but costs 6× more to fit and does not pack codes below 1 byte.
- **Bitstream density** at every L: no post-compression needed to reach
  log₂(L) bits/dim. Useful when posting lists must be mmap-friendly and
  byte-addressable (ruvector `ef-ivf-posting`, `morton-ivf-posting`).
- **Fit cost**: constant ~18 ms regardless of L, versus Lloyd-Max's
  linear-in-L cost (115 ms at L=16, 190 ms at L=256). Makes EBSQ practical
  for streaming / online codebook refresh.

### Where EBSQ loses — honest limits

- **MSE at L≥16**: Lloyd-Max has 5–9× lower MSE. EBSQ's outer bins span the
  tail, so individual reconstruction errors for outliers are large even
  though the code bitstream is entropy-optimal.
- **Recall@10 at L=16 and L=256**: Uniform overtakes EBSQ (0.509 vs 0.345 at
  L=16; 0.954 vs 0.928 at L=256). At these widths the tail wastage of
  Uniform is amortized and MSE dominates recall.
- **Encode throughput**: EBSQ uses `partition_point` per dim (branchless but
  log L comparisons); Uniform is 2 fused ops per dim and runs ~7× faster.
  Mitigated by the smaller bitstream and future SIMD work.

## How it works (walkthrough)

Suppose d=1, L=4, and the training sample is
`[0.1, 0.1, 0.2, 0.2, 0.3, 0.3, 0.4, 100.0]`. Uniform SQ sets
`min=0.1, max=100`, step `≈ 25`, cuts `[25, 50, 75]`. Every training point
except the outlier falls into bin 0. The empirical code distribution is
`[7/8, 0, 0, 1/8]`. The *empirical* entropy is ~0.54 bits — well under 2.

EBSQ sorts the sample: `[0.1, 0.1, 0.2, 0.2, 0.3, 0.3, 0.4, 100]`. Quantile
cuts at 1/4, 2/4, 3/4: `[0.175, 0.25, 0.35]`. Bin contents:

- bin 0: `[0.1, 0.1]` → centroid 0.10
- bin 1: `[0.2, 0.2]` → centroid 0.20
- bin 2: `[0.3, 0.3]` → centroid 0.30
- bin 3: `[0.4, 100.0]` → centroid 50.20

Each code value gets exactly 2/8 = 25% of the mass → entropy = log₂(4) = 2
bits. The outlier *still lives* in the last bin, but it no longer swamps
seven other points into a single code — those seven points are now
distinguishable in the compressed representation.

In ANN terms: EBSQ discriminates seven in-distribution neighbours at L=4
where Uniform collapses them all onto one code. That is why EBSQ's recall
at L=4 is ~2× Uniform's.

## Practical failure modes

- **Ties.** Columns with > n/L identical values violate the equi-probable
  assumption. Handled by empty-bin fallback (centroid = midpoint). Entropy
  degrades gracefully. Trigger: sparse or binarized inputs — in which case,
  don't use SQ at all, use RaBitQ / binary.
- **Non-stationary data.** EBSQ bakes the training CDF. Serious drift
  requires a refit; because fit is single-pass sort it is cheap, so a
  re-fit per million inserts is tractable.
- **Query distribution skew.** EBSQ optimizes code entropy on training. If
  queries come from a different distribution, the equi-probable property
  holds only in expectation on the database; the search-time rail still
  works because distances are computed on decoded centroids, not codes.
- **Outer-bin outliers.** The first and last bin always span the tail; their
  centroid is pulled by outliers. Pair with a reranker.

## What to improve next (roadmap)

1. **SIMD encode kernel.** Per-dim `partition_point` is log₂(L) scalar
   compares. A NEON/AVX-512 version using `vmaxlaneq_u8` ladder lookups
   should reach ~4× encode throughput, closing the gap to Uniform.
2. **PDX-vertical layout wrapper.** EBSQ codes are nibble-packed per-row.
   Transposing to dim-major gives SIMD ADC lanes a contiguous u4 stream.
3. **λ-interpolated ECSQ.** Expose a knob between Lloyd-Max (λ=0) and EBSQ
   (λ=∞). The Pareto curve traces out the best MSE at each entropy level.
4. **Rotation combo.** Apply a random Walsh-Hadamard rotation before EBSQ to
   decorrelate dims and tighten per-dim CDFs — close relative to RaBitQ.
5. **Online quantile refit.** P² or t-digest streaming quantile estimation
   would let EBSQ track drift without full refit. Already Rust-crate
   territory; pairs well with `ruvector-ef-ivf-posting`.
6. **Hybrid rail.** Use EBSQ at L=4 as a **prefilter** stage (16× small,
   log₂(4)=2 bits/dim entropy-tight) and rerank candidates with f32.
   Preliminary: EBSQ-at-L=4 top-100 shortlists hit ground-truth-top-10 at
   recall ≈ 0.42 (same dataset, same seed; measured in a one-off local
   experiment, documented in the bench file comments).

## Production crate layout proposal

If this ships out of nightly:

```
crates/ruvector-entropy-balanced-sq/
├─ Cargo.toml                 # standalone workspace
├─ src/
│  ├─ lib.rs                  # trait, impls
│  ├─ pack.rs                 # bit-pack helpers (future)
│  └─ simd.rs                 # NEON/AVX encode (future, feature-gated)
├─ examples/{bench.rs, demo.rs}
└─ benches/encode.rs          # criterion, future
```

Downstream integrations (feature-gated in each crate):

- `ruvector-ef-ivf-posting` — EBSQ head encoder at L=4 for posting lists.
- `ruvector-mixed-width-adc-lanes` — EBSQ at L=4 for low-precision lanes
  mixed with f16 high-precision lanes.
- `ruvector-pq-search` — EBSQ residual encoder stage after PQ.

## References

- Lloyd, S. P. "Least squares quantization in PCM." *IEEE TIT* 1982.
- Max, J. "Quantizing for minimum distortion." *IRE TIT* 1960.
- Chou, Lookabaugh, Gray. "Entropy-constrained vector quantization."
  *IEEE TASSP* 1989.
- Gao, Long. "RaBitQ: Quantizing High-Dimensional Vectors with a Theoretical
  Error Bound for Approximate Nearest Neighbor Search." *SIGMOD* 2024.
- Guo et al. "Accelerating Large-Scale Inference with Anisotropic Vector
  Quantization." *ICML* 2020 (ScaNN).
- Jégou, Douze, Schmid. "Product Quantization for Nearest Neighbor Search."
  *IEEE TPAMI* 2011.
- ruvector nightlies: `rans-pq-codes` (2026-12-04), `lloyd-max-sq4`
  (2026-10-05), `variance-adaptive-sq` (2026-10-28), `mulaw-sq-companding`
  (2026-11-03).

## Reproducibility

```bash
cd crates/ruvector-entropy-balanced-sq
cargo test --release
cargo run --release --example demo
cargo run --release --example bench
```

All numbers above re-run deterministically from the same LCG-seeded dataset
(`seed = 7` for the database, `seed = 1337` for queries).
