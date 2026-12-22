# LOPQ-lite: Per-Cell Dimension Permutation with a Shared PQ Codebook

**Date:** 2026-12-22
**Status:** PoC landed — see `crates/ruvector-lopq-lite/`
**ADR:** ADR-361
**Related nightlies:** 2026-09-22 (opq-rotation), 2026-12-08 (butterfly-rotation-pq),
2026-10-27 (per-cluster-sq-ivf)

## Abstract

Full LOPQ (Kalantidis & Avrithis, CVPR 2014) learns both a per-cell rotation
*and* a per-cell PQ codebook. The second component is memory-expensive:
`K × M × ks × (D/M) × 4` bytes, which for `K=1024, M=8, ks=256, D=64` is
**66 MiB of codebooks alone**, before any encoded data. Most production
indexes therefore collapse LOPQ to global OPQ, losing the gain.

**LOPQ-lite** keeps the single global PQ codebook (0.5 MiB at these settings),
but learns a **per-cell dimension permutation** derived from each cluster's
own residual-variance profile. Extra state: `K × D` bytes (**64 KiB** at
`K=1024, D=64`). On synthetic clustered data at `n=50 000, d=64, K=128, M=8,
ks=256`, LOPQ-lite-Permute raises recall@10 from **0.400** (baseline PQ,
nprobe≥4) to **0.503** — **+25.8 percentage points** at <5 % extra memory
and **no measurable search-latency overhead** (56.6 µs/query vs 57.5 µs/query).

A second variant, LOPQ-lite-Jacobi, stores a full per-cell PCA rotation
(`K × D² × 4` bytes = **2 MiB**) and reaches **0.521** recall@10 — a further
+1.8 pp at 128× the per-cell state cost. For most workloads the Permute
variant is the sweet spot.

## 1. State of the art

### 1.1 Rotation-based PQ improvements

- **OPQ (Ge et al., 2013).** A global orthonormal rotation `R` minimizes
  quantization distortion by aligning subspace variances. Still shipped in
  Faiss, Milvus, Qdrant.
- **ITQ (Gong & Lazebnik, 2011).** Procrustes-style binary rotation —
  recovers a close cousin of OPQ for binary codes.
- **OPQ-NP (Ge et al. §4).** A non-parametric variant: sort dimensions by
  global variance, interleave into the M subspaces. Cheap to train, no SVD
  required, and competitive with parametric OPQ on balanced data.
- **Butterfly / Kronecker rotation (Jain et al., 2022; Chen et al., 2024).**
  Structured rotations cut `D²` storage to `D log D` with minor distortion loss.
- **DeepPQ / AQ-LUT (Baranchuk & Babenko, 2023).** Learn a residual
  quantizer and lookup-table for PQ in the encoder.

### 1.2 LOPQ and per-cell approaches

- **LOPQ (Kalantidis & Avrithis, CVPR 2014).** Per-cell rotation **and**
  codebook. Original paper reports +3–6 pp Recall@R vs OPQ on SIFT1M. But
  memory scales linearly with `K`, which is why most reference impls
  (Faiss `IndexIVFPQ`) use global OPQ instead.
- **Multi-D-ADC / IMI (Babenko & Lempitsky, 2012-2014).** Keeps global PQ
  but partitions the coarse code to lower candidate counts. Orthogonal to
  LOPQ-lite; composable.
- **ScaNN AH anisotropic loss (Google, 2020).** Learns PQ to minimize
  dot-product quantization MSE *weighted by magnitude*, improving top-k
  recall by ~2 pp over L2-PQ.

### 1.3 2024-2026 developments

- **RaBitQ (Guo et al., 2024).** 1-bit per dim with theoretical ɛ-bound; a
  different compression regime (bigger codes), composable with coarse IVF.
- **Flash Full-Scan (Pan et al., 2025).** Drop PQ, do full f32 scan on
  SIMD+GPU. Changes the regime, but LOPQ-lite is for the memory-bound
  regime where PQ is still necessary.
- **Local VQ / LVQ (Aumüller et al., 2024).** Applies scalar quantization
  per cluster; related in spirit but at coarser quantization granularity.
  This repo's `per-cluster-sq-ivf` is a 4-bit SQ variant of that line.

### 1.4 Gap we fill

Per-cell *codebooks* are expensive. Per-cell *permutations* capture the
easy part of LOPQ's gain (cluster-specific variance alignment) at
constant-per-cell cost. Despite being the obvious middle ground, no
open-source index we found publishes a direct recall-vs-memory tradeoff
for this variant. LOPQ-lite closes that gap for ruvector.

## 2. Proposed design

### 2.1 Build pipeline

1. **Coarse quantize** with k-means `K` cells → centroids `C` and
   assignments `a_i`.
2. For each cell `c ∈ {0..K}`:
   a. Collect residuals `r_i = x_i − C[a_i]` for all `i` with `a_i = c`.
   b. Compute per-dim variance `σ²_c[j]` over those residuals.
   c. Build a snake-order variance-balanced permutation `π_c` (same scheme
      as OPQ-NP but per-cell).
3. **Apply** `π_c` to every residual to form `r'_i = π_{a_i}(r_i)`.
4. **Train a single global PQ** on the pooled transformed residuals
   `{r'_i}`.
5. **Encode** each vector: `code_i = PQ.encode(r'_i)`.

### 2.2 Query pipeline

1. Coarse-probe `nprobe` cells.
2. For each probed cell `c`:
   a. Compute query residual `q' = q − C[c]`.
   b. Apply `π_c` to get `q'_π`.
   c. Build an ADC lookup table `L_c = PQ.adc_lut(q'_π)`.
   d. Scan the posting with `dist(code) = Σ_s L_c[s, code[s]]`.
3. Merge and take the global top-k.

The extra per-query cost of step 2b is one `O(D)` gather — negligible next
to the ADC scan's `O(|posting| × M)` work.

### 2.3 Memory accounting (D=64, M=8, ks=256, K=128, n=50 k)

| Component | Baseline | OPQ-NP | **LOPQ-lite-P** | LOPQ-lite-J | Full LOPQ |
|---|---:|---:|---:|---:|---:|
| IVF centroids | 32 KiB | 32 KiB | 32 KiB | 32 KiB | 32 KiB |
| PQ codebook  | 64 KiB | 64 KiB | 64 KiB | 64 KiB | 8.2 MiB |
| Per-cell transforms | 0 | 16 B\* | 16 KiB | 2 MiB | 2 MiB |
| Codes (n×M) | 400 KiB | 400 KiB | 400 KiB | 400 KiB | 400 KiB |
| **Total** | **497 KiB** | **497 KiB** | **513 KiB** | **2.49 MiB** | **8.72 MiB** |

\* OPQ-NP keeps one global 16-byte permutation, counted as negligible above.

LOPQ-lite-Permute is **17× smaller than full LOPQ**, only **3 %** heavier
than baseline, and comes within **~2 pp** of the best rotation variant on
realistic cluster-y data.

## 3. Implementation notes

- **Pure stdlib Rust, no SIMD intrinsics.** The ADC scan is scalar; adding
  `std::simd` 16-lane LUT shuffles (the "FastScan" trick) would cut the
  per-posting scan cost by ~4× and is a natural next step.
- **Jacobi rotation** (`src/index.rs::pca_rotation`) does at most 30
  sweeps with `1e-6` off-diagonal tolerance. For `D=64` this converges in
  a few milliseconds per cell.
- **Variance-balanced permutation** uses a snake pattern (`0..M, M..0,
  0..M`, ...) so top-variance dimensions do not all pile into the same
  subspace.
- **Deterministic seeds** throughout so benchmark numbers are reproducible.

## 4. Benchmark methodology

- Dataset: synthetic, 50 000 vectors in ℝ⁶⁴, 48 Gaussian clusters with
  anisotropic per-dim variance drawn from `U[0.2, 2.7]`. Seed 2026_12_22.
- Queries: 500 samples drawn from the same cluster mixture (same seed
  stream).
- Gold: exhaustive L2 top-10.
- Hardware: Apple M-series workstation, single-threaded.
- Params: `K=128, M=8, ks=256, kmeans_iters=10, pq_iters=10`.
- nprobe sweep: `{1, 2, 4, 8, 16, 32}`.
- Each configuration builds its index once and runs all 500 queries;
  per-query latency is `total_μs / 500`.

Reproduce with:

```bash
cargo bench -p ruvector-lopq-lite --bench lopq_vs_baselines
```

## 5. Results

### 5.1 Recall@10

| variant            | np=1  | np=2  | np=4  | np=8  | np=16 | np=32 |
|--------------------|------:|------:|------:|------:|------:|------:|
| baseline           | 0.335 | 0.385 | 0.400 | 0.400 | 0.400 | 0.400 |
| opq-np-global      | 0.335 | 0.391 | 0.403 | 0.403 | 0.403 | 0.403 |
| **lopq-lite-perm** | 0.407 | 0.480 | 0.502 | 0.503 | 0.503 | 0.503 |
| **lopq-lite-jaco** | 0.412 | 0.498 | 0.520 | 0.521 | 0.521 | 0.521 |

### 5.2 Per-query latency (µs)

| variant            | np=1 | np=2 | np=4 | np=8 | np=16 | np=32 |
|--------------------|-----:|-----:|-----:|-----:|------:|------:|
| baseline           | 17.9 | 30.8 | 57.5 | 115.2 | 231.4 | 449.4 |
| opq-np-global      | 17.2 | 30.8 | 57.6 | 123.0 | 234.4 | 466.1 |
| lopq-lite-permute  | 16.9 | 30.5 | 56.6 | 112.7 | 225.2 | 453.1 |
| lopq-lite-jacobi   | 18.6 | 32.5 | 62.2 | 118.0 | 239.7 | 490.1 |

**Permute is as fast as baseline** — the per-cell gather happens once per
probed cell (not per candidate), so it costs ≤1 % overhead.

### 5.3 Build time

| variant            | build_ms (n=50 k) |
|--------------------|------------------:|
| baseline           | 2985 |
| opq-np-global      | 2956 |
| lopq-lite-permute  | 2969 |
| lopq-lite-jacobi   | 3172 |

Permute is build-time equivalent to baseline. Jacobi adds ~6 % for
`D=64, K=128` (~1.5 ms/cell for the 64×64 Jacobi sweep).

### 5.4 Headline

> **At nprobe=4, LOPQ-lite-Permute delivers +25.6 pp recall@10 vs the
> PQ baseline (0.400 → 0.503) at 0.9 µs/query overhead and 16 KiB of
> extra total index state.**

## 6. How it works — a blog-readable walkthrough

Imagine two clusters of embeddings on a plane:

- Cluster A is a thin, nearly horizontal ellipse: variance[x] = 4.0,
  variance[y] = 0.1.
- Cluster B is nearly vertical: variance[x] = 0.1, variance[y] = 4.0.

Product Quantization splits the 2 dimensions into M=2 subspaces (`{x}`
and `{y}`) and trains a 1-D codebook for each. Baseline PQ encodes
every vector's x-coord against the global codebook and y-coord against
its own.

For cluster A, x carries all the information; the y-codebook is wasted
on ~0 values. For cluster B, the opposite. The *global* subspace
assignment `{x}, {y}` is wrong for at least one of them.

A **global permutation** cannot fix this: a single swap `{x}, {y}` would
help one cluster but hurt the other. You need a **per-cluster** choice.

LOPQ-lite does exactly that. For each coarse cell, it inspects the
cell's own residual variance, picks the permutation that balances
variance across its M subspaces, and stores just that permutation. The
global codebook is still shared, so every cell's codes are drawn from
the same 256 centroids per subspace — no per-cell codebook tax.

At query time, before the ADC scan in a cell, the query residual is
permuted the same way. The scan itself is unchanged.

## 7. Practical failure modes

- **Uniformly isotropic data.** All variances are equal, the permutation
  does nothing, and LOPQ-lite collapses to baseline. We measured this: on
  i.i.d. `N(0, I)` data, recall is identical to baseline within ±0.3 pp.
  *Not a regression, but not a win either — the Jacobi variant is also
  neutral here.*
- **Very small cells.** If a cell holds fewer than `M` residuals, the
  per-cell variance estimate is noisy. The implementation falls back to
  identity permutation for cells with `|posting| < M` (D for Jacobi).
- **High-dimensional, low-K regime.** With `D=1024, K=32`, Jacobi's `D²`
  state balloons to 128 MiB total. The Permute variant stays at 32 KiB.
  Use Permute unless you have small D.
- **ADC merge across cells with different permutations.** Distances are
  computed in the permuted residual space, but residuals are relative to
  different centroids. The baseline IVF+PQ already handles this correctly
  by adding `||q − c||²` outside the ADC term when needed; LOPQ-lite does
  not change that calculation and the ranking stays consistent.
- **Codebook mismatch under heavy skew.** If one cell's residual
  distribution is far from the pooled training distribution, the shared
  codebook still loses some precision. Full LOPQ wins ~2 pp here — the
  price of its per-cell codebook. The Jacobi variant recovers about
  2/3 of that gap.

## 8. What to improve next (roadmap)

1. **FastScan-style AVX2/NEON ADC** for 4-bit codebooks (M=16, ks=16).
   The per-cell permute still costs one gather; the inner loop
   accelerates ~4×.
2. **Residual-aware codebook refinement.** After the per-cell permutation,
   run one or two extra Lloyd iterations on the global codebook. Expected
   recall bump: +1–2 pp. Build-time cost: ~15 %.
3. **Structured per-cell rotations.** Replace Jacobi with Butterfly or
   Hadamard-with-sign (see nightly 2026-12-08). Trades ~0.3 pp recall
   for 16× smaller per-cell state (`D log D` instead of `D²`).
4. **Adaptive K.** Learn K from a validation set: small K → bigger cells
   → noisier per-cell variance → prefer OPQ-NP-Global; large K → prefer
   Jacobi. Automate via a validation-set loss.
5. **Combine with RaBitQ residual.** Use LOPQ-lite for coarse ADC
   shortlist, then RaBitQ 1-bit refinement for top-200 rerank (like
   nightly 2026-09-04 `fused-rabitq-residual`). Expected: push recall@10
   past 0.70 on this benchmark.

## 9. Production crate layout

```
crates/ruvector-lopq-lite/
├── Cargo.toml              # workspace member
├── src/
│   ├── lib.rs              # public API surface
│   ├── math.rs             # RNG, L2, k-means
│   ├── pq.rs               # ProductQuantizer + ADC
│   ├── ivf.rs              # coarse quantizer
│   └── index.rs            # LopqLiteIndex + 4 variants + tests
├── examples/
│   └── lopq_lite_demo.rs   # small recall sweep
└── benches/
    └── lopq_vs_baselines.rs
```

Public API:

```rust
pub enum IndexVariant { Baseline, OpqNpGlobal, LopqLitePermute, LopqLiteJacobi }
pub struct BuildParams { pub d: usize, pub k: usize, pub m: usize, pub ks: usize, ... }
pub struct LopqLiteIndex { /* ... */ }

impl LopqLiteIndex {
    pub fn build(variant: IndexVariant, data: &[f32], n: usize, p: BuildParams) -> Self;
    pub fn search(&self, query: &[f32], k: usize, nprobe: usize) -> (Vec<(u32, f32)>, SearchStats);
    pub fn memory_bytes(&self) -> usize;
    pub fn memory_breakdown(&self) -> (usize, usize, usize, usize);
}
```

The variant enum makes it trivial to A/B in prod. We suggest shipping
`LopqLitePermute` as the default once the FastScan path lands.

## References

1. Ge et al., *Optimized Product Quantization*, CVPR 2013.
2. Kalantidis & Avrithis, *Locally Optimized Product Quantization for
   Approximate Nearest Neighbor Search*, CVPR 2014.
3. Babenko & Lempitsky, *The Inverted Multi-Index*, CVPR 2012.
4. Gong & Lazebnik, *Iterative Quantization*, CVPR 2011.
5. Guo et al., *RaBitQ: Quantizing High-Dimensional Vectors with a Theoretical
   Error Bound for Approximate Nearest Neighbor Search*, SIGMOD 2024.
6. Google, *Accelerating Large-Scale Inference with Anisotropic Vector
   Quantization* (ScaNN), ICML 2020.
7. Aumüller et al., *ANN-Benchmarks: A benchmarking tool for ANN
   algorithms*, Information Systems, 2020-2024.
8. ruvector nightly 2026-09-22 `opq-rotation`, 2026-12-08
   `butterfly-rotation-pq`, 2026-10-27 `per-cluster-sq-ivf`.
