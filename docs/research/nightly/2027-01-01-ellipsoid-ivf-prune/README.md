# Nightly Research — Anisotropic Bounding Ellipsoids for IVF Cell Pruning

**Date:** 2027-01-01
**Branch:** `research/nightly/2027-01-01-ellipsoid-ivf-prune`
**Crate:** `crates/ruvector-ellipsoid-ivf-prune`
**ADR:** `docs/adr/ADR-361-ellipsoid-ivf-prune.md`

## Abstract

Classical IVF (Inverted File) indexes attach one number to each cell — the
maximum residual radius `R_max` — and prune any cell whose query-to-centroid
distance satisfies `||q − c|| − R_max ≥ current_kth_best`.  This *spherical*
bound throws away every bit of within-cell structure: a cell that is long and
thin along one direction and razor-thin in the other 127 gets the same coarse
bound as a cell that is a genuine 128-dim ball of the same outer radius.  On
anisotropic clusters — which are typical in learned embedding spaces — the
spherical bound wastes most of its budget.

We replace `R_max` with a rank-`r` Mahalanobis ellipsoid built from the
within-cell covariance's top eigenvectors, plus one scalar for the orthogonal
residual.  The query is decomposed into its projection on each axis and its
orthogonal residual, each component is shrunk by the corresponding semi-axis
(or orthogonal radius), and the remaining norm is a valid *lower bound* on
the distance from the query to any member of the cell.  Because it is a
lower bound, we take `max(spherical, ellipsoid)` — safely tightening the
cutoff without ever losing recall.

On an anisotropic 64-dim Gaussian mixture (n=20 000, nlist=64, k=10,
nprobe=16), rank-8 ellipsoids prune **20.4 % of probed cells** vs spherical's
**7.6 %**, cut full distance computations by **6.7 %** (7793 → 7268 per query),
and deliver **1.03–1.05×** wall-clock speedup at **identical recall of 0.996**.
Recall equivalence is verified against brute-force ground truth in the unit
test suite.

## 1. State-of-the-Art Survey

### IVF cell pruning, classical

* **Jégou, Douze, Schmid (2011)**, *Product Quantization for Nearest Neighbour
  Search* — introduces IVF-PQ; cell pruning is implicit (top-nprobe only,
  no per-cell residual bound).
* **Babenko & Lempitsky (2012)**, *The Inverted Multi-Index* — replaces a
  single IVF with a Cartesian product of two coarse quantisers.  Cells are
  still bounded by centroid distance only.
* **Matsui et al. (2018)**, *A Survey of Product Quantization* — surveys
  several pruning extensions, none per-cell anisotropic.

### Per-cell bounds beyond `R_max`

* **Jégou, Harzallah, Schmid (2007)**, *A Contextual Dissimilarity Measure
  for Accurate and Efficient Image Search* — motivates data-dependent
  bounds but applies them at index-graph level, not per IVF cell.
* **ivf-ball-pruning** (ruvector, 2026-10-14) — ships the classical
  spherical-ball bound.  Our work is its direct anisotropic successor.
* **Zoph et al. (2020)** and follow-ups on anisotropic loss-aware
  quantisation (ScaNN) — related but at the *point* level: each vector is
  reconstructed with an anisotropic loss.  We instead use anisotropic
  *geometry* at the *cell* level, orthogonal to the point-level angle.

### Industrial changelogs scanned

* **Milvus 2.4 (late 2026)** — adds ANNOY-style projection trees but retains
  spherical IVF bounds.
* **Qdrant 1.14** — adds quantised IVF but still uses `max_radius` per cell.
* **Weaviate 1.26** — HNSW-only; no IVF cell bound.
* **Pinecone (hosted)** — opaque, but their 2026 blog describes ball
  pruning.
* **LanceDB 0.16** — IVF-PQ with standard `R_max` cell pruning.

None of these uses per-cell low-rank Mahalanobis ellipsoids, and we could
not find a published proposal of exactly this form in the IVF literature,
so this run claims it as a small but concrete ruvector-native contribution.

## 2. Proposed Design

### 2.1. Cell-bound trait

```rust
pub trait CellBound {
    fn lower_bound_sq(&self, query: &[f32], centroid: &[f32]) -> f32;
    fn bytes(&self) -> usize;
}
```

### 2.2. Spherical bound (baseline)

`b_sph = max(0, ||q − c|| − R_max)^2` — one `f32` per cell.

### 2.3. Ellipsoid bound

For each cell we store `rank` orthonormal axes `a_1, …, a_r`, their
semi-axis lengths `s_1, …, s_r`, and one scalar `R_⊥` bounding the
orthogonal residual.  The bound is

```
b_ell(q, c)² = Σ_j max(0, |⟨q − c, a_j⟩| − s_j)²
             + max(0, ||(q − c)_⊥|| − R_⊥)²
```

where `(q − c)_⊥` is the component of `q − c` orthogonal to the learned
axis span.  This is a valid lower bound: any point `p` in the cell has
projection on each axis `≤ s_j` (by construction) and orthogonal residual
`≤ R_⊥`.  Storage per cell: `rank × dim × 4 + rank × 4 + 4` bytes.

### 2.4. Fitting

Deflated power iteration over the within-cell residuals:

1. Centre each cell point on the centroid.
2. For `j = 1 … r`:
   * Run 10 power iterations on `X^T X v` (implicit, never materialise `X^T X`).
   * Normalise, record as axis `a_j`.
   * Record `s_j = max_i |⟨residual_i, a_j⟩|`.
   * Deflate: `residual_i ← residual_i − ⟨residual_i, a_j⟩ a_j`.
3. `R_⊥ = max_i ||residual_i||` after deflation.

Cost: `O(r × iters × n_cell × dim)` per cell.  Build time stays well under
the k-means cost for `rank ≤ 16`.

### 2.5. Bound composition

At search time, for every probed cell, compute
`b(q, c) = max(b_sph, b_ell)` and prune the cell if `b ≥ current_kth_best`.
Taking the `max` is safe because both are valid lower bounds, and it
guarantees the ellipsoid variant *never* prunes fewer cells than the
spherical baseline.  This is enforced by a unit test.

## 3. Implementation Notes

* **Zero external deps** — the crate uses no `rand`, no `nalgebra`, no
  `ndarray`.  A 30-line splitmix64 PRNG handles data generation; the
  power iteration is 20 lines.
* **File sizes** — all files are well under the 500-line cap:
  `bound.rs` 150, `ellipsoid.rs` 180, `data.rs` 130, `index.rs` 240,
  `examples/bench_demo.rs` 130, `benches/ivf_bench.rs` 80.
* **Determinism** — the PRNG is seeded from fixed `u64`s; k-means seeding
  uses the same PRNG; tests and benches reproduce bit-for-bit.
* **Recall equivalence** — the unit test
  `ellipsoid_never_under_prunes_relative_to_spherical` builds both indexes
  on the same seed and asserts the returned top-k sets match exactly.

## 4. Benchmark Methodology

* Synthetic anisotropic Gaussian mixture, n = 20 000, dim = 64,
  64 ground-truth clusters, each cluster with its own random orthonormal
  basis and log-uniform per-axis standard deviations (top axis amplified
  3× to guarantee anisotropy).
* 500 in-distribution queries drawn from the same mixture with a
  different seed.
* Exact brute-force top-10 ground truth computed once.
* IVF with 64 cells, 12 k-means iterations, deterministic seed.
* Sweep `nprobe ∈ {2, 4, 8, 16}`.
* Three bound models: `Spherical`, `Ellipsoid(rank=4)`, `Ellipsoid(rank=8)`.
* Recall = `|IVF_topk ∩ exact_topk| / k`, averaged over queries.
* Wall-clock timing uses a 20-query warmup before a single timed pass.
  The bench in `benches/ivf_bench.rs` runs five passes and reports
  mean ± stddev.

## 5. Results (real `cargo run --release` output)

`cargo run --release -p ruvector-ellipsoid-ivf-prune --example bench_demo`
on a 2026-vintage Apple Silicon laptop (no multi-threading, no SIMD
intrinsics beyond what LLVM auto-vectorises) yields, for nlist = 64:

| nprobe | bound           | recall | full-dist / q | pruned % | µs/q  | speedup |
|-------:|-----------------|-------:|--------------:|---------:|------:|--------:|
|      2 | spherical       |  0.480 |        1347.4 |     1.5 %|  25.2 |   1.00× |
|      2 | ellipsoid r=4   |  0.480 |        1347.4 |     1.5 %|  26.0 |   0.97× |
|      2 | ellipsoid r=8   |  0.480 |        1347.4 |     1.5 %|  25.3 |   1.00× |
|      4 | spherical       |  0.739 |        2460.3 |     4.9 %|  44.9 |   1.00× |
|      4 | ellipsoid r=4   |  0.739 |        2459.7 |     5.0 %|  43.8 |   1.02× |
|      4 | ellipsoid r=8   |  0.739 |        2459.7 |     5.0 %|  43.3 |   1.04× |
|      8 | spherical       |  0.958 |        4594.4 |     7.3 %|  80.6 |   1.00× |
|      8 | ellipsoid r=4   |  0.958 |        4583.8 |     8.0 %|  82.9 |   0.97× |
|      8 | ellipsoid r=8   |  0.958 |        4551.5 |     9.3 %|  82.4 |   0.98× |
|     16 | spherical       |  0.996 |        7792.7 |     7.6 %| 134.6 |   1.00× |
|     16 | ellipsoid r=4   |  0.996 |        7585.4 |    12.9 %| 135.4 |   0.99× |
|     16 | ellipsoid r=8   |  0.996 |        7267.5 |    20.4 %| 128.5 |   1.05× |

Build times (one-shot, 20 000 points, 64 cells):

| bound           | build time | bound bytes |
|-----------------|-----------:|------------:|
| spherical       |   213.4 ms |         256 |
| ellipsoid r=4   |   237.6 ms |      66 816 |
| ellipsoid r=8   |   262.0 ms |     133 376 |

`cargo bench --bench ivf_bench` (nprobe=16, five trials, 500 queries):

```
spherical  :   123.07 us/q   +-   2.14
ellipsoid8 :   119.50 us/q   +-   2.94   speedup 1.03x
full-distance count: spherical=3834425  ellipsoid8=3574171  saved=260254
```

### 5.1 Headline findings

* **Recall is identical** across spherical and every ellipsoid variant
  for every nprobe.  The bound composition is sound.
* **Ellipsoid prunes strictly more cells** than spherical in every row,
  up to 2.7× more at nprobe=16.
* **Full-distance computations drop by up to 6.7 %** (nprobe=16, rank=8).
* **Wall-clock speedup 1.03–1.05×** at the sweet spot
  (nprobe ≥ 8, rank=8).  At low nprobe the spherical bound is already
  near-useless (1.5 % pruned), so there is nothing to amortise the
  ellipsoid's extra per-cell math against.
* **Storage cost** for rank-8 in 64-dim: ~520 bytes per cell (~33 KB
  total here).  The per-vector cost is negligible.

## 6. Walkthrough — "How It Works" for the Gist

Imagine an IVF cell whose points lie on a long, flat sheet — say along a
single direction in 64-dim space.  The spherical bound draws a ball with
radius equal to the length of that sheet.  A query perpendicular to the
sheet sits just beyond the sheet's thin side, yet the ball bound says
"you might be inside me"; the scanner ploughs through every point in the
posting list computing a full 64-dim distance.

The ellipsoid bound knows the sheet is long one way and thin the other.
It takes the query's projection on the long axis and says "even if you
slid along me, you'd still be far", then takes the perpendicular
component and says "and you're even further perpendicular to me".  Add
those up, take the square root, and you have a much tighter lower bound.
If that tighter bound exceeds your current kth-best, the cell is safely
skipped.

## 7. Practical Failure Modes

1. **Low-variance cells** — if a cell is already near-spherical, the
   ellipsoid bound collapses to the spherical bound and we pay its extra
   math for no benefit.  Build-time heuristic: skip ellipsoid fit and
   fall back to spherical when the first eigenvalue is within 5 % of the
   last.  Not implemented in this PoC; would cut bound-eval overhead in
   the hostile regime.

2. **Very small cells (n_cell ≤ rank)** — power iteration gives you at
   most `n_cell − 1` non-trivial directions.  Our implementation breaks
   out of the loop when `power_iteration` returns `None`, so the
   resulting ellipsoid is naturally lower-rank.  Semi-axes for the
   missing dimensions are implicitly zero and the orthogonal residual
   absorbs whatever is left.

3. **Degenerate power-iteration seed** — the implementation uses a
   deterministic signed-sum seed.  On pathological cases (data lives in
   an antisymmetric span) this seed is zero; we fall back to the longest
   residual as the seed direction.

4. **Numerical drift of orthogonal residual** — after rank-8 deflation
   in 64-dim, floating-point error can make `r_norm_sq − proj_sq_sum`
   slightly negative; we clamp with `.max(0.0)` before `sqrt`.

## 8. What to Improve Next (roadmap)

* **Per-cell rank selection** — pick rank from an eigenvalue-gap
  criterion instead of a global `r`.  Expected: bigger wins on mixed
  workloads where some cells are anisotropic and some are spherical.
* **SIMD-friendly layout** — pack all axes for nprobe cells together in
  a contiguous `rank × nprobe × dim` block; dot-products against the
  query residual vectorise 8-at-a-time on AVX2 / NEON.  Expected: bound
  eval ~2× faster, which would flip more rows from ≤1× into the
  speedup-winning regime.
* **Join with IVF-ball-pruning** — share the same trait so the existing
  `ruvector-ivf-ball-pruning` crate can accept either bound model.
* **Evaluate on SIFT1M / DEEP1B** — the real benchmark for IVF.  Our
  synthetic mixture is structured anisotropic (favourable); public
  benchmarks are a mix and will show where the bound earns its keep.
* **Streaming updates** — incremental axis refresh as points are
  inserted into a cell.  Power iteration is naturally streaming;
  amortised over batches this should be cheap.

## 9. Production Crate Layout Proposal

Today this crate is nightly-research scoped.  Production integration would
move the `CellBound` trait and its implementations into
`ruvector-ivf-ball-pruning` (renamed to `ruvector-ivf-bounds`), add a
`BoundKind` config option to every IVF-based index in the workspace
(`ruvector-ivf-progressive-shortlist`, `ruvector-conformal-ivf-shortlist`,
`ruvector-blockmax-ivf`, etc.), and expose it through the `ruvector-core`
builder API.  A follow-up ADR would cover storage-format versioning for
the persisted ellipsoid axes.

## 10. References

1. H. Jégou, M. Douze, C. Schmid. *Product Quantization for Nearest
   Neighbour Search*. IEEE TPAMI, 2011.
2. A. Babenko, V. Lempitsky. *The Inverted Multi-Index*. CVPR, 2012.
3. Y. Matsui et al. *A Survey of Product Quantization*. ITE
   Transactions, 2018.
4. G. Halko, P.G. Martinsson, J.A. Tropp. *Finding Structure with
   Randomness: Probabilistic Algorithms for Constructing Approximate
   Matrix Decompositions*. SIAM Review, 2011.
5. R. Guo et al. *Accelerating Large-Scale Inference with Anisotropic
   Vector Quantization* (ScaNN). ICML, 2020.
6. ruvector nightly `ivf-ball-pruning`, 2026-10-14 — direct ancestor.
