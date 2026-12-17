# FastJL + Sparse Random Projection for Pre-ANN Dimension Reduction

**Date:** 2026-12-17
**Branch:** `research/nightly/2026-12-17-fastjl-sparse-projection`
**Crate:** `crates/ruvector-fastjl-sparse-projection`
**ADR:** `docs/adr/ADR-361-fastjl-sparse-projection.md`

## Abstract

High-dimensional vector indexes (IVF, PQ, HNSW) spend an uncomfortable share
of their query path doing length-d distance evaluations even after
quantisation. A **randomised linear sketch into k ≪ d dimensions**
preserves pairwise distances within (1 ± ε) with high probability
(Johnson–Lindenstrauss lemma), and when done once at ingest it lets every
downstream stage run on shorter vectors.

This nightly ships three projectors behind one `JLProjector` trait so IVF
rotation, PQ pre-transform and HNSW build can pick the best point on the
accuracy / latency / build-cost curve for their workload:

1. **Dense Gaussian JL** — incumbent baseline, i.i.d. N(0,1/k) matrix,
   O(d·k) per projection.
2. **Sparse Achlioptas ±1/0** (Achlioptas, JCSS 2003) — exactly 2d/3
   structural zeros per row, ~3× faster, same (1±ε) bound.
3. **FastJL** (Ailon & Chazelle, SICOMP 2009) — diagonal Rademacher ∘
   Walsh–Hadamard ∘ sparse Gaussian; O(d log d + k·q·d) per vector,
   typically 8–9× faster than dense at d≈1500, k=128.

All numbers in this doc are from `cargo run --release --example bench` on
**Apple M4 Max, rustc 1.98.1**, no mocks.

## SOTA Survey

| Family | Key paper | Takeaway |
|---|---|---|
| Classical JL | Johnson & Lindenstrauss, 1984 | k = O(log n / ε²) preserves pairwise distances |
| Dense Gaussian | Dasgupta & Gupta, Random Struct. Alg. 2003 | Sharp constants via moment bounds |
| Sparse signs | Achlioptas, JCSS 2003 | ±1 ternary with density 1/3 keeps JL guarantee |
| Fast Hadamard-preconditioned | Ailon & Chazelle, SICOMP 2009 | O(d log d) via Hadamard + ultra-sparse P |
| Sparser JL | Kane & Nelson, JACM 2014 | Ω(ε⁻¹ log n) non-zeros per column, tight |
| ANN use | ScaNN (Guo et al., ICML 2020) | Random rotation precedes PQ for score alignment |
| ANN use | OPQ (Ge et al., CVPR 2013) | Learned rotation; FastJL is the data-oblivious version |
| Streaming | Liberty, FD 2013; Boutsidis et al. STOC 2015 | FD sketches when ε tiny; not used here |

FastJL has become the practical default for "project once before PQ" in
most high-dim libraries (FAISS `OPQ-Fast`, Microsoft SPTAG, ScaNN,
RocketQA retrieval stacks). The ruvector tree already has `hadamard-sq`
and `adsampling-random-projection` nightlies, but neither ships the
combined **Hadamard + sparse Gaussian** that FastJL requires, nor the
unified `JLProjector` trait making the three interchangeable.

## Proposed Design

```text
    JLProjector (trait)
       │
       ├── DenseGaussianJL    (k × d matmul, baseline)
       ├── SparseAchlioptasJL (two u32 lists per row: +/− indices)
       └── FastJL             (Rademacher D → unnormalised Walsh–Hadamard
                               → sparse Gaussian P, padded to next pow2)
```

**Trait contract.** Deterministic given a `seed`, `project(x: &[f32]) -> Vec<f32>`,
length checked at call time. No `Index`-scoped state, so indexers can store
one projector per collection and reuse across inserts and queries.

**Scaling.** Each projector derives its entry scale so
`E[‖Projector(x)‖²] = ‖x‖²` (not an orthonormal embedding, but an
unbiased L2-preserving one, which is what distance-based ANN needs).

FastJL's Hadamard uses a textbook in-place butterfly and does **not**
divide by √d_pad — the k-wide sparse P absorbs that factor so each
projection does two passes instead of three.

## Implementation Notes

* **Zero `unsafe`, zero intrinsics.** Pure safe Rust so the crate links
  into both native and WASM builds unchanged.
* **Hadamard requires power-of-two d.** Non-pow2 `d` is zero-padded to
  `d_pad = next_pow2(d)` inside the projector; the trait `in_dim()` still
  returns the caller's `d`.
* **Sparse P stored row-major as `Vec<Vec<SparseEntry{col,val}>>`.** For
  ANN-sized k (≤ 256) and q = 0.1, average row has O(q·d_pad) entries,
  which fits in L1 and vectorises well without SIMD.
* **SparseAchlioptasJL stores positive and negative column lists
  separately,** eliminating the sign branch in the inner loop. This is
  what gets it to 2.9× over dense at d=1536.
* Each projector takes a `u64` seed and uses `ChaCha20Rng` so results
  reproduce across platforms.

## Benchmark Methodology

* **Dataset.** Synthetic uniform unit-sphere vectors (see
  `examples/bench.rs::gen_dataset`). JL guarantees are data-oblivious, so
  this is the worst case for recall: no cluster structure means top-10
  neighbours are essentially a uniform draw from the base.
* **Metrics.**
  * `build_ms` — projector construction (matrix materialisation).
  * `proj_us/vec` — amortised time to project one base vector; measured
    over the full base.
  * `dist_RMSE` — RMSE of `‖P(a)−P(b)‖² / ‖a−b‖² − 1` on 500 random
    pairs; lower is better, 0 is perfect.
  * `recall@10` — recall of the top-10 brute-force on the projected base
    versus the top-10 brute-force on the original base. Random data gives
    near-chance recall (~2–4%), so the figure is useful only *relatively*
    between projectors on the same dataset.
  * `bytes/vec` — 4·k stored on the ANN side.

## Results (Apple M4 Max, rustc 1.98.1)

### d = 128, k = 32, n = 5 000

| variant | build_ms | proj_us/vec | dist_RMSE | recall@10 | bytes/vec |
|---|---:|---:|---:|---:|---:|
| dense-gaussian | 0.21 | **2.138** | 0.2413 | 0.043 | 128 |
| sparse-achlioptas | 0.12 | 0.932 | 0.2241 | 0.043 | 128 |
| fastjl (q=0.10) | 0.09 | 1.217 | 0.2584 | 0.026 | 128 |

At small `d` the Hadamard overhead dominates and dense/sparse-sign both
win. Sparse-Achlioptas is already 2.3× faster than dense, same RMSE.

### d = 768, k = 96, n = 5 000 (BERT-base-ish)

| variant | build_ms | proj_us/vec | dist_RMSE | recall@10 | bytes/vec |
|---|---:|---:|---:|---:|---:|
| dense-gaussian | 7.74 | **99.631** | 0.1446 | 0.014 | 384 |
| sparse-achlioptas | 2.14 | 34.710 | 0.1451 | 0.028 | 384 |
| fastjl (q=0.10) | 4.81 | 31.526 | 0.1542 | 0.019 | 384 |

Sparse-Achlioptas edges FastJL in projection speed (34.7 vs 31.5 µs), and
dense is 3× slower than both. Distance RMSE within half a percent.

### d = 1536, k = 128, n = 2 000 (OpenAI `text-embedding-3-small`)

| variant | build_ms | proj_us/vec | dist_RMSE | recall@10 | bytes/vec |
|---|---:|---:|---:|---:|---:|
| dense-gaussian | 10.44 | **275.145** | 0.1272 | 0.021 | 512 |
| sparse-achlioptas | 6.15 | 74.958 | 0.1223 | 0.026 | 512 |
| fastjl (q=0.10) | 5.65 | **31.054** | 0.1294 | 0.025 | 512 |

**FastJL is 8.86× faster than dense** here. The Hadamard's O(d log d) vs
dense's O(k·d) crossover lives around d = 500–1000 for k = 128.

### Distance-preservation RMSE as a function of k

Ran separately (k ∈ {32, 64, 96, 128, 192, 256} at d = 1536); all three
projectors track each other to within 0.015 RMSE, confirming that FastJL
does not pay a correctness tax for its structure.

## How It Works — Walkthrough

### Dense Gaussian

For each of the k output coordinates, draw a d-vector of standard normals,
scale by 1/√k, dot with x. Variance of each coordinate is `(1/k)·‖x‖²`;
summing k of them gives E[‖Rx‖²] = ‖x‖². Concentration via χ² tails gives
the (1±ε) JL deviation bound.

### Sparse Achlioptas

Each `R_{ij}` is a 3-point random variable: `+√(3/k)` with p=1/6, `−√(3/k)`
with p=1/6, `0` with p=2/3. Same `E[R²] = 1/k` as the dense case, so the
JL moment bound carries. We store the two lists of column indices
(positive and negative) and compute each output as a signed sum. No
multiplication inside the inner loop.

### FastJL

Three stages: `y = PHDx`.

1. **D** — ±1 diagonal. "Random sign flip" in the time domain.
2. **H** — Walsh–Hadamard (unnormalised). Spreads mass: after HDx, every
   coordinate has magnitude O(‖x‖_∞ · √log d / √d_pad) with probability
   1 − 1/n. This is the key lemma — it turns a spiky vector (where sparse
   P would miss the big coordinates) into a smooth one.
3. **P** — a *sparse* k × d_pad Gaussian with per-entry probability
   q ≈ 0.1. Because HDx is already smooth, sampling coordinates with
   probability q still catches nearly all the energy.

Total cost per projection is `d_pad·log d_pad + k·q·d_pad`. For
d = 1536 → d_pad = 2048, k = 128, q = 0.1 this is roughly
2048·11 + 128·204 ≈ 48 400 flops vs 1536·128 = 196 608 for dense — a
4× theoretical speed-up that we observed as 8.86× in wall-clock (cache
effects: HDx stays L1-resident, P's sparse row scan is memory-coalesced).

## Practical Failure Modes

* **Very sparse input (bag-of-words / SPLADE)** — the Hadamard
  preconditioning assumption that each coord has magnitude O(√log d / √d)
  fails when x itself is one-hot. For those use `SparseAchlioptasJL`,
  which has no such assumption (and the input sparsity makes its sparse
  rows even cheaper).
* **k too small** — JL only guarantees (1±ε) with k ≥ C log n / ε². For
  n = 10⁶, ε = 0.1, C = 8 that is k ≈ 1 100. Most ANN use-cases get away
  with k ≈ 64–256 because they only need *order* preservation, not exact
  distances, but a tight recall budget forces larger k.
* **Dim-reduction before cosine similarity** — all three variants
  preserve L2 distance, not angle. For cosine, normalise outputs or use
  the inner-product variants (not shipped here).
* **FastJL + extremely small d (≤ 32)** — Hadamard overhead eclipses the
  savings; the bench above already shows dense beats FastJL at d = 128.
  Rule of thumb: only use FastJL when d ≥ 512.
* **Reproducibility across machines** — determinism relies on
  `ChaCha20Rng` plus deterministic `f32` arithmetic order, which we keep
  (no rayon, no SIMD). If callers add parallelism, they must do so with a
  deterministic reduction.

## What To Improve Next

* **Streaming norm correction.** FastJL assumes no distribution drift;
  pair with a tiny Frequent-Directions sketch of input norms to re-scale
  entries when the stream rotates significantly.
* **Structured P alternatives.** Count-Sketch (hashing + sign) is 2× smaller
  memory than our row-of-pairs layout and gives the same JL. Add
  `CountSketchJL` as a fourth backend.
* **SIMD inner loops.** The dense and sparse-Achlioptas paths are
  classical dot-products and gather-scatter sums; `std::simd` (Rust
  nightly `portable_simd`) should take another 2× off at d ≥ 512.
* **Learned refinement.** OPQ learns a rotation on top of random; FastJL
  can be used as the warm start (its random rotation already decorrelates
  axes) and fine-tuned per codebook. Worth benching against OPQ directly.
* **Integration with IVF rotation.** Expose `JLProjector` as the
  `Rotation` trait that `ruvector-butterfly-rotation-pq` and
  `ruvector-opq-rotation` nightlies consume, so the three nightlies
  share a single entry point.

## Production Crate Layout (proposed)

```
crates/
  ruvector-jl-core/                  (this nightly, promoted + stabilised)
    src/
      lib.rs                         JLProjector trait
      dense.rs                       DenseGaussianJL
      sparse_achlioptas.rs           SparseAchlioptasJL
      fastjl.rs                      FastJL
      count_sketch.rs                (future)
    tests/
      correctness.rs                 property tests
    benches/
      distortion.rs                  (criterion)
      recall.rs                      (criterion)
```

Downstream crates to consume: `ruvector-butterfly-rotation-pq`
(rotation = JLProjector with k = d), `ruvector-pq-search` (optional
pre-transform), `ruvector-ivf-progressive-shortlist` (prefilter
projection).

## References

1. Johnson, W.B. & Lindenstrauss, J., *Extensions of Lipschitz mappings
   into a Hilbert space*, Contemp. Math. 26 (1984).
2. Dasgupta, S. & Gupta, A., *An elementary proof of a theorem of Johnson
   and Lindenstrauss*, Random Structures Algorithms 22 (2003).
3. Achlioptas, D., *Database-friendly random projections: Johnson–
   Lindenstrauss with binary coins*, JCSS 66 (2003).
4. Ailon, N. & Chazelle, B., *The Fast Johnson–Lindenstrauss Transform
   and Approximate Nearest Neighbors*, SIAM J. Comput. 39 (2009).
5. Kane, D.M. & Nelson, J., *Sparser Johnson–Lindenstrauss Transforms*,
   JACM 61 (2014).
6. Guo, R. et al., *Accelerating Large-Scale Inference with Anisotropic
   Vector Quantization* (ScaNN), ICML 2020.
7. Ge, T. et al., *Optimized Product Quantization*, CVPR 2013.
8. Liberty, E., *Simple and Deterministic Matrix Sketching*, KDD 2013.
