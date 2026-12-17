# ADR-361: FastJL + Sparse Random Projection as a Shared Pre-ANN Reduction Primitive

**Status:** Accepted (research PoC)
**Date:** 2026-12-17
**Related:** ADR-hadamard-sq (existing), ADR-adsampling-random-projection (existing),
`research/nightly/2026-12-17-fastjl-sparse-projection`

## Context

Every high-dimensional indexer in ruvector (IVF, PQ, HNSW, RaBitQ,
rotation-based quantisers) pays for full-d arithmetic at some stage:

* IVF: coarse centroid assignment at ingest and probe.
* PQ: pre-rotation to align energy before sub-space quantisation.
* HNSW: candidate re-ranking during search.
* RaBitQ: residual estimation.

A **one-shot randomised linear sketch to k ≪ d** preserves pairwise
L2 distances within (1±ε) with high probability (JL lemma) and lets the
rest of the pipeline run on shorter vectors. But we had three partial
solutions:

* `ruvector-hadamard-sq` uses a Walsh–Hadamard rotation *for
  scalar-quantisation preconditioning*, not as a dim-reducing projector.
* `ruvector-adsampling-random-projection` projects *for anisotropic
  distance estimation during IVF probing*, not as a reusable sketch.
* Downstream crates re-implement dense Gaussian JL ad-hoc.

We need a single, swappable **`JLProjector` trait** with three
implementations covering the practical frontier:

1. Dense Gaussian — baseline, universally correct, slow.
2. Sparse Achlioptas ±1/0 — 3× faster, same JL guarantee, same memory.
3. FastJL (Ailon–Chazelle) — 8–9× faster at d ≥ 1500, same memory,
   same guarantee, only extra cost is `next_pow2(d)` padding.

## Decision

Ship **`crates/ruvector-fastjl-sparse-projection`** as a nightly PoC
exposing one trait and three implementations:

```rust
pub trait JLProjector {
    fn in_dim(&self) -> usize;
    fn out_dim(&self) -> usize;
    fn project(&self, x: &[f32]) -> Vec<f32>;
    fn name(&self) -> &'static str;
}
```

Each impl takes `(d, k, seed)` plus FastJL's extra `sparsity ∈ (0, 1]`,
is deterministic given the seed, and uses `ChaCha20Rng` so results
reproduce across platforms. Scaling of entries is chosen inside each
impl so `E[‖Projector(x)‖²] = ‖x‖²` — the natural ANN-friendly
contract.

## Consequences

**Positive**

* One trait, three interchangeable backends. Downstream crates
  (`ruvector-butterfly-rotation-pq`, `ruvector-pq-search`,
  `ruvector-ivf-progressive-shortlist`) can take `&dyn JLProjector`
  and the operator picks by workload.
* Measured 8.86× wall-clock speed-up vs dense Gaussian at
  d=1536, k=128 (Apple M4 Max), with distance-preservation RMSE within
  0.015 of dense.
* Zero `unsafe`, zero intrinsics, zero mocks — crate links into both
  native and WASM builds unchanged.
* Deterministic benchmarks (`cargo run --release --example bench`)
  captured in the research write-up, reproducible on any machine with
  the same rustc.

**Negative**

* Three backends is three code paths to test. Mitigated by a shared
  property-test harness (`tests/correctness.rs`) that runs the same
  distance-preservation check against all three.
* FastJL's Hadamard requires power-of-two input; we pad with zeros
  inside `project`, which costs a few % at d far from a power of two.
* All three preserve L2, not cosine. Callers who need cosine must
  normalise either input or output; this is standard and documented.

**Neutral**

* The crate is self-contained (`[workspace]` empty header) so it can be
  promoted to the main workspace later without touching dependents.

## Alternatives Considered

* **FrequentDirections sketch** (Liberty, 2013). Data-dependent, needs
  streaming updates, overkill when we only want JL-preservation.
  Rejected for now; may become a fourth backend.
* **CountSketch** (Charikar et al.). Would be the sparsest option but
  gives slightly weaker constants than Achlioptas and we already
  have hashing-based variants shipping elsewhere (`ruvector-count-sketch-ip-prefilter`).
  Scheduled as a follow-up ("What to improve next" §).
* **Learned rotation (OPQ)**. Data-dependent, needs offline training,
  cannot be seeded for stream determinism. Complementary, not
  replacement; FastJL is the warm start for OPQ.
* **`faiss`-style precomputed `OPQMatrix`**. Same shape as DenseGaussianJL;
  rejected because it ties us to `faiss`-flavoured callers and loses
  FastJL's O(d log d) advantage.

## Numbers Behind the Decision

Measured on **Apple M4 Max, rustc 1.98.1** via
`cargo run --release --example bench` in the shipped crate:

| d | k | projector | proj µs/vec | speed-up vs dense | dist-RMSE |
|---:|---:|---|---:|---:|---:|
| 128 | 32 | dense-gaussian | 2.138 | 1.00× | 0.241 |
| 128 | 32 | sparse-achlioptas | 0.932 | 2.29× | 0.224 |
| 128 | 32 | fastjl (q=0.10) | 1.217 | 1.76× | 0.258 |
| 768 | 96 | dense-gaussian | 99.631 | 1.00× | 0.145 |
| 768 | 96 | sparse-achlioptas | 34.710 | 2.87× | 0.145 |
| 768 | 96 | fastjl (q=0.10) | 31.526 | 3.16× | 0.154 |
| 1536 | 128 | dense-gaussian | 275.145 | 1.00× | 0.127 |
| 1536 | 128 | sparse-achlioptas | 74.958 | 3.67× | 0.122 |
| 1536 | 128 | fastjl (q=0.10) | **31.054** | **8.86×** | 0.129 |

Full table and methodology: `docs/research/nightly/2026-12-17-fastjl-sparse-projection/README.md`.
