# ADR-361: Entropy-Balanced Scalar Quantization (EBSQ)

- **Status**: Proposed (research PoC in `crates/ruvector-entropy-balanced-sq`)
- **Date**: 2026-12-16
- **Related**: ADR-359 (e-means shared clustering), prior nightly SQ work (Lloyd-Max SQ, variance-adaptive SQ, mu-law companding)

## Context

ruvector already ships several scalar quantizer variants for vector compression:
Lloyd-Max (MSE-optimal via iterative k-means on 1D), mu-law companding
(fixed non-linear curve), variance-adaptive SQ (per-dim range scaling), and
LVQ. Every one of these optimizes *reconstruction error* (MSE) on a training
sample. None of them targets the complementary objective: **code entropy**.

On real embedding workloads (transformer last-layer features, CLIP, OpenAI
ada), the per-dimension distribution has a long tail. A uniform [min, max]
scalar quantizer wastes codes on sparse tail bins — at L=4 levels, ~90% of a
dimension's mass falls into one of the two centre bins, so the effective code
utilization is ≈1 bit, not 2. Lloyd-Max partially fixes this but requires
iteration, and its bin probabilities are still uneven, so the raw byte stream
is not entropy-maximal and needs follow-on compression (rANS, FSE) to recover
the wasted bits.

EBSQ addresses the opposite end of the Pareto curve: **maximum code entropy
per bit, by construction**. Its bin boundaries are the empirical quantiles of
the training distribution per dimension, so every code value carries exactly
1/L of the probability mass and raw code entropy equals log₂(L) **exactly**,
with no post-compression step.

## Decision

Add a new research crate `ruvector-entropy-balanced-sq` providing the
`EntropyBalancedSq` quantizer alongside `UniformSq` and `LloydMaxSq`
baselines, all behind a shared `Quantizer` trait. The crate is standalone
(its own `[workspace]` root) to keep workspace builds unaffected, matching
the pattern used by other nightly research crates.

The quantizer:

- Fits in a single O(n log n) pass per dimension (sort + take L quantile cuts
  + bin-mean centroid). No iteration.
- Packs codes at 1, 2, 4, or 8 bits per dimension depending on L ∈ {2, 4, 16,
  256}, giving native 16× / 8× / 4× / 4× vs f32.
- Exposes `code_entropy(data)` so callers can verify the information-theoretic
  guarantee empirically.
- Decodes to per-bin mean reconstruction centroids, not bin midpoints
  (strictly better MSE-wise than quantile cuts alone).

## Consequences

**Positive.**

- Deterministic, iteration-free fitting: ~18 ms for n=20 000, d=64 on M4 Max,
  versus ~120 ms for 25-iteration Lloyd-Max at the same width. Fit cost scales
  with sort complexity only, so streaming / online refit stays cheap.
- At aggressive compression (L=4, 2 bits/dim, 16× smaller than f32), EBSQ
  retrieval recall@10 beats Uniform SQ by ~1.9× on heavy-tailed data (0.111
  vs 0.059). This is the regime where Uniform SQ's wasted-tail collapse
  dominates, and where EBSQ's equi-probable property is most valuable.
- Raw byte stream is entropy-maximal, so no rANS / FSE step is required to
  reach log₂(L) bits/dim; useful when posting lists must be mmap-friendly
  byte-addressable.
- Trait-based `Quantizer` lets EBSQ drop into IVF posting encoders, PQ
  residual encoders, and reranker rails without further refactor.

**Negative / explicit limits.**

- EBSQ is **not** MSE-optimal. On pure-Gaussian or already-ranged data at
  higher widths (L ≥ 16), Lloyd-Max has 5–9× lower MSE and higher ANN recall.
  Use EBSQ when the goal is *code utilization at the bitstream boundary*, not
  reconstruction fidelity.
- Outer bins (first and last) span the distribution tail, so their
  reconstruction centroid can be far from true values. EBSQ must be paired
  with a reranker when exact top-k is needed.
- Requires a training-data pass; it is not suitable for truly data-free
  encoding (use mu-law or uniform there).

**Alternatives considered.**

- **Lloyd-Max** (ADR history): kept as the MSE baseline. EBSQ is additive, not
  a replacement.
- **mu-law companding**: closed-form but data-agnostic; equi-probable only
  under the specific mu-law prior. EBSQ is strictly more general on real data.
- **Entropy-constrained scalar quantization (ECSQ)** (Berger, 1971; Chou-Lookabaugh-Gray, 1989):
  iteratively minimizes MSE subject to an entropy budget. More powerful but
  iterative; EBSQ is the degenerate case `λ→∞` (pure entropy target), which
  is exactly what the aggressive-compression regime wants.
- **Non-uniform quantizer learned by SGD** (e.g., learned-quantiles papers):
  overkill for a one-shot per-dim fit.

## Rollout

- Nightly-only until it lands on a production workload. Consider plugging it
  into `ruvector-ef-ivf-posting` as the posting-list head encoder, where
  codes feed a Hamming/SIMD scan and entropy matters more than reconstruction.
- No public API changes: the crate is standalone and opt-in.

## Benchmarks (real — Apple M4 Max, 2026-12-16)

See `docs/research/nightly/2026-12-16-entropy-balanced-sq/README.md` and
`crates/ruvector-entropy-balanced-sq/examples/bench.rs` for reproducible
numbers. Summary (n=20 000, d=64, 200 queries, k=10, mixed-tail Gaussian):

| L   | bits/dim | EBSQ recall@10 | Uniform recall@10 | Lloyd-Max recall@10 | EBSQ fit (ms) | Lloyd-Max fit (ms) |
|-----|----------|----------------|-------------------|---------------------|---------------|---------------------|
| 4   | 2        | **0.111**      | 0.059             | 0.350               | 18            | 112                 |
| 16  | 4        | 0.345          | 0.509             | **0.724**           | 18            | 118                 |
| 256 | 8        | 0.928          | 0.954             | **0.962**           | 20            | 190                 |

EBSQ code entropy at every L: exactly log₂(L) bits by construction, confirmed
empirically in `tests::ebsq_entropy_is_near_max`.
