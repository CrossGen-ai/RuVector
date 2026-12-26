# ADR-361: Sinkhorn-balanced k-means for IVF partitioning

- **Status**: Proposed (nightly research, PoC accepted)
- **Date**: 2026-12-26
- **Related**: [ADR-359](./ADR-359-e-means-shared-clustering.md), [ADR-360](./ADR-360-e-means-ecosystem-integrations.md)

## Context

The IVF partitioners used today across ruvector (`ruvector-e-means`,
`ruvector-ivf-*`, `ruvector-rairs-ivf`) are all Lloyd-family k-means
variants — hard-argmin assignment followed by a Lloyd centroid update.
Lloyd minimizes the within-cluster sum of squares, but does nothing
about posting-list *size* variance.

Real embedding distributions are skewed. A quick measurement on the
synthetic Zipf-weighted Gaussian-mixture benchmark included with this
PoC: at n = 40 000, k = 256, Lloyd produces posting lists as small as
1 member and as large as 441 (max/mean ≈ 2.82, CV ≈ 0.495). During
search with `nprobe = 16`:

* **p99 scan work** is dominated by whichever large list a query
  touches — 3792 vectors scanned at p99, vs 2318 at the mean.
* **SIMD utilization** drops on short lists (tail fragments) and
  thrashes on long ones.
* **Cross-list parallelism** becomes a straggler problem: the longest
  list blocks the rayon join.

SPANN mitigates this with posting-list spilling (ADR-?? not in tree).
That treats symptoms. We want to remove the *cause*: the imbalance
itself.

## Decision

Introduce a new partitioner, **Sinkhorn-balanced k-means IVF**, as a
first-class IVF partitioner alongside the Lloyd and spherical variants.
Replace the hard-argmin assignment step with an entropy-regularized
optimal transport plan under a *uniform* column marginal (equal
capacity per centroid), solved by log-space Sinkhorn-Knopp scaling,
then rounded to a hard assignment with a capacity-respecting greedy
projection. See the research document for the full derivation and the
measured numbers.

Interface: implement the existing `Partitioner` trait so any IVF index
can pick between Lloyd / spherical / Sinkhorn at construction.

## Consequences

**Positive**

- Posting-list CV drops from 0.495 → 0.008 (62× reduction) on the
  benchmark dataset.
- p99 scan work drops ~34% at identical nprobe.
- Every list is exactly `⌊n/k⌋` or `⌈n/k⌉` — SIMD kernels can assume
  uniform length, eliminating tail handling.
- Capacity invariant is a type-level guarantee, not a runtime
  heuristic; downstream code can rely on it.

**Negative / costs**

- Build time ~15× slower than Lloyd on the current single-threaded
  reference implementation (491 ms → 7651 ms at n = 40 000). This is
  one-time, offline cost; amortizable with mini-batch Sinkhorn
  (future ADR).
- Recall drops ~2.5 pp at fixed nprobe (0.988 → 0.963). Matched by
  raising nprobe by 25%, which is still cheaper on p99 than Lloyd.
- Memory peak during build is O(n · k) for the log-cost matrix — fine
  below ~1M × 1024, needs mini-batching above.
- λ is a new hyperparameter. Default λ = 6 works for σ/sep ratios in
  [0.1, 0.3]; auto-tuning deferred.

## Alternatives considered

1. **Spherical k-means only.** Cheaper, but only marginally more
   balanced (CV 0.452 vs 0.495). Does not address the capacity
   problem.
2. **SPANN-style spilling.** Masks imbalance by duplicating hot
   points across lists. Doubles storage on the hot tail; still has
   worst-case scan bloat.
3. **Post-hoc rebalancing (Hungarian).** Optimal but O(n·k²·log) —
   too slow above n = 10⁵.
4. **Capacity-constrained k-means (Bradley et al.).** Enforces
   capacity but uses LP-style Hungarian rounding every iteration;
   10–50× slower than Sinkhorn at similar balance.
5. **Do nothing.** Keep eating the p99 cost. Rejected — it compounds
   when stacking multiple IVF indexes (e.g. SPANN-of-IVF).

## Scope

In scope:

- The PoC crate `crates/ruvector-sinkhorn-balanced-kmeans-ivf`.
- Benchmark + research doc at
  `docs/research/nightly/2026-12-26-sinkhorn-balanced-kmeans-ivf/`.

Out of scope (deferred to follow-up ADRs):

- Production integration into `ruvector-e-means` and the main IVF
  crates.
- SIMD scan kernels that assume uniform list length.
- Mini-batch Sinkhorn for n > 1M.
- Streaming re-balance on insertion.
- Query-marginal (non-uniform) capacity.
