# ADR-361: Rotation-Ensemble Multi-Probe IVF (RE-MP-IVF)

**Status:** Proposed (research PoC landed on branch `research/nightly/2026-12-24-rotation-ensemble-multiprobe-ivf`)
**Date:** 2026-12-24
**Deciders:** nightly research agent
**Related:** [ADR-359 e-means-shared-clustering](ADR-359-e-means-shared-clustering.md), ruvector-pivot-tri-ivf, ruvector-sh-ivf, ADSampling PoC

## Context

RuVector’s IVF probe layer uses deterministic top-K centroid selection
(`TopKProbe`). On workloads where queries land near Voronoi boundaries,
the correct owner centroid is often rank 2, 3, or 4 in the L2 ordering,
forcing `nprobe` to grow to compensate. The nightly backlog has
explored complementary ideas: posting-list spilling (SOAR,
`ruvector-soar-orthogonal-spill-ivf`), posting-list-side randomization
(`ruvector-batched-ivf-shared-posting`), cheaper centroid distance
sketches (`ruvector-fastjl-sparse-projection`), and learned recall
shortlists (`ruvector-conformal-ivf-shortlist`). What has **not** been
explored is **query-time ensemble diversity** at the centroid-ranking
stage: use multiple random linear views of the same query, each of
which may order the near-boundary centroids differently, and probe the
union.

## Decision

Introduce **Rotation-Ensemble Multi-Probe IVF (RE-MP-IVF)** as a
first-class probe strategy under a `MultiProbeStrategy` trait. The
implementation:

1. Pre-computes K `HadamardSketch`es at index-build time and caches
   their action on the centroid set (`K · nlist · m` floats).
2. At query time, sketches the query K times, ranks centroids in each
   sketch space (m-dim L2, cheaper than d-dim), and probes the union
   of top-p per sketch.
3. Composes with the existing IVF posting-list scan unchanged.

Sketches are O(d log d)-cost FJLT compositions (`D · H · P`) with a
truncation to `m < d`. Full-width `m = next_pow2(d)` gives an exact
isometry; truncation gives an unbiased distance estimator with
variance proportional to `1/m`.

The PoC ships in `crates/ruvector-rotation-ensemble-multiprobe-ivf/`
as a standalone crate (its own `[workspace]`) so workspace builds are
unaffected. Promotion to a workspace member and integration into
`ruvector-core`’s IVF probe layer is tracked separately.

## Consequences

### Benefits (measured)

* **+28 % recall at probe budget 1** on a Gaussian-mixture synthetic
  (N=20 k, d=128, nlist=128): 0.536 vs 0.419 for TopK(1).
* **~55–57 % query latency reduction** at target 8–16 probes for
  1–3 points of recall loss (see Results in the research doc).
* **25 % centroid-ranking compute reduction** by construction
  (`K · m = 96 < d = 128`), independent of recall numbers.
* Clean orthogonality: RE-MP touches only the probe stage. Any PQ, SQ,
  RaBitQ, or shortlist strategy composes unchanged.

### Costs (measured)

* **Union inflation:** for K independent sketches the union size is
  typically 1.5–1.8 × K · p / K, enlarging posting-list scan work.
* **No high-budget win.** At `nprobe ≥ 32` TopK saturates recall and
  RE-MP is strictly slower (921 µs vs 662 µs on the bench).
* **Memory for sketched centroids:** `K · nlist · m · 4 bytes` — 768 MB
  for a billion-centroid-ish deployment at `K=6, m=32`.

### Risks

* The honest finding on well-conditioned data is that RE-MP is a
  budget-constrained booster, **not** a universal Pareto improvement.
  Promotion to default should be gated by per-workload A/B eval on a
  real corpus (SIFT1M, LAION-5B, user telemetry), not accepted on
  synthetic results.
* Random-sketch non-determinism breaks bit-exact recall guarantees
  some downstream consumers rely on. Seeded sketches at index time
  mitigate but do not eliminate this.

## Alternatives

* **SOAR (assignment-time spill)** — orthogonal to RE-MP; could be
  composed (each vector in K cells, each query ensemble-probes). Deferred.
* **Learned multi-probe (BLISS)** — supervised; needs a training
  pipeline. Deferred; RE-MP is a zero-training baseline for comparison.
* **Pure Gaussian jitter** — already shipped as `GaussianJitterProbe`.
  The bench shows it lifts recall less than RE-MP at the same cost
  (budget 1: 0.454 vs 0.536) because the perturbation is unstructured.
* **Larger nprobe** — the trivial baseline. For latency-constrained
  workloads it is not available; RE-MP exists precisely for that
  regime.

## Follow-ups

1. **Reciprocal-Rank Fusion** over the K ranked lists.
2. **Hybrid floor**: always include TopK(1), fill the budget with
   ensemble.
3. **SIMD Walsh–Hadamard** for sketch cost (NEON/AVX2 f32x8).
4. **Real-corpus eval** on a SIFT1M-equivalent, replacing the Gaussian
   synthetic in the bench harness.
5. **Workspace promotion** and integration into `ruvector-core`’s
   `IvfProbeStrategy` enum behind a `rotation-ensemble` feature flag.
