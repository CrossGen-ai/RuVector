# ADR-361: Butterfly Rotations as O(d log d) Preprocessing for Product Quantization

* **Status.** Proposed (nightly research PoC landed on branch
  `research/nightly/2026-12-08-butterfly-rotation-pq`).
* **Date.** 2026-12-08.
* **Scope.** `crates/ruvector-butterfly-rotation-pq`, with a proposed
  future integration trait consumed by `ruvector-pq-search`,
  `ruvector-ivf-progressive-shortlist`, and related PQ users.

## Context

ruvector already ships three rotation-based preprocessors for scalar
and product quantization: OPQ (`opq-rotation`), fixed Hadamard
(`hadamard-sq`), and a random-rotation ensemble (`rabitq-rotation-
ensemble`). OPQ offers the best reconstruction quality but is O(d²) in
both time and storage, which is prohibitive for d ≥ 1024 embeddings
(e.g. OpenAI `text-embedding-3-large`, Cohere embed-v4). Hadamard is
O(d log d) but is not learned, so it under-performs on anisotropic
distributions.

A gap in the design space: a **learned** rotation at **O(d log d) cost**.
Butterfly networks, used in FFTs and recent Monarch-matrix work (Dao et
al., 2022), fit exactly there — `log₂(d)` passes of disjoint 2×2
Givens rotations with per-node learnable angles produce a dense
orthogonal matrix from O(d log d) parameters.

## Decision

Land a self-contained PoC crate implementing butterfly rotations as a
drop-in preprocessor for PQ, with three `RotationKind`s — Identity (for
A/B baseline), Hadamard (fixed), and Butterfly (seeded random angles).
Benchmark against identity on a synthetic anisotropic workload and
publish the honest result, including failure cases.

Do not integrate into production index crates yet. Treat this as a
primitive that will need:

1. A learned-angle trainer (coordinate descent over the OPQ loss).
2. An automatic enable/disable rule based on per-subspace variance
   skew of the training set.
3. A trait in `ruvector-math` or `ruvector-core` so downstream crates
   can hold `Box<dyn OrthogonalTransform>` instead of concrete matrices.

## Consequences

**Positive.**

* On concentrated-variance workloads the random butterfly recovers
  **2.65× recall@10** (0.278 → 0.736) over plain PQ at the same code
  width, and **+42% recall** over Hadamard (0.517 → 0.736). Learned
  mixing beats fixed mixing even without optimizing the angles.
* Storage drops from O(d²) → O(d log d): d=1024 OPQ needs 4 MiB per
  rotation; butterfly needs 80 KiB.
* Apply cost is sub-microsecond per vector at d ≤ 1024, dominated by
  the PQ k-means step, so rotation is effectively free end-to-end.
* The PoC crate has zero dependencies outside `rand` and builds as a
  detached workspace — no impact on the main workspace build.

**Negative.**

* On data where variance is already spread across PQ subspaces,
  random butterfly **hurts** recall (0.945 → 0.671). The transform is
  not unconditionally safe. A heuristic is required before enabling it.
* Random angles leave quality on the table; the best random seed is
  worse than a fully optimized OPQ matrix. A learned-angle variant is
  needed to close that gap.
* Query-time cost adds `O(d log d)` per query. For single-vector probes
  this is negligible; for very high QPS one would want to amortize or
  fuse the rotation into the distance kernel.
* Pads to the next power of two; non-power-of-two embedding
  dimensions waste codebook capacity on pad dims.

## Alternatives considered

* **Dense OPQ.** Highest recall. Rejected as the primary path because of
  O(d²) training cost and 4 MiB rotation matrix at d=1024.
* **Fixed Walsh–Hadamard.** Zero storage, no training. Rejected as the
  sole option because it beats identity on Concentrated data (0.278 →
  0.517) but leaves substantial headroom (0.517 vs 0.736 for butterfly).
  Keep it as the free-for-everyone fallback.
* **Monarch matrices (block-butterfly, trainable).** More expressive
  than a single butterfly layer but O(d^{1.5}) in apply cost; good
  candidate for a follow-up PR once angle learning lands.
* **Query-side rotation only.** Rotate queries but not database. Breaks
  distance preservation; rejected.

## Follow-ups

* ADR-362 (future): Learned butterfly angles via OPQ coordinate descent.
* ADR-363 (future): `OrthogonalTransform` trait in `ruvector-math` and
  migration of OPQ-like users to it.
* Nightly research: compare on real SIFT1M and Cohere embed-v4
  distributions, not just synthetic.
