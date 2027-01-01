# ADR-361: Anisotropic Bounding Ellipsoids for IVF Cell Pruning

**Status**: Proposed
**Date**: 2027-01-01
**Authors**: RuVector Nightly Research
**Deciders**: Architecture Review Board
**Related**: ADR following `ruvector-ivf-ball-pruning` (2026-10-14).

## Version History

| Version | Date       | Author  | Changes                    |
|---------|------------|---------|----------------------------|
| 0.1     | 2027-01-01 | nightly | Initial proposal + PoC.    |

---

## Context

`ruvector-ivf-ball-pruning` attaches one scalar `R_max` (max within-cell
residual norm) to each IVF cell and uses the spherical lower bound
`max(0, ||q − c|| − R_max)` to skip whole posting lists.  Empirically on
learned-embedding workloads many cells are strongly anisotropic — the
within-cell covariance's top eigenvalue dominates the trailing ones — and
the spherical bound throws away that structure.  On the synthetic
anisotropic Gaussian mixture in the PoC, spherical pruning only eliminates
7.6 % of probed cells at nprobe=16 even though recall is already 0.996,
leaving most posting lists to be fully scanned despite being provably
far away from the query.

No existing ruvector crate implements a per-cell anisotropic bound.
No open-source vector database we surveyed (Milvus, Qdrant, Weaviate,
LanceDB, FAISS) does either.  There is a clear unexploited
straightforward extension here.

## Decision

Add an `EllipsoidBound` cell-bound model:

* Per cell, fit a rank-`r` Mahalanobis ellipsoid to the within-cell
  residuals via deflated power iteration.  Store `r` orthonormal axes,
  `r` semi-axis lengths, and one scalar bounding the orthogonal residual.
* At search time, compute the anisotropic lower bound and prune the cell
  if it exceeds the current k-th best distance.  Compose with the
  existing spherical bound by taking `max(spherical, ellipsoid)` so the
  new bound can only prune *more*, never less.
* Ship as a standalone nightly crate
  `crates/ruvector-ellipsoid-ivf-prune` with a `CellBound` trait, both
  bound implementations, deterministic data fixtures, unit tests that
  verify recall equivalence, a bench binary, and an end-to-end
  benchmark example.

The PoC reports:

* **Identical recall** to spherical at every nprobe (brute-force ground
  truth verified).
* **Up to 2.7× more cells pruned** than spherical at nprobe=16.
* **Up to 6.7 % fewer full distance computations** per query.
* **Wall-clock speedup 1.03–1.05×** at nprobe≥8 with rank=8.
* **~520 bytes per cell** extra storage for rank=8 in dim=64.

## Consequences

### Positive

* Strictly-better pruning at equal recall — by construction, never
  prunes fewer cells than today's spherical bound.
* Opens a clean path to integrate into every IVF-family crate in the
  workspace (`ivf-progressive-shortlist`, `conformal-ivf-shortlist`,
  `blockmax-ivf`, …) via a shared `CellBound` trait.
* Zero new Cargo dependencies.  The PoC builds with only the standard
  library.
* Straightforward SIMD follow-up: the bound's hot path is `r × dim`
  dot products per probed cell.

### Negative

* Storage overhead per cell grows as `rank × dim × 4` bytes.  For dim=128
  and rank=8 that's ~4 KB per cell; at nlist=65 536 that's 256 MB of
  index-side metadata.  Mitigation: make rank a per-cell choice from an
  eigenvalue-gap criterion, and/or quantise the axes (8-bit per
  coefficient, trading tightness for size).
* Build-time cost scales with `rank × iters × n_cell × dim`.  For large
  cells and high rank the PCA fit can dominate k-means.  Mitigation:
  randomised SVD (Halko-Martinsson) would cut build time at a small
  tightness hit.
* Wall-clock gain is regime-dependent: at low nprobe (small number of
  probed cells and therefore few potential prunes) the ellipsoid bound
  can be slightly slower than spherical because its per-cell evaluation
  costs more than the distance computations it would have saved.

### Neutral

* Behavioural contract is identical to spherical: every ellipsoid
  variant is a drop-in replacement with no recall effect.  Downstream
  code needs no changes other than selecting a bound model.

## Alternatives Considered

1. **Full-rank Mahalanobis covariance per cell** — exact but costs
   `O(dim²)` bytes per cell and `O(dim²)` per bound evaluation.
   Prohibitive above dim≈32.

2. **ScaNN-style anisotropic quantisation** — operates at the *point*
   level (per-vector anisotropic reconstruction loss), not the *cell*
   level.  Orthogonal to this work; the two could compose.

3. **Residual LSH sketches per cell** — cheaper storage, but sketches
   give probabilistic bounds (need a slack for correctness), so recall
   would dip.  Our ellipsoid is deterministic and recall-preserving.

4. **Do nothing; rely on HNSW instead** — HNSW is already the default
   for several ruvector flavours.  But IVF-based crates are actively
   used for disk-resident and PQ-fused indexes where HNSW is a poor
   fit.  Those crates need this improvement; HNSW doesn't.
