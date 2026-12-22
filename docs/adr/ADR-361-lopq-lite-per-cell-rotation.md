# ADR-361: LOPQ-lite — Per-Cell Dimension Permutation with a Shared PQ Codebook

- **Status:** Accepted (research-tier, nightly 2026-12-22)
- **Date:** 2026-12-22
- **Supersedes:** none
- **Related:** ADR notes on OPQ rotation, Butterfly PQ (see
  `docs/research/nightly/2026-09-22-opq-rotation`,
  `docs/research/nightly/2026-12-08-butterfly-rotation-pq`).

## Context

Our IVF+PQ path (ruvector-pq-search, ruvector-pq-fastscan-lut16) uses a
single global PQ codebook with no rotation. Recall-per-byte is bounded by
the PQ quantization error, which depends on variance alignment across the
`M` subspaces.

Global OPQ (one rotation learned from all residuals) provides modest
recall gains but cannot adapt to cluster-specific anisotropy. Full LOPQ
(per-cell rotation **and** per-cell codebook) recovers most of the gap
but costs `K × M × ks × D/M × 4 ≈ 8 MiB` of codebooks for even moderate
`K=1024`, which we have treated as too expensive for the shortlist stage
of a large-scale index.

We needed a middle point: adapt per cell, but amortize the codebook.

## Decision

Add a new research crate `crates/ruvector-lopq-lite/` that implements an
IVF+PQ index with four interchangeable variants exposed through an
`IndexVariant` enum:

1. **`Baseline`** — global PQ, no rotation.
2. **`OpqNpGlobal`** — one global variance-balanced dimension permutation.
3. **`LopqLitePermute`** — **per-cell** variance-balanced dimension
   permutation, shared global PQ codebook. Extra state per cell: `D` bytes.
4. **`LopqLiteJacobi`** — per-cell full PCA rotation via Jacobi
   eigendecomposition, shared global PQ codebook. Extra state per cell:
   `D² × 4` bytes.

The default production recommendation is `LopqLitePermute`, which adds
only `K × D` bytes to the index and preserves ADC search cost to within
measurement noise.

## Consequences

### Positive

- At the benchmark point (`n=50 k, d=64, K=128, M=8, ks=256, nprobe=4`),
  Permute lifts recall@10 from **0.400 → 0.503** (+25.8 pp) with
  **+16 KiB total** index state.
- Jacobi variant goes to **0.521** at 2 MiB extra state, giving a
  recall/memory lever for workloads that prefer tighter top-10.
- Search latency is unchanged versus baseline (±1 µs/query).
- Variant enum lets callers A/B test without code forks.

### Negative / costs

- Jacobi variant adds `O(K · D² · sweeps)` build cost. For
  `D=1024, K=1024` that is `~2 B ops`; use Permute in that regime.
- Codebook is still trained from pooled transformed residuals; cells
  with pathologically skewed residual distributions lose ~2 pp vs full
  LOPQ. This is a deliberate trade-off.
- Empty / tiny cells fall back to identity permutation. Requires at
  least `M` residuals per cell for a sensible variance estimate.

### Not addressed here

- FastScan-style AVX2/NEON ADC (future work; roughly 4× speedup).
- Integration into `ruvector-core` as a drop-in `IndexIvfPQ`
  replacement. The current crate is self-contained for research
  purposes.

## Alternatives considered

- **Full LOPQ.** +2 pp over Permute, but 17× more memory. Rejected for
  the common case; worth revisiting for `K ≤ 64` workloads.
- **Butterfly rotation per cell.** Would match Jacobi state at `D log D`
  but needs sign-learning per cell. Deferred (listed in roadmap).
- **ScaNN AH loss globally.** Addresses dot-product MSE but does not
  tackle per-cell anisotropy. Composable with LOPQ-lite; not mutually
  exclusive.
- **OPQ-NP-Global only.** Tested (variant `OpqNpGlobal`), gives +0.3 pp
  on our data vs baseline. Confirms that the win here is really per-cell
  adaptation, not permutation per se.

## Verification

- `cargo build --release -p ruvector-lopq-lite` succeeds.
- `cargo test -p ruvector-lopq-lite` passes 3/3 tests, including a
  regression test that `LopqLitePermute` does not lose to `Baseline` on
  clustered data.
- `cargo bench -p ruvector-lopq-lite --bench lopq_vs_baselines` emits the
  numbers reproduced in the research document.

## References

See `docs/research/nightly/2026-12-22-lopq-lite-per-cell-rotation/README.md`.
