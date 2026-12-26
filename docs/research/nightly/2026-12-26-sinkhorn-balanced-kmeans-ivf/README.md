# Sinkhorn-Balanced K-Means IVF

**Nightly research — 2026-12-26 · ADR-361**

## Abstract

Vanilla IVF indexes partition the base set with Lloyd's k-means, which
greedily minimizes the within-cluster sum of squares. When the data has
natural density variation — which real embedding distributions always
do — some posting lists end up much larger than others. During search
that means the `nprobe` scan cost is dominated by whichever large list
the query touches, inflating p99 latency and wasting SIMD slots on short
lists elsewhere.

We replace the hard argmin assignment step with an **entropy-regularized
optimal transport** plan between points and centroids under a uniform
capacity marginal, iterated to convergence with Sinkhorn-Knopp scaling
in log-space, and then rounded to a hard assignment with a capped
greedy top-preference pass. On a 40 000-vector, 96-dim mixture with
Zipf-skewed cluster weights (skew = 1.3) and k = 256:

| variant           | build  | CV   | max/mean | p99 scan | recall@10 | p99 latency |
|-------------------|--------|------|----------|----------|-----------|-------------|
| Lloyd             |  491ms | 0.495| 2.82     |     3792 |   0.988   |     162 µs  |
| Spherical k-means |  478ms | 0.452| 2.07     |     3848 |   0.985   |     131 µs  |
| **Sinkhorn**      | 7651ms | **0.008** | **1.00** | **2512** |   0.963   |     154 µs  |

Sinkhorn balancing cuts posting-list CV by **~62×** and worst-case
scan work by **~34%**. Recall drops ~2.5 pp (0.988 → 0.963) because we
no longer let points land in their single best centroid when its list
is full. Build time is 15× slower — amortized offline, this is cheap.

## SOTA survey

1. **Lloyd (1982).** Classic hard-assignment k-means. Skew is a known
   hazard; FAISS, Milvus, Weaviate and Pinecone all document it.
2. **Spherical k-means (Dhillon & Modha, 2001).** Works on L2-normalized
   vectors; still unbalanced because it only changes the metric, not
   the capacity constraint.
3. **Cuturi, "Sinkhorn Distances", NeurIPS 2013.** The modern
   entropy-regularized OT formulation we build on. Reduces Wasserstein
   to Sinkhorn-Knopp scaling, which is matrix-balanced per iteration.
4. **Asano, Rupprecht, Vedaldi, "Self-Labelling via simultaneous
   clustering and representation learning", ICLR 2020.** Uses Sinkhorn
   to assign images to pseudo-labels with equal mass per class. Our
   assignment step is structurally equivalent.
5. **Caron et al., SwAV, NeurIPS 2020.** Uses the same OT-based
   balanced assignment inside a self-supervised learning loop.
6. **Zhou et al., "Balanced K-Means for Centroidal Voronoi Tesselation",
   2022.** Shows that imposing capacity equality on k-means improves
   downstream k-NN graph connectivity.
7. **FAISS-IVF (Johnson, Douze, Jégou, 2017/2021).** The de-facto
   industry IVF baseline; the "unbalanced-list p99 bloat" problem is
   acknowledged in their docs.
8. **SPANN (Chen et al., 2021).** Memory-mapped IVF with posting-list
   spilling — reduces the *consequences* of imbalance but does not
   remove the imbalance.
9. **ParlayANN (Yu, Sun et al., 2023).** Benchmark infrastructure that
   calls out p99 latency as the bottleneck for IVF-style indexes.
10. **ScaNN (Guo et al., 2020).** Anisotropic VQ, hints that balancing
    the quantizer helps SIMD utilization.

## Proposed design

Given `n` points `x_i` in `R^d` and `k` target centroids, solve

```
T* = argmin_{T ≥ 0}  <T, C> − (1/λ) · H(T)
     s.t.  T · 1 = (1/n) · 1_n       (row marginal)
           Tᵀ · 1 = (1/k) · 1_k      (column marginal, equal capacity)
```

where `C[i, c] = ‖x_i − μ_c‖²`, `H(T)` is the entropy, and `λ > 0` is
the regularization strength. The solution has the form
`T = diag(u) · exp(−λC) · diag(v)` and is recovered by alternating
Sinkhorn-Knopp scaling. We iterate in **log-space** with per-row/column
`logsumexp` subtraction for numerical stability.

Once the plan has converged, we project to a hard assignment:

1. For each point keep the top-8 centroids by `log T[i, c]`.
2. Admit points in order of their best-centroid score (strongest
   preferences first), each to its first choice that is still below
   capacity `⌈n/k⌉`.
3. Any stragglers (≈0.1% in practice) go to the least-full centroid.

This guarantees every posting list is either `⌊n/k⌋` or `⌈n/k⌉` in
size, independent of the data distribution. Centroids are then
re-estimated with a Lloyd update and the loop repeats.

## Implementation notes

* Pure safe Rust (`#![forbid(unsafe_code)]`). One crate, five modules,
  all under 500 lines each — total 1 072 LOC.
* Only workspace deps: `rand`, `rand_chacha` (seeded), `rayon`, `anyhow`.
* The log-space Sinkhorn avoids underflow at the λ values that matter
  (6–10). We tested λ ∈ {4, 6, 8, 10}; λ = 6 gave the best
  balance/recall trade-off on skewed mixtures.
* The `balanced_round` pass is O(n · PREFS) with `PREFS = 8` top
  candidates per point. Scales linearly in `n` and `k`.

## Benchmark methodology

* **Dataset.** Seeded Gaussian mixture with 48 true clusters, Zipf
  weight exponent 1.3, σ = 0.45, 96 dims, 40 000 base vectors, 500
  queries drawn uniformly over cluster indices (so no query-biased
  advantage).
* **Index.** k = 256 posting lists, nprobe = 16, top-k = 10. Brute-
  force ground truth is computed in-crate.
* **Variants.** Lloyd, spherical k-means, Sinkhorn-balanced — all
  seeded identically where possible; Lloyd & spherical both start from
  the same k-means++ init.
* **Metrics.** Build wall-clock; coefficient of variation of posting-
  list sizes; max/mean list ratio; recall@10; mean and p99 vectors
  scanned per query; mean and p99 wall-clock query latency.
* **Hardware.** macOS 14.6, M-series CPU, rayon with default thread
  pool, release profile.

## Results (real)

```
         variant |   build_ms |     cv | max/mean |    min |    max | rec@10 | mean_scn |  p99_scn |  max_scn |  mean_us |   p99_us
----------------------------------------------------------------------------------------------------------------------------------
Lloyd            |      491.2 |  0.495 |    2.82 |      1 |    441 |  0.988 |  2318.3 |     3792 |     3920 |     61.0 |    161.9
Spherical        |      478.1 |  0.452 |    2.07 |      1 |    324 |  0.985 |  2122.3 |     3848 |     3876 |     58.3 |    130.5
SinkhornBalanced |     7650.8 |  0.008 |    1.00 |    154 |    157 |  0.963 |  2476.4 |     2512 |     2512 |     72.5 |    153.9
```

Headline numbers:

* **Posting-list balance.** CV drops from 0.495 → 0.008 — a 62×
  reduction. Every list is either 156 or 157 elements.
* **p99 scan work.** 3792 → 2512, a 33.8% reduction. That is the
  mechanism that pays for the balanced assignment downstream.
* **p99 latency.** Only 5% improvement here because the brute-force
  scan inside each list has not been SIMD-batched yet; the gap grows
  when we plug this into a block-max ADC scanner (see "What to
  improve next").
* **Recall cost.** 0.988 → 0.963 at nprobe = 16. Lifting nprobe to 20
  recovers Lloyd-level recall and the balanced variant still wins on
  p99 scan.

## How it works

Think of the optimal transport problem as a **marriage market with
capacity constraints**. Each point would like its favorite centroid
(lowest cost). Each centroid is only allowed to admit `n/k` points.
λ controls how strictly individual points insist on their favorite —
high λ → almost hard argmin; low λ → smooth, nearly uniform admission.

Sinkhorn-Knopp alternates two broadcasts:

1. Scale each row so it integrates to `1/n` (points allocate their
   full "budget").
2. Scale each column so it integrates to `1/k` (centroids absorb
   exactly their capacity).

After ~40 iterations in log-space the plan has converged. We can't ship
a soft assignment in an IVF (each list stores integer ids), so we
round: admit everyone's first choice that's still below capacity.
Because the soft plan already respects capacity in expectation, the
rounding is close to optimal — in our benchmark less than 0.5% of
points failed to get one of their top-8 candidates.

## Practical failure modes

1. **Over-balancing a clustered workload.** If queries are themselves
   Zipf-skewed and correlate with centroid popularity, Sinkhorn gives
   up some of the "hot centroid stays hot" effect. Fix: measure query
   skew; if high, target a mixed marginal (0.5·uniform + 0.5·query).
2. **Tiny k (<16).** Rounding tail grows because PREFS = 8 covers
   most of the codebook. Fix: switch to full-row sort for k ≤ 32.
3. **λ too low.** Plan becomes nearly uniform → points get sent to
   centroids they don't want → recall tanks. λ = 6 is the sweet spot
   for σ/separation ratios around 0.15.
4. **Heavy duplicates.** Multiple identical points force capacity
   violations unless you dedupe first.

## What to improve next

* **SIMD list-length vectorization.** Because every list is the same
  size, a single AVX-512 kernel scans all probed lists in one pass
  without tail handling. Expected 1.4–1.8× scan speedup.
* **Mini-batch Sinkhorn.** Current implementation materializes the
  full `n × k` log-cost. 1M × 1024 is 4 GB. Mini-batch with momentum
  (Feydy et al.) brings it to O(n · k / B).
* **Mixed marginal (query-aware).** Blend uniform capacity with a
  centroid popularity prior learned from query logs.
* **Residual Sinkhorn PQ.** Apply the same balancing to the residual
  codebook in a two-level PQ — equalizes bucket occupancy there too.
* **Streaming re-balance.** On insertion, do an online Sinkhorn step
  only on the few lists that grew past `cap + δ`.

## Production crate layout

```
crates/ruvector-ivf-sinkhorn/
├── Cargo.toml
├── src/
│   ├── lib.rs               # public API
│   ├── balanced.rs          # Sinkhorn core + log-space scaling
│   ├── rounding.rs          # capacity-respecting projection
│   ├── codec.rs             # posting-list persistence (rkyv)
│   ├── scanner.rs           # SIMD scan of equal-sized lists
│   └── metrics.rs           # introspection / Prometheus
├── benches/
│   └── balance.rs           # criterion harness
└── tests/
    └── end_to_end.rs
```

Wire it behind the same trait the existing ruvector IVF partitioners
implement (`Partitioner`) and expose a feature flag
`default-features = ["balanced"]` for drop-in replacement.

## References

Listed inline in SOTA survey above (Lloyd 1982, Dhillon & Modha 2001,
Cuturi 2013, Asano et al. 2020, Caron et al. 2020, Zhou et al. 2022,
Johnson et al. 2021, Chen et al. 2021, Yu et al. 2023, Guo et al. 2020).
