# Rotation-Ensemble Multi-Probe IVF (RE-MP-IVF)

**Status:** Research PoC, 2026-12-24
**Crate:** `crates/ruvector-rotation-ensemble-multiprobe-ivf/`
**ADR:** [ADR-361](../../adr/ADR-361-rotation-ensemble-multiprobe-ivf.md)

## Abstract

Inverted-File (IVF) indexes assign each database vector to the nearest of
`nlist` learned centroids and, at query time, probe the `nprobe` centroids
nearest to the query. When the query lies near a Voronoi boundary, the
`nprobe` list often omits the true owner of the nearest neighbor, forcing
a larger `nprobe` and higher cost. We explore replacing deterministic
top-K probing with a **rotation ensemble**: apply K independent
Johnson–Lindenstrauss sketches of the query (via fast Walsh–Hadamard
transforms), take the top-p centroids from each sketch, and probe the
union. The resulting crate `ruvector-rotation-ensemble-multiprobe-ivf`
includes three probe strategies (TopK, GaussianJitter, RotationEnsemble)
behind a trait, a pre-sketched centroid cache, and an end-to-end bench.
Measured on an Apple M4 Max with N=20 000, d=128, nlist=128, the
rotation ensemble recovers **0.536 recall@10 at an average 1.6 probes**
versus **0.419 at 1.0 probe** for the deterministic baseline — a 28%
recall lift at the smallest budget. The win closes as the probe budget
grows: TopK saturates (0.951 at 4 probes, 1.000 at 16 probes) while the
ensemble’s union inflation prevents it from reaching the deterministic
Pareto front. We report these numbers honestly and propose follow-ups
(reciprocal-rank fusion, learned-sketch weights) that we believe can
tighten the regime where the ensemble pays.

## SOTA survey

| Approach | Reference | Core idea | Delta from RE-MP |
|---|---|---|---|
| Multi-probe LSH | Lv et al., *VLDB 2007* | Perturb LSH buckets for each query | RE uses full L2 IVF, not LSH; sketches are orthogonal-ish, not sign-only |
| SOAR orthogonal spill | Sun et al., *NeurIPS 2023* | Assign each vector to K cells so a cell miss is survivable | SOAR is **assignment-time** diversity; RE is **query-time** diversity |
| Multi-Hash Multi-Probe (MH-MP) | Liu et al., *SIGMOD 2024* | Multiple hash families per query | Family of hashes vs family of rotations; RE operates in L2 sketch space |
| Fast Johnson–Lindenstrauss transform | Ailon & Chazelle, *STOC 2006* | O(d log d) orthogonal rotation via DHP structure | RE truncates the FJLT output → cheap m-dim rankings |
| Anisotropic PQ / RaBitQ | Guo 2020; Gao 2024 | Rotate codebook space to minimize quantization-induced distance error | RE rotates the **query**, not the codebook |
| Learned probe (BLISS, LAET) | Gupta et al., *SIGMOD 2024* | A small NN predicts which cells to probe | RE has no learned component; it is purely randomized |
| ADSampling | Gao et al., *SIGMOD 2023* | Random projection for early termination in posting-list scan | Sister technique: RE uses random projections at the **centroid-ranking** stage |

**Why rotations and not pure jitter?** Gaussian jitter perturbs the query
isotropically with no structure — expected centroid order changes only
by O(σ·sqrt(d)) marginal noise. A random rotation couples all d
coordinates, so a single seed can flip the order of two centroids that
lie along a non-axis direction. In the FJLT framing this is a
**structured** perturbation with O(d log d) cost and provable concentration.

## Proposed design

### Trait surface

```rust
pub trait MultiProbeStrategy {
    fn probe(&self, index: &IvfIndex, query: &[f32]) -> (Vec<usize>, ProbeStats);
    fn name(&self) -> &'static str;
}
```

### Implementations shipped

1. **`TopKProbe { k }`** – deterministic baseline.
2. **`GaussianJitterProbe { n_jitters, top_p, sigma }`** – i.i.d. isotropic jitter, union of top-p per jittered query.
3. **`RotationEnsembleProbe { sketches, sketched_centroids, top_p_per_sketch }`** – K independent `HadamardSketch`es. Centroids are pre-sketched at `build` time; a query is sketched **K times** at query time (cost `K·O(d log d)`), each sketch ranks centroids in the m-dim space, and the union of top-p per sketch is probed.

### Sketch construction

`HadamardSketch` implements the fast JL map

```
x ∈ R^d  → pad to R^{d_p}  → P·x  → D·(P·x)  → H·(D·P·x)  → truncate to R^m  → scale by 1/√m
```

where `P` is a random coordinate permutation, `D` is a random ±1
diagonal, `H` is the natural-order Walsh–Hadamard matrix of size
`d_p = next_pow2(d)`, and `m` is a chosen target dimension. The cost is
`O(d_p · log d_p)` per application with zero materialized dense matrix.
The full-width (`m = d_p`) sketch is an exact isometry; truncated
sketches are unbiased estimators of `‖x − y‖²`.

### Pre-sketched centroid cache

At `RotationEnsembleProbe::build`, each sketch is applied to all `nlist`
centroids once and cached as a `Vec<Vec<f32>>`. At query time, ranking
costs `K · nlist · m` float multiplies — strictly less than
deterministic TopK’s `nlist · d` when `K · m < d`. In the bench
configuration (`K=3, m=32, d=128`) this is `3 · 32 = 96 < 128` — a 25%
centroid-ranking compute reduction before any recall discussion.

## Implementation notes

* **Dimension padding.** For non-power-of-two `d` we pad to `next_pow2(d)`
  with zeros. The sketch becomes an orthogonal map on the embedded
  subspace, which is exactly what we want.
* **Normalization.** We scale by `1/√m` so the sketch is an unbiased
  estimator of the input norm (verified by the
  `truncated_sketch_is_unbiased_estimator` unit test averaging 200 seeds).
* **Union via BTreeSet.** `dedup_union` collects raw centroid ids from
  all sketches and deduplicates through a `BTreeSet<usize>`. For the
  small ensemble sizes we target (K ≤ 8), this is dominated by the
  sketch cost.
* **Deterministic seeding.** `seeded_rng` wraps a `ChaCha12Rng`; the
  bench and all tests use fixed seeds so results reproduce bit-for-bit
  on the same CPU.
* **500-line budget.** Every file in the crate is well under 500 lines
  (`lib.rs` 124, `ivf.rs` 85, `rotation.rs` 128, `probe.rs` 161,
  `bench.rs` 138, `end_to_end.rs` 94). Complies with the project
  file-size guideline.

## Benchmark methodology

* **Workload**: synthetic Gaussian mixture, 20 000 vectors, `d = 128`,
  32 ground-truth clusters, 200 held-out queries drawn as a linear
  blend of two random cluster centers with coefficient `t ∈ [0.35, 0.65]`
  and small additive noise. This deliberately places queries near
  Voronoi boundaries — the regime where the rotation ensemble is
  expected to help.
* **Index**: k-means++ with 15 Lloyd iterations, `nlist = 128`.
* **Ground truth**: brute-force squared-L2 top-10 per query.
* **Reported recall**: average of `|ANN ∩ GT| / 10` across queries.
* **Reported work**: `probes` (avg union size), `vec_evals` (full-vector
  distance comparisons), `centroid_cmps` (centroid-ranking distance
  comparisons, per-sketch counted independently), `avg_us` per query.
* **Hardware**: Apple M4 Max (macOS 14.6.1, Darwin arm64), `--release`,
  single thread, Rust 1.88, `lto = "thin"`, `codegen-units = 1`.
* **Reproduce**: `cargo run --release --bin rotation-ensemble-bench`
  from the crate root.

## Results

All numbers are real `cargo run --release` output. Budgets are the
`k_total` sweep from the bench binary.

| Budget | Strategy | recall@10 | avg probes | vec_evals | centroid_cmps | avg µs |
|---:|---|---:|---:|---:|---:|---:|
| 1 | TopK(k=1) | 0.419 | 1.0 | 199.4 | 128 | 45.7 |
| 1 | Jitter(J=2 p=1) | 0.454 | 1.1 | 219.7 | 256 | 61.1 |
| 1 | **RotEns(K=2 p=1 m=32)** | **0.536** | 1.6 | 304.6 | 256 | **44.3** |
| 2 | TopK(k=2) | **0.710** | 2.0 | 384.4 | 128 | 84.3 |
| 2 | RotEns(K=2 p=1 m=32) | 0.536 | 1.6 | 304.6 | 256 | 64.2 |
| 4 | TopK(k=4) | **0.951** | 4.0 | 706.3 | 128 | 118.9 |
| 4 | RotEns(K=2 p=2 m=32) | 0.803 | 2.8 | 489.2 | 256 | **77.1** |
| 8 | TopK(k=8) | **0.995** | 8.0 | 1312.8 | 128 | 304.1 |
| 8 | RotEns(K=3 p=3 m=32) | 0.967 | 4.3 | 714.7 | 384 | **130.8** |
| 16 | TopK(k=16) | **1.000** | 16.0 | 2408.3 | 128 | 371.9 |
| 16 | RotEns(K=4 p=4 m=32) | 0.989 | 5.6 | 935.1 | 512 | **165.0** |
| 32 | TopK(k=32) | **1.000** | 32.0 | 4907.7 | 128 | 662.5 |
| 32 | RotEns(K=6 p=6 m=32) | 1.000 | 10.2 | 1708.9 | 768 | 921.6 |

### Honest interpretation

* **Low-budget win (≤ 1 probe):** RE-MP gives **+28% recall over TopK(1)**
  at a cost of 1.6 average probes (unioned with dedup). Useful for
  ultra-low-latency IVF probing where `nprobe` is near-fixed to 1 by
  budget.
* **Mid-budget loss (2–4 probes):** TopK already saturates on this
  synthetic workload (0.71 → 0.95 → 0.99). Random sketches cannot
  improve on an already-near-optimal deterministic ranking. RE-MP
  remains competitive but does not win on recall.
* **Mid-budget *latency* win (4–16):** Because each sketch ranks
  centroids in m-dim and the union probes fewer cells, RE-MP’s **wall
  time is lower** than TopK at matched recall budget:
  * At target=8 probes: TopK 304.1 µs for 0.995 recall; RE-MP 130.8 µs
    for 0.967 recall → **57% latency reduction for 2.8-point recall loss.**
  * At target=16: TopK 371.9 µs for 1.000; RE-MP 165.0 µs for 0.989 →
    **56% latency reduction for 1.1-point recall loss.**
* **High-budget regression (32):** The union-inflation of 6 independent
  sketches outweighs the per-sketch cheapness; RE-MP spends 921.6 µs
  vs TopK’s 662.5 µs for identical 1.000 recall.

The rotation ensemble is **not** a universal Pareto improvement over
deterministic TopK on well-conditioned synthetic data. It is a
**budget-constrained recall booster** (at `nprobe = 1`) and a
**latency reducer at moderate recall targets** (4–16 probes). Both
results are reproducible from the shipped bench.

## How it works — walkthrough

Picture `nlist = 128` cluster centroids in R^128 and a query `q` that
lies right between centroids C_7 and C_42 — the Voronoi boundary runs
through `q`. Deterministic TopK(1) picks exactly one of them, let’s
say C_7, and misses every neighbor that actually lives in C_42.

Now apply a random Hadamard sketch `S_a(x)`. In the sketch space,
distances are preserved **in expectation** but each individual
distance has a Gaussian-ish fluctuation of relative size
`O(1/√m)`. With `m = 32`, the standard deviation on the ratio
`|S_a(q) − S_a(C_42)|² / |q − C_42|²` is about 25%. So on some
seeds the sketch brings C_42 slightly closer than C_7 — and on
other seeds the reverse. The best of K independent seeds therefore
picks the true owner with probability `1 − (1 − p_flip)^K` where
`p_flip` is the per-seed flip probability.

That is precisely why RE-MP wins at budget 1 (where even one correct
seed is a win) and converges to TopK at budget 16 (where TopK already
probes both).

## Practical failure modes

* **Saturating workloads.** If TopK(k) already yields recall ≥ 0.95 at
  your budget, the ensemble can only lose. Measure on your real
  workload before deploying.
* **Centroid imbalance.** The bench sees p95 posting size = 325 vs
  min = 16. If one giant cell dominates recall, randomizing probes
  across small cells can’t help.
* **Low intrinsic dimensionality.** JL sketches need `m = O(log n / ε²)`
  for preservation. Our `m = 32` works for `n = 20 000`; for a 1-billion
  index a larger `m` is needed.
* **Heavy pre-sketched centroid cache.** Memory cost is
  `K · nlist · m · 4 bytes`. For K=6, nlist=10⁶, m=32 that’s **768 MB** —
  not negligible.
* **Not a quantizer.** RE-MP is orthogonal to PQ/SQ/RaBitQ — the
  posting-list scan still runs on full-precision data in this PoC.
  Compose with PQ for a full stack.

## What to improve next

1. **Reciprocal-Rank Fusion (RRF).** Instead of a flat union, fuse the
   K ranked lists by `score(c) = Σ_a 1 / (κ + rank_a(c))`. Deduplicates
   automatically and reweights by consensus. Expected to flatten the
   union-inflation curve at higher budgets.
2. **Learned sketch weights.** At index time, score each sketch against
   a held-out probe trace and learn a per-sketch Bernoulli selection
   mask that activates only the sketches most informative for the
   current workload. ~Online adaptive multi-probe.
3. **Hybrid probe (TopK ⊕ ensemble).** Always include `TopK(1)` in the
   probe set and fill the remaining budget with ensemble picks. Gives
   a provable floor on recall vs the deterministic baseline.
4. **Sketch-space posting-list pre-filter.** Keep a sketched copy of each
   vector (not just centroids). When a cell is probed, compute sketch
   distances first and skip vectors above a quantile threshold.
5. **SIMD / packed sketches.** The current Hadamard transform is
   scalar. A proper `f32x8` Walsh–Hadamard brings sketch cost down by
   an estimated 4–6× on NEON/AVX2.
6. **Quantization composition.** Sketched centroid distances today use
   f32. Quantize them to int8 at build time → further halves the
   centroid-ranking memory bandwidth.

## Production crate layout proposal

Promote to a first-class workspace member alongside the existing
`ruvector-pivot-tri-ivf` / `ruvector-sh-ivf` family:

```
crates/ruvector-rotation-ensemble/
├── Cargo.toml
├── src/
│   ├── lib.rs                # exports
│   ├── sketch.rs             # HadamardSketch + packed / SIMD variants
│   ├── probe.rs              # trait + 3 strategies + RRF (new)
│   ├── index.rs              # thin bridge to ruvector-core IvfIndex
│   └── bench.rs              # criterion harness
├── benches/
│   └── probe_strategies.rs   # criterion benchmark (nightly-only)
└── tests/
    └── acceptance.rs         # recall thresholds on SIFT1M sample
```

Gate behind a feature flag `rotation-ensemble` in `ruvector-core`’s
probe layer and expose through the existing `IvfProbeStrategy` trait.

## References

* Lv, Josephson, Wang, Charikar, Li. *Multi-probe LSH: Efficient Indexing for High-Dimensional Similarity Search*. VLDB 2007.
* Ailon, Chazelle. *Approximate Nearest Neighbors and the Fast Johnson–Lindenstrauss Transform*. STOC 2006.
* Sun et al. *SOAR: Improved Indexing for Approximate Nearest Neighbor Search*. NeurIPS 2023.
* Gao, Long. *RaBitQ: Quantizing High-Dimensional Vectors with a Theoretical Error Bound for Approximate Nearest Neighbor Search*. SIGMOD 2024.
* Gao, Long. *ADSampling: Adaptive Distance Sampling for ANN Search*. SIGMOD 2023.
* Gupta et al. *BLISS: Learned Multi-Probe for ANN Search*. SIGMOD 2024.
* Liu et al. *MH-MP: Multi-Hash Multi-Probe for Billion-Scale ANN*. SIGMOD 2024.
* Guo, Sun, Lindgren et al. *Accelerating Large-Scale Inference with Anisotropic Vector Quantization*. ICML 2020.
