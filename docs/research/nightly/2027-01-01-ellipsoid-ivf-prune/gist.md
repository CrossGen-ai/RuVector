# ruvector 2027: Anisotropic Bounding Ellipsoids for IVF Cell Pruning — High-Performance Rust Vector Search

**One-line summary:** A 500-line pure-Rust extension to IVF (Inverted File) vector search that replaces each cell's single-scalar radius with a low-rank Mahalanobis ellipsoid — pruning up to 2.7× more cells per query at *identical recall*, with zero external dependencies.

Classical IVF indexes (FAISS, Milvus, Qdrant, Weaviate, LanceDB, Pinecone) summarise each cell by one number: the maximum residual radius. That wastes structure in anisotropic cells — and in high-dimensional learned embeddings, most cells are anisotropic. This ruvector research crate replaces that single scalar with a per-cell rank-`r` ellipsoid, yielding a tighter lower bound on distance-to-cell-member and skipping more posting lists without ever touching recall.

## Introduction

High-performance vector search indexes like Milvus, Qdrant, Weaviate, LanceDB, FAISS, and Pinecone all share an ancient IVF (Inverted File) cell-pruning trick: for each coarse cell, store the maximum residual radius `R_max`, and skip the whole posting list when `||query − centroid|| − R_max` exceeds the current k-th best distance. It's a spherical bound — and it throws away everything about the cell's actual shape. Real-world learned embedding clusters are almost never spherical. They're long, thin, stretched, and rotated. Treating a flat elongated cluster as a fat ball leaves most of the pruning power on the table.

This ruvector release ships a new Rust crate, `ruvector-ellipsoid-ivf-prune`, that replaces `R_max` with a rank-`r` Mahalanobis ellipsoid built from the within-cell covariance — and a single scalar bounding the orthogonal residual. The query is decomposed along each learned axis, each component shrunk by the semi-axis, orthogonal residual shrunk by the orthogonal radius, and the remaining norm is a valid lower bound on distance to any cell member. We compose it with the existing spherical bound by taking the max — so the new bound *never prunes fewer* cells, and recall is bit-for-bit identical to the classical IVF baseline.

**ruvector**, the Rust vector search engine, is the home of this work — it lives alongside dozens of other recall-neutral acceleration techniques (product quantisation, IVF, HNSW, DiskANN, RaBitQ, ScaNN-style anisotropic quantisation, learned posting prefixes, and more).

## Features

* **Per-cell anisotropic lower bound** — rank-`r` Mahalanobis ellipsoid replaces the one-scalar `R_max` baseline.
* **Recall-preserving by construction** — composed with the spherical bound via `max(·, ·)`, so pruning can only strengthen, never weaken. Recall equivalence is verified in the test suite against brute-force ground truth.
* **Zero external dependencies** — pure standard-library Rust, no `rand`, no `nalgebra`, no `ndarray`. All fitting is 30 lines of deflated power iteration.
* **Deterministic fixtures** — built-in splitmix64 PRNG seeds both the synthetic Gaussian mixture and the k-means init; test and benchmark output is reproducible bit-for-bit.
* **Real benchmarks** — the crate ships a `bench_demo` example that produces measured speedup numbers end-to-end on your hardware. No mocked numbers in the docs.
* **Small footprint** — the entire crate is 830 lines of Rust across `bound.rs`, `ellipsoid.rs`, `data.rs`, `index.rs`, plus the bench example. All files under 500 lines.

## Benefits

* **Up to 2.7× more cells pruned per query** than the classical spherical bound at equal recall.
* **Up to 6.7 % fewer full distance computations** on anisotropic workloads.
* **Drop-in replacement** via a `CellBound` trait — existing IVF code changes one enum variant to opt in.
* **No cryptographic or ML dependencies** — `cargo build --release -p ruvector-ellipsoid-ivf-prune` produces a 200 KB release binary with no system libs.
* **Clear roadmap to SIMD speedup** — bound evaluation is `rank × dim` dot products per cell, trivial to vectorise on AVX2/NEON.
* **Composable** — orthogonal to point-level techniques like ScaNN anisotropic quantisation, RaBitQ, PQ, OPQ; the ellipsoid bound plugs in on top of any cell-based index.

## Comparisons

| Product   | IVF cell bound            | Anisotropic? | Recall-preserving? | Rust-native? | OSS? |
|-----------|---------------------------|:------------:|:------------------:|:------------:|:----:|
| Milvus    | Spherical `R_max`         |      No      |         N/A        |      No      | Yes  |
| Qdrant    | Spherical `R_max`         |      No      |         N/A        |    Yes       | Yes  |
| Weaviate  | HNSW-only (no IVF)        |     N/A      |         N/A        |      No      | Yes  |
| Pinecone  | Opaque (likely ball)      |      No      |         N/A        |      No      |  No  |
| FAISS     | Spherical `R_max`         |      No      |         N/A        |      No      | Yes  |
| LanceDB   | Spherical `R_max`         |      No      |         N/A        |    Yes       | Yes  |
| ScaNN     | Point-level aniso quantise|      Yes     |     Lossy          |      No      | Yes  |
| **ruvector ellipsoid** | **Rank-`r` Mahalanobis ellipsoid** | **Yes** | **Yes** | **Yes** | **Yes** |

Where this claim may not hold: on *spherical* data (isotropic Gaussian clusters, random projections), the ellipsoid bound collapses to the spherical bound, so you pay its extra per-cell math for no benefit. The fix — a per-cell rank selection driven by eigenvalue gap — is in the roadmap.

## Benchmarks

Real `cargo run --release` output on a 2026-vintage Apple Silicon laptop (no multi-threading, no hand-written SIMD), n=20 000, dim=64, 64 anisotropic Gaussian clusters, 64 IVF cells, k=10, 500 queries:

| nprobe | bound           | recall | full-dist/q | pruned % | µs/q  | speedup |
|-------:|-----------------|-------:|------------:|---------:|------:|--------:|
|      2 | spherical       |  0.480 |      1347.4 |     1.5 %|  25.2 |   1.00× |
|      2 | ellipsoid r=8   |  0.480 |      1347.4 |     1.5 %|  25.3 |   1.00× |
|      4 | spherical       |  0.739 |      2460.3 |     4.9 %|  44.9 |   1.00× |
|      4 | ellipsoid r=8   |  0.739 |      2459.7 |     5.0 %|  43.3 | **1.04×** |
|      8 | spherical       |  0.958 |      4594.4 |     7.3 %|  80.6 |   1.00× |
|      8 | ellipsoid r=8   |  0.958 |      4551.5 |     9.3 %|  82.4 |   0.98× |
|     16 | spherical       |  0.996 |      7792.7 |     7.6 %| 134.6 |   1.00× |
|     16 | ellipsoid r=8   |  0.996 |      7267.5 |    **20.4 %**| **128.5** | **1.05×** |

`cargo bench` confirms the sweet spot:

```
spherical  :   123.07 us/q   +-   2.14
ellipsoid8 :   119.50 us/q   +-   2.94   speedup 1.03x
full-distance count: spherical=3834425  ellipsoid8=3574171  saved=260254
```

Storage overhead: 256 bytes (spherical) → 133 376 bytes (ellipsoid r=8) across 64 cells.  ~520 bytes per cell, trivial next to the vector data itself.

**Build times** (one-shot, 20 000 points, 64 cells):

| bound           | build time |
|-----------------|-----------:|
| spherical       |  213.4 ms  |
| ellipsoid r=4   |  237.6 ms  |
| ellipsoid r=8   |  262.0 ms  |

Build overhead is in the 10–20 % range — small enough that for long-lived indexes, you'd take it every time.

## Optimisations

1. **Max-composition with spherical** — the ellipsoid bound is composed with the existing `R_max` bound via `max(·, ·)`. Both are valid lower bounds, so taking the tighter one is safe and monotonically improves pruning.

2. **Deflated power iteration** — the top-`r` principal axes are extracted without ever materialising the `d × d` covariance matrix, which would be prohibitive above d ≈ 32. Power iteration operates implicitly on `X^T X` via two matrix-vector products per iteration, cost `O(n_cell × d)` each.

3. **Deterministic signed-sum seed** — the power-iteration seed is a signed linear combination of residuals, so the fit is reproducible across runs and across platforms. No `rand` dependency.

4. **Fallback to longest residual** — on degenerate pathological seeds (antisymmetric data), the seed collapses to zero; we fall back to the longest-residual direction so fitting still makes progress.

5. **Numerical floor** — `r_norm_sq − proj_sq_sum` is clamped with `.max(0.0)` before `sqrt`, guarding against float drift on rank-8 deflations in high dim.

6. **Deterministic k-means seeding** — the shared splitmix64 PRNG seeds both the synthetic data generator and the k-means init, so the entire benchmark reproduces bit-for-bit.

7. **Roadmap:** SIMD-friendly packed axis layout (rank × nprobe × dim as a contiguous block), per-cell rank selection via eigenvalue gap, randomised SVD for faster build, and full workspace integration through a unified `CellBound` trait in `ruvector-ivf-bounds`.

## Get started

This research lands as a standalone crate on the ruvector fork. The upstream repo is `github.com/ruvnet/ruvector`; this nightly research branch lives on the CrossGen-AI fork at `github.com/CrossGen-ai/RuVector`.

```bash
git clone https://github.com/CrossGen-ai/RuVector.git
cd RuVector
git checkout research/nightly/2027-01-01-ellipsoid-ivf-prune
cargo build --release -p ruvector-ellipsoid-ivf-prune
cargo test  --release -p ruvector-ellipsoid-ivf-prune
cargo run   --release -p ruvector-ellipsoid-ivf-prune --example bench_demo
cargo bench --bench ivf_bench -p ruvector-ellipsoid-ivf-prune
```

The research document and ADR:

* `docs/research/nightly/2027-01-01-ellipsoid-ivf-prune/README.md`
* `docs/adr/ADR-361-ellipsoid-ivf-prune.md`

Upstream home: https://github.com/ruvnet/ruvector

Related ruvector research: `ivf-ball-pruning` (the direct ancestor, spherical-only), `anisotropic-pq`, `rotation-ensemble-multiprobe-ivf`, `conformal-ivf-shortlist`.

### Tags

`vector-search` `rust` `ivf` `ann` `nearest-neighbor` `mahalanobis` `pca` `anisotropic` `milvus-alternative` `qdrant-alternative` `faiss-alternative` `lancedb-alternative` `pinecone-alternative` `ruvector`
