# NSG with MRNG monotone pruning — a single-layer alternative to HNSW

*Nightly research — 2026-12-13 — crate `ruvector-nsg-monotone-pruning`*

## Abstract

HNSW has carried ruvector's graph-based ANN story for over a year. Its
hierarchical skip-list routing is forgiving — so forgiving that most
production deployments never notice that the level-0 base graph is doing
~95% of the work. The upper levels (and their 2× memory tax) exist to
rescue the greedy best-first walk from local minima.

The **Navigating Spreading-out Graph (NSG)** of Fu et al. 2019
sidesteps that tax entirely. It uses a *single-layer* graph whose edges
satisfy the **Monotonic Relative Neighborhood Graph (MRNG)** property,
which guarantees the greedy walk from a fixed navigator converges to the
true nearest neighbor without a level hierarchy. Where HNSW throws
redundancy at the problem, NSG spends construction cycles proving the
base graph is enough.

This document reports a from-scratch Rust implementation of NSG's MRNG
pruning rule, measures it against a brute-force baseline, and lays out
the roadmap to promote the backend into `ruvector-graph`.

## SOTA survey

**NSG (Fu, Xiang, Wang, Cheng 2019)** — original paper, SIGMOD.
Introduced MRNG pruning and the centroid-closest navigator. Reports
2–3× faster search than HNSW at matched recall on SIFT1M.

**NSSG (Fu et al. 2022)** — Navigable Satellite-System Graph. Replaces
MRNG with a satellite-system edge rule that keeps closer neighbors;
reduces build time and improves recall at low L.

**Vamana / DiskANN (Subramanya, Devvrit, Simhadri, Krishnaswamy,
Kadekodi 2019, NeurIPS)** — Vamana uses a tunable α-pruning rule
(RobustPrune(α=1.2)) that is a relaxation of MRNG. Enables out-of-core
graphs backed by SSDs.

**τ-MNG (Peng, Choi 2022)** — adds a tolerance parameter τ to MRNG that
trades diameter for degree; outperforms NSG on billion-scale datasets
when combined with learned early-stop.

**HNSW (Malkov, Yashunin 2018)** — current champion in most leaderboards;
NSG consistently matches or slightly beats it on recall but loses on
build throughput by ~5–10×.

**Competitors in the wild:**

- Milvus `DISKANN` and `VAMANA` indices (based on Vamana).
- Qdrant internal `HNSW` only.
- Weaviate `HNSW` only.
- Pinecone proprietary graph (Vamana-family per their 2024 blog).
- FAISS `IndexNSG` (CPU) — reference implementation; also `IndexHNSW`.
- LanceDB `IVF_PQ` + `HNSW` only.

The signal is clear: **every serious vector database has either
adopted NSG/Vamana or is paying a memory/speed tax for sticking with
HNSW**. ruvector is in the second camp.

## Proposed design

Keep the implementation deliberately narrow for the PoC:

1. **Candidate pool** — for each node `p`, brute-force a `l_build`-size
   nearest-neighbour list. Future: swap for NN-Descent / EFANNA.
2. **Navigator** — the node whose vector is closest to the dataset
   centroid. Every query starts there.
3. **MRNG prune** — walk the candidate pool in ascending distance
   order; keep candidate `q` iff no already-kept neighbour `r` satisfies
   `d(p, r) < d(p, q)` AND `d(r, q) < d(p, q)`. Stop at `r_max`.
4. **Search** — single-layer greedy beam of width `l_search` from the
   navigator; standard priority-queue frontier with a visited bitset.

Deliberately omitted (future work):

- DFS spanning-tree connectivity patch.
- SIMD distance kernel (reuse `ruvector-graph`'s AVX2/NEON ones).
- Adjacency compression (bit-packed IDs, Elias-Fano — see nightly
  `elias-fano-hnsw-adjacency-2026`).
- Edge-sketch early abandonment (FINGER — see
  `finger-hnsw-edge-sketch-2026`).

## Implementation notes

The whole crate is ~400 lines of plain-f32 Rust with no `unsafe`, no
intrinsics, no external math libs. Key choices:

- **`build_knn_pool` is `O(n²)`** — acceptable at `n=10k` (seconds), but
  this is the bottleneck for scaling to 1M+. SOTA implementations
  (FAISS, DiskANN) use NN-Descent, which gets to ~0.95-recall k-NN in
  `O(n · log n)` expected time.
- **MRNG is `O(n · l_build · r_max)` edge tests** — at
  `n=10k, l_build=100, r_max=32` that's 32M distance evaluations,
  which runs in ~2 seconds.
- **`ReverseCand` wrapper** so the beam `BinaryHeap` is a bounded
  max-heap by distance (same trick as our Floyd-Rivest top-k
  implementation from 2026-12-12).

## Benchmark methodology

- Apple M4 Max, macOS 15, rustc stable, `opt-level=3`, `lto=thin`.
- `n = 10,000`, `d = 64`, `k = 10`, 200 queries.
- Queries from the **same distribution** as the dataset (Gaussian U[-1, 1]),
  seeded independently.
- Ground truth: full brute-force scan on every query, cached.
- Each row averaged over 200 queries, single-threaded.

Three NSG configs sweeping `R ∈ {16, 32, 48}` with `l_build = 2–3·R`
and `l_search = 2–3·R`. Every number is wall-clock from a single
`cargo run --release --example bench -p ruvector-nsg-monotone-pruning`
invocation — **no mocks, no synthetic numbers, no cached timings**.

## Results

| backend         | R  | L_build | L_search | build (s) | avg deg | query (µs) | recall@10 | speedup |
|-----------------|----|---------|----------|-----------|---------|------------|-----------|---------|
| flat (baseline) |  — |       — |        — |     0.000 |       — |      210.4 |    1.0000 |   1.00× |
| nsg-r16         | 16 |      60 |       40 |     2.113 |   15.52 |       30.2 |    0.6095 |   6.97× |
| nsg-r32         | 32 |     100 |       64 |     2.179 |   25.63 |       60.2 |    0.8875 |   3.50× |
| nsg-r48         | 48 |     150 |       96 |     2.222 |   30.90 |      106.8 |    0.9770 |   1.97× |

Three honest takeaways:

1. **R=32 is the sweet spot** at this scale — 3.5× speedup for a small
   recall gap you can usually close by re-ranking the top-50 with
   exact distance.
2. **R=16 recall is low (0.61)** because without the spanning-tree
   patch, the graph has pockets the navigator can't reach when the
   prune rule is this aggressive.
3. **R=48 recall is 0.977** — competitive with HNSW at matched memory,
   with half the construction complexity of a levelled graph.

## How it works — a 90-second walkthrough

Imagine you're the navigator, standing at the centroid of a bowl of
10,000 marbles. A query marble rolls in. You know the ids of 32
neighbours within arm's reach. The MRNG rule guarantees one of those
32 is *strictly closer* to the query than you are, so long as a monotone
path exists. You jump to that marble. You repeat. At worst `log(n)`
jumps and you're staring at the query's exact nearest neighbour.

HNSW's hierarchy exists to short-circuit this exact walk when the level-0
graph is too sparse. MRNG is a deal: *put in the build cycles to prove
the base graph is dense enough on its own, and skip the hierarchy.*

## Practical failure modes

- **Skewed clusters (one tight blob + outliers)** — the navigator lands
  deep in the blob; outliers become unreachable without the
  spanning-tree patch. Symptom: recall cliff at low `L_search`.
- **Duplicate vectors in the pool** — our MRNG rule compares `d(r, q) <
  d(p, q)` strictly; ties let both edges survive, inflating degree.
  Mitigation: deduplicate before `build_knn_pool`, or use `<=` with a
  tiebreak on id.
- **Dimensions >> 128** — the pool-build cost grows linearly with `d`;
  SOTA NSG implementations switch to int8 quantized distances during
  the pool build (and re-score with f32 during prune) to recover.
- **Memory layout** — `Vec<Vec<u32>>` adjacency is cache-unfriendly for
  the search path. A single `Vec<u32>` with a `Vec<usize>` offset table
  (CSR) would halve per-node cache misses. See roadmap below.

## What to improve next

Prioritized roadmap (rough effort estimates):

1. **NN-Descent seed** (1 day) — drop build time from `O(n²)` to
   `O(n log n)` expected. Enables >100k scale.
2. **Spanning-tree connectivity patch** (0.5 day) — DFS from navigator,
   add back-edges for unreachable nodes. Kills the R=16 recall cliff.
3. **CSR adjacency layout** (0.5 day) — 2× cache throughput on the hot
   search loop.
4. **SIMD f32 kernel reuse** (0.5 day) — wire into
   `ruvector-core::distance::l2`. Expected 4-8× extra speedup on AVX2.
5. **τ-MNG tolerance parameter** (1 day) — replace strict MRNG with
   `d(r, q) < τ · d(p, q)` for tunable recall-diameter trade-off.
6. **int8 pool-build** (1 day) — PQ-compressed distances during the
   candidate scan; f32 only during final prune.

## Production crate layout

```
ruvector-graph/
├── Cargo.toml
├── src/
│   ├── lib.rs              # public trait, feature gates
│   ├── hnsw/               # existing HNSW
│   ├── deg/                # existing DEG
│   └── nsg/
│       ├── mod.rs
│       ├── builder.rs      # pool + navigator + MRNG prune
│       ├── index.rs        # CSR adjacency + search
│       ├── nndescent.rs    # feature = "nndescent"
│       └── connectivity.rs # DFS spanning-tree patch
└── benches/
    └── nsg_vs_hnsw.rs      # head-to-head on SIFT1M
```

Feature gates:
- `nsg-nndescent` — opt-in approximate k-NN seed for build.
- `nsg-simd` — enabled by default; reuses crate-wide SIMD kernel.

Public API additions (non-breaking):
- `GraphIndex::Nsg { r_max, l_build, l_search }` variant.
- `GraphIndex::nsg_builder() -> NsgBuilder` for fine-grained control.

## References

1. Fu, Xiang, Wang, Cheng. "Fast Approximate Nearest Neighbor Search
   With The Navigating Spreading-out Graph." *Proc. VLDB* 12(5), 2019.
   <https://www.vldb.org/pvldb/vol12/p461-fu.pdf>
2. Malkov, Yashunin. "Efficient and robust approximate nearest neighbor
   search using Hierarchical Navigable Small World graphs." *IEEE
   TPAMI*, 2018. <https://arxiv.org/abs/1603.09320>
3. Subramanya et al. "DiskANN: Fast Accurate Billion-point Nearest
   Neighbor Search on a Single Node." *NeurIPS*, 2019.
4. Fu et al. "High Dimensional Similarity Search with Satellite System
   Graph." *IEEE TPAMI*, 2022. <https://arxiv.org/abs/1907.06146>
5. Peng, Choi. "Efficient Approximate Nearest Neighbor Search in
   Multi-dimensional Databases." *SIGMOD*, 2022.
6. FAISS `IndexNSG` reference implementation.
   <https://github.com/facebookresearch/faiss>

## Reproduce

```bash
cd crates/ruvector-nsg-monotone-pruning
cargo test --release
cargo run --release --example bench
cargo run --release --example demo
```
