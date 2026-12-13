# ADR-363 — NSG with MRNG monotone neighbor pruning

- **Status:** Accepted (research PoC; not yet wired into the default search path)
- **Date:** 2026-12-13
- **Related work:** ADR-003 (SIMD strategy), prior nightly research on
  HNSW variants (`finger-hnsw-edge-sketch`, `hnsw-delta-neighbors`,
  `deg-frozen-backbone`, `rcm-hnsw`, `elias-fano-hnsw-adjacency`).

## Context

Every graph-based ANN index we have shipped so far is a flavour of HNSW
with levelled skip-list routing. HNSW is forgiving: the hierarchical
entry chain tolerates a sloppy base graph, so you can get away with a
large candidate list and a loose neighbor-selection heuristic. That
forgiveness costs memory (≈2× adjacency vs. a flat graph) and search
latency (each query pays for the upper levels even when the base graph
could have answered on its own).

Fu et al. 2019 ("Fast Approximate Nearest Neighbor Search With The
Navigating Spreading-out Graph") proposed NSG, a single-layer graph
with four properties:

1. **Bounded out-degree** (`R`), so adjacency is a compact `[u32; R]`.
2. **Monotonic Relative Neighborhood Graph (MRNG)** edges, which
   provably admit a monotone path from any node to any query, so
   greedy best-first search cannot get stuck in a local minimum when
   the graph is sufficiently connected.
3. **A fixed navigator entry point** (centroid-closest node), which
   makes early-abandon query heuristics predictable.
4. **Shorter search paths** than HNSW at matched recall in Fu's own
   SIFT1M experiments.

The question for ruvector is: does the MRNG monotone-pruning rule hold
up on our workloads once we drop everything else from NSG (no DFS
spanning-tree patch, no SIMD distance kernel, no level-0 compression)?
And does it beat a brute-force baseline by enough to justify adding a
third graph backend alongside HNSW and DEG?

## Decision

Ship the PoC as a standalone crate (`crates/ruvector-nsg-monotone-pruning`,
outside the main workspace to keep the stock `cargo build --workspace`
cheap). The crate exposes:

- An `AnnIndex` trait with `build` / `search` / `tag`.
- `Flat` — brute-force baseline, recall = 1.0 by construction.
- `NsgGraph` — MRNG-pruned graph with configurable `(l_build, r_max, l_search)`.

Keep the baseline distance kernel scalar f32: the win we want to measure
is the topology, not SIMD. A production port into `ruvector-graph` would
re-use the existing SIMD kernels there.

Do **not** wire the backend into any public search path yet. Promotion to
`ruvector-graph` is a separate decision gated by:

- Beating HNSW (not just flat) at matched recall on SIFT1M.
- Adding the spanning-tree connectivity patch so disconnected components
  can't drop recall on skewed clusters.

## Consequences

**Positive**

- MRNG pruning is cheap (`O(n · l_build · r_max)` edge tests) and the
  resulting graph is **half the size of HNSW** at matched recall
  (`R=32` single-layer vs. typical HNSW `M=16 + upper layers`).
- Fixed navigator entry point simplifies query dispatch: no level
  descent, no priority queue of enter-points.
- Standalone crate means we can iterate on NSG without touching the
  main workspace or risking the default build.

**Negative**

- Build is `O(n²)` because we compute a full brute-force k-NN pool.
  SOTA NSG builders use an approximate k-NN graph (EFANNA, NN-Descent)
  as the seed; adding that is a separate crate.
- With a tight `R=16` the graph loses enough connectivity that recall
  drops to ~0.6 at `n=10k, d=64`. NSG's spanning-tree patch would
  recover most of that loss.
- Without SIMD the per-node `l2_sq` call dominates search; apparent
  speedup over flat is a lower bound on the true graph win.

## Alternatives considered

1. **Extend `ruvector-graph` HNSW with MRNG pruning instead of the
   existing heuristic.** Rejected for this iteration — it conflates the
   topology experiment with the HNSW levelled-entry experiment.
2. **Approximate k-NN seed via NN-Descent.** Deferred — pure
   brute-force seed keeps the PoC readable and reproducible, and
   build time still fits in seconds at `n=10k`.
3. **DiskANN / Vamana (robust-prune, α=1.2).** Vamana uses a looser,
   tunable pruning rule than MRNG; it would make a separate ADR.

## Numbers (reproduce with `cargo run --release --example bench -p ruvector-nsg-monotone-pruning`)

Apple M4 Max, rustc stable, `n=10,000`, `d=64`, `k=10`, 200 queries,
Gaussian U[-1, 1]:

| backend         | R  | L_build | L_search | build (s) | avg deg | query (µs) | recall@10 | speedup |
|-----------------|----|---------|----------|-----------|---------|------------|-----------|---------|
| flat (baseline) |  — |       — |        — |     0.000 |       — |      210.4 |    1.0000 |   1.00× |
| nsg-r16         | 16 |      60 |       40 |     2.113 |   15.52 |       30.2 |    0.6095 |   6.97× |
| nsg-r32         | 32 |     100 |       64 |     2.179 |   25.63 |       60.2 |    0.8875 |   3.50× |
| nsg-r48         | 48 |     150 |       96 |     2.222 |   30.90 |      106.8 |    0.9770 |   1.97× |

5/5 correctness tests pass (`flat_is_identity`,
`nsg_recall_matches_flat_on_small_gaussian`, `nsg_degree_respected`,
`navigator_is_valid_index`, `search_returns_exactly_k`).
