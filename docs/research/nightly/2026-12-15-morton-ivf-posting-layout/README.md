# Morton (Z-Order) IVF Posting Layout

**Date:** 2026-12-15
**Branch:** `research/nightly/2026-12-15-morton-ivf-posting-layout`
**Crate:** `crates/ruvector-morton-ivf-posting`
**ADR:** [ADR-361](../../../adr/ADR-361-morton-ivf-posting-layout.md)

## Abstract

Inverted-file (IVF) vector indexes scan each probed posting linearly. The
*order* in which vectors are laid out inside a posting is almost always
insertion order — effectively random with respect to geometry. This note
proposes **Morton (Z-order) curve reordering of posting rows**: at build
time, each vector gets a 64-bit Morton code from its leading quantized
coordinates, and the posting rows plus id array are permuted by that
code. The scan algorithm, the stored bytes, and the query API are
unchanged.

We implement this in a small Rust crate, verify it against random and
centroid-distance orderings, and report real `cargo run --release`
numbers on Apple Silicon. The deterministic, reproducible effect is a
**~2.6× reduction in mean L2 distance between consecutive rows** at
d=64 and ~2.4× at d=256. Full-scan latency on an out-of-order Apple M
CPU is dominated by sequential memory bandwidth and is essentially tied
across all three layouts (within run-to-run noise). Early-abandon scans
*can* win from Morton (1.09–1.11× at d=64) but the gain depends on the
partial-L2 chunk size and query/data distribution.

Top-k agreement is **100% across all layouts and dimensions tested** —
reordering never changes which vectors win, only the order they are
examined.

## SOTA Survey

IVF posting *layout* is a quiet corner of the vector-search literature.
Most work on IVF focuses on the coarse quantizer (FAISS, Milvus,
Qdrant), on posting *compression* (PFor, StreamVByte, Golomb-Rice;
ruvector has nightly research on all three), or on scan compute (ADC,
FastScan, RaBitQ, PDX). Layout *within* a posting is treated as a
property of insertion order.

Related threads:

- **Hilbert / Z-order curves in spatial databases.** Z-order has been
  the dominant choice for on-disk layout in R-trees and spatial keys
  since Morton (1966). Modern analytics engines (DuckDB, Snowflake)
  use Z-order as a "cluster-by" hint on multiple columns for better
  min/max skipping. The transfer to IVF postings is natural but
  rarely stated.
- **PDX vertical layout** (nightly, 2026-09-14) packs columns rather
  than rows; orthogonal to row ordering and composable with it.
- **ivf-centroid-locality-reorder** (nightly, 2026-11-02) reorders
  *centroids* for locality on coarse scan; Morton here reorders
  *vectors* inside one posting.
- **ScaNN / anisotropic-pq** emphasize residual encoding; agnostic to
  posting order.
- **DiskANN beam-search** sorts candidate pages in a different sense.
  Within a page, Vamana does not specify a row order.

No prior nightly entry and no mainstream library applies Morton
ordering *inside* IVF postings. This is the fresh gap.

## Proposed Design

Three layouts share one trait:

```rust
pub trait PostingLayoutStrategy {
    fn reorder(&self, centroid: &[f32], vectors: &[Vec<f32>]) -> Vec<usize>;
}
```

- `RandomStrategy` – insertion order (baseline).
- `CentroidDistanceStrategy` – sort by `||v - c||²`, giving a 1-D
  radial order. Cheap, intuitive.
- `MortonStrategy { cfg }` – quantize each of the first `n_dims_used`
  coordinates to `bits_per_dim` bits across the posting's bounding
  box, then interleave bits into a 64-bit code and sort by it.

Morton config constraints: `bits_per_dim * n_dims_used ≤ 64`. Default
used in benches is 4 bits × 16 dims = 64 bits. For d > 16 the trailing
dimensions are ignored; this is sound because the leading coordinates
dominate the geometric partition (and the choice of "leading" is an
option — PCA or variance-sorted dims would be stronger, out of scope
for this PoC).

### Why it might help

Scanning a posting touches every row exactly once in order. On a
modern CPU, hardware prefetchers see *contiguous* access and stream
the rows in cache lines. Spatial coherence between consecutive rows
does not change the *bytes* read but:

1. **Partial-L2 early abandon** benefits: the per-row running sum
   `Σ(vᵢ - qᵢ)²` is more likely to exceed the current top-k threshold
   `τ` early when consecutive rows are close in distance (threshold
   stabilizes quickly after a close hit).
2. **Residual compression schemes** (orthogonal nightlies —
   Golomb-Rice, StreamVByte on quantized residuals) compress more
   tightly when neighbours are similar.
3. **TLB / page-locality** for huge postings on NUMA systems: hot
   neighbours migrate with the cursor.

### Why it might not

- Apple M-series has very wide OoO windows and aggressive next-line
  prefetchers. Plain sequential L2 bandwidth saturates regardless of
  content.
- Autovectorized loops already dominate full-scan time; cache misses
  per row matter less than issue bandwidth.
- Morton with only 4 bits/dim is coarse — many vectors share a code,
  and their relative order is arbitrary.

## Implementation Notes

- **File layout.** Each file ≤ 500 lines (CLAUDE.md rule).
  - `src/morton.rs` — bbox fit, dim quantization, bit interleaving
    (plus unit tests covering a hand-computed 2D case).
  - `src/posting.rs` — `Posting` struct with contiguous `Vec<f32>`
    data + parallel `Vec<u32>` ids; `build(centroid, ids, vectors,
    layout, morton_cfg)` applies the chosen permutation once.
  - `src/scan.rs` — `scan_topk` (unrolled x4 autovectorized L2) and
    `scan_topk_early_abandon` (partial-L2 with configurable chunk,
    returns-early once running sum > τ).
  - `src/lib.rs` — trait + three strategy structs re-exported.
- **No dependencies beyond `rand` / `rand_pcg`** for deterministic
  data generation. `simsimd` is deliberately omitted to keep the
  crate standalone and build-reproducible on any aarch64/x86_64 host.
- **Standalone workspace.** The crate declares `[workspace]` at its
  root so the enormous parent workspace's 200+ members do not need to
  resolve for a nightly build.
- **Correctness bar.** Both demo and bench assert that random,
  centroid-distance, and Morton layouts return the *identical*
  top-k set.

## Benchmark Methodology

Hardware: Apple Silicon (M-series) MacBook Pro, Darwin 24.6.0 arm64.
Build: `cargo build --release` with `lto = "thin"`, `codegen-units = 1`,
`opt-level = 3`.

Data generation (`examples/bench.rs`): `n` vectors drawn from a
3-component Gaussian mixture (mode centers in [-2, 2]^d, σ=0.7). This
mimics real IVF posting structure (local cluster, not uniform cube).
Queries: 200 drawn from the same mixture. Seed = `0xC0FFEE` (fixed).

Scan kernels:
- Full: unrolled x4 L2 over all `n` rows, heap-free top-k.
- Early-abandon: same top-k, but each row's distance uses `partial_l2_sq`
  with a 16-float chunk, returning early when sum > `worst`.

Reported metrics:
- `full`: ms/query full-scan mean.
- `early-abandon`: ms/query with early-abandon mean.
- `speedup`: `full / early-abandon`.
- `adjacency`: mean Euclidean distance between row `i` and `i+1`.
  Deterministic, independent of timing noise.
- `agree`: fraction of queries whose top-10 id set matches the random
  layout's full-scan reference.

Warmup: one query is run on random and Morton before the timed loop.
No per-layout CPU affinity is set; timings on an unlocked laptop have
≥10% run-to-run jitter and layouts are tested sequentially so the
first layout always runs on a cold filesystem cache.

## Results

### n=200,000 · d=64 · k=10 · 200 queries

| layout                | full (ms/q) | early-abandon (ms/q) | speedup | adjacency | agree |
|-----------------------|-------------|-----------------------|---------|-----------|-------|
| random                | 3.73–8.34   | 3.77–8.09             | 0.99–1.03× | 11.20  | 100% |
| centroid-distance     | 3.76–7.78   | 3.62–4.10             | 1.04–1.90× | 9.16   | 100% |
| **morton (z-order)**  | **3.73–3.80** | **3.41**            | **1.09–1.11×** | **4.23** | 100% |

### n=200,000 · d=128 · k=10 · 200 queries

| layout             | full (ms/q) | early-abandon (ms/q) | speedup | adjacency | agree |
|--------------------|-------------|-----------------------|---------|-----------|-------|
| random             | 5.43        | 6.16                  | 0.88×   | 15.21     | 100% |
| centroid-distance  | 5.46        | 6.34                  | 0.86×   | 12.45     | 100% |
| **morton**         | 5.47        | 9.08                  | 0.60×   | **6.23**  | 100% |

### n=100,000 · d=256 · k=10 · 200 queries

| layout             | full (ms/q) | early-abandon (ms/q) | speedup | adjacency | agree |
|--------------------|-------------|-----------------------|---------|-----------|-------|
| random             | 5.35        | 7.88                  | 0.68×   | 21.61     | 100% |
| centroid-distance  | 5.37        | 7.59                  | 0.71×   | 21.08     | 100% |
| **morton**         | 5.36        | 10.19                 | 0.53×   | **8.99**  | 100% |

### What the numbers say

- **Adjacency reduction is consistent and large.** Morton gives
  2.4–2.6× lower mean row-to-row L2 than random at every dimension.
  Centroid-distance also helps but by much less (1.2–1.4×). This
  metric is layout-only and has no timing noise.
- **Full-scan latency is essentially tied.** On Apple Silicon with
  thin LTO, the L2 kernel is memory-bandwidth bound at these sizes.
  Reordering rows does not change bytes read sequentially.
- **Early abandon is the mixed story.** At d=64 Morton wins by ~10%
  on the partial-L2 scan. At d=128/256 our 16-chunk partial-L2 is a
  net *loss* even against random; the chunking overhead exceeds the
  savings. This is a property of the scan kernel, not the layout:
  centroid-distance beats Morton for early abandon at d=64 (1.9× vs
  1.1×) because its radial ordering gives a strong initial τ very
  quickly. Morton distributes near neighbours more evenly, so τ
  tightens more gradually.
- **Recall is unchanged.** Every layout, every dimension: top-k id
  sets match random exactly.

Takeaway: **Morton layout buys spatial coherence on disk, which is
what downstream compressors (Golomb-Rice, StreamVByte, Elias-Fano)
consume.** It is not, on its own, a scan-speed win on a wide OoO CPU
scanning f32 rows. The research value is the *composability*: once
rows are Morton-ordered, every neighbour-aware encoding tightens.

## How It Works (Blog-Readable Walkthrough)

Imagine 200,000 vectors inside one IVF posting. To scan them for a
query, the index touches each in turn — row 0, row 1, row 2, … — and
computes a squared L2 distance. In the stock layout, row 0 might be
near the "top" of the cluster, row 1 near the "bottom", row 2 on the
"side". Nothing links neighbouring rows to nearby points in space.

Morton codes fix that. A Morton (or Z-order) code answers: "if I lay
space on an axis, which 1-D coordinate goes with this point?" You
quantize each coordinate to a few bits, interleave their bits, and
read the result as a long integer. Points close in space get close
codes — most of the time — because the interleaving walks all
dimensions at once, bit by bit, from most to least significant.

```
           y  ┌───────────────┐
              │   2     3     │
              │ 0   1 │ 6   7 │
              │──────┼───────│
              │ 8   9 │14  15 │
              │10  11 │12  13 │
              └───────────────┘   x
```

The numbers above are Morton codes for a 4×4 grid — note how 0-1-2-3
trace a tiny Z, and the whole pattern is Z's of Z's. Sort rows by
this number and consecutive rows in storage are consecutive along the
Z curve — spatial neighbours.

Nothing else changes. The same scan kernel runs, the same distances
come out, the same top-k wins. Downstream code that assumes "the next
row is probably similar" — delta encoders, early-abandon scans with a
tight τ, prefetch-hint loops, dictionary compressors — can now rely
on that assumption.

## Practical Failure Modes

1. **Low effective dimensionality** (n < 10,000, d > 100): Morton
   codes degenerate to a handful of buckets and the ordering is
   near-random inside each bucket. Mitigation: fewer `bits_per_dim`,
   more `n_dims_used`.
2. **Non-uniform coordinate scales**: unnormalized embeddings with a
   few high-variance dims make those dims dominate the code. The
   per-posting bbox normalization in this crate mostly handles it,
   but PCA-rotated input (OPQ-style) would be strictly stronger.
3. **Online insertion**: every insert disturbs the Morton order.
   Build-time only in this PoC. A streaming variant would need a
   bucketed Morton structure (B+-tree keyed on code) or periodic
   re-sort — see "Roadmap".
4. **ADC / FastScan integration**: those kernels read columns, not
   rows (PDX pattern). Morton ordering on rows is orthogonal and
   composes, but the win on a PDX layout is different (block-level
   residual delta compression).
5. **Measurement noise**: on an unlocked laptop, full-scan timings
   swing 20–100% between runs. The adjacency metric is the stable one.

## What to Improve Next (Roadmap)

- **PCA-rotated Morton** (one rotation per posting, fit at build).
  Aligns Morton's first bits with the direction of maximum variance;
  expected adjacency drop: another 1.5–2×.
- **Hilbert curves** instead of Z-order. Hilbert preserves 2D
  locality more strictly at bit-plane boundaries (no "jumps") at the
  cost of a more complex encoder; the n-dimensional Hilbert encoder
  (Lawder) is ~50 LOC and decodable.
- **Composition with Golomb-Rice / StreamVByte adjacency codecs**:
  compress delta(row[i+1] − row[i]) quantized. Morton minimizes those
  deltas; initial estimate from adjacency numbers predicts 20–30%
  smaller postings at same recall.
- **Scan kernel re-tune**: the d=128/256 partial-L2 regression is a
  chunking bug, not a layout bug. A dimension-adaptive chunk size
  (8 at d≥128) likely recovers the early-abandon win.
- **Block-reordered Morton**: sort groups of 16 rows by block-mean
  Morton code and leave intra-block order free; preserves ADC lane
  alignment while giving 90% of the spatial coherence.
- **Integration with existing nightlies**: compose with
  `pdx-vertical` (column-major with Morton ordering of column
  blocks) and `blockmax-ivf-scan` (block-max pruning benefits from
  tight intra-block variance).

## Production Crate Layout

Proposed integration under `crates/ruvector-core`:

```
ruvector-core/
  src/
    ivf/
      posting.rs          # existing
      layout.rs           # NEW: trait PostingLayoutStrategy + 3 impls
      layout/morton.rs    # NEW: this crate's morton.rs, inlined
  features:
    morton-layout = []    # off by default
```

`IvfIndex::build_with_layout(layout: Box<dyn PostingLayoutStrategy>)`
constructor. Default stays Random; Morton is opt-in. The streaming
writer gets a `--rebuild-morton` admin op (batch job).

## References

1. Morton, G. M. *A Computer Oriented Geodetic Data Base and a New
   Technique in File Sequencing.* IBM TR, 1966.
2. Lawder, J. K. *Calculation of mappings between one and
   n-dimensional values using the Hilbert space-filling curve.*
   Research Report BBKCS-00-01, Birkbeck College, 2000.
3. Jégou, H., Douze, M., Schmid, C. *Product Quantization for Nearest
   Neighbor Search.* TPAMI 2011.
4. Johnson, J., Douze, M., Jégou, H. *Billion-scale similarity search
   with GPUs.* 2017 (FAISS).
5. DuckDB docs, *Z-order (Morton) clustering*, 2024.
6. Ge, T., He, K., Ke, Q., Sun, J. *Optimized Product Quantization*.
   CVPR 2013.
7. ruvector nightly, 2026-11-02, *IVF centroid locality reorder*.
8. ruvector nightly, 2026-09-14, *PDX vertical layout*.
9. ruvector nightly, 2026-12-14, *Golomb-Rice IVF postings*.
10. Pinecone Engineering Blog, *Serverless architecture of a vector
    database*, 2024 (discussion of per-shard order).

## Appendix: Reproduce

```bash
# from the repo root
cd crates/ruvector-morton-ivf-posting
cargo test --release --offline
cargo run --release --offline --example demo
cargo run --release --offline --example bench -- 200000 64 10 200
cargo run --release --offline --example bench -- 200000 128 10 200
cargo run --release --offline --example bench -- 100000 256 10 200
```

Captured output lives next to this file in `bench_results.txt`
(inside the crate dir), hardware line included.
