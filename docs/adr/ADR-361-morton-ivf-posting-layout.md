# ADR-361: Morton (Z-Order) IVF Posting Layout

- **Status:** Proposed (nightly research PoC)
- **Date:** 2026-12-15
- **Related:** ADR-296/297 (turboquant codec plane), nightly
  2026-11-02 (ivf-centroid-locality-reorder), 2026-09-14
  (pdx-vertical), 2026-12-14 (golomb-rice-ivf).
- **Crate:** `crates/ruvector-morton-ivf-posting`
- **Research doc:**
  [docs/research/nightly/2026-12-15-morton-ivf-posting-layout/README.md](../research/nightly/2026-12-15-morton-ivf-posting-layout/README.md)

## Context

IVF posting lists in RuVector (and in FAISS, Milvus, Qdrant, Weaviate,
LanceDB) store vectors in **insertion order**. Scan kernels walk the
posting linearly; downstream delta compressors, early-abandon scans,
and prefetch-aware loops all *assume* "the next row is probably
similar" without the data layout guaranteeing it.

Z-order (Morton) curves are a 60-year-old technique for turning
multi-dimensional space into a 1-D order that preserves spatial
locality. DuckDB, Snowflake and modern analytics engines use Z-order
"cluster-by" for min/max skipping. The equivalent transformation on
IVF postings is not yet standard in any mainstream vector database.

Nightly research already covers *between-posting* reordering
(centroid locality), *column-major* storage (PDX), and *posting
compression* (Golomb-Rice, StreamVByte, Elias-Fano). It does **not**
cover *within-posting row ordering*.

## Decision

Introduce a **`PostingLayoutStrategy`** trait with three
implementations at build time:

- `RandomStrategy` — insertion order (current behavior, baseline).
- `CentroidDistanceStrategy` — sort by `||v − c||²` (cheap radial
  order; good initial τ for early abandon).
- `MortonStrategy { cfg: MortonConfig }` — Morton (Z-order) code of
  the first `n_dims_used` coordinates at `bits_per_dim` bits each
  (default: 4 × 16 = 64 bits).

Reordering is applied **once at build time**; the on-disk and
in-memory scan APIs are unchanged. Reordering is opt-in behind a
Cargo feature when integrated upstream (`morton-layout`).

The nightly PoC lives as a standalone crate (`crates/ruvector-morton-ivf-posting`)
with its own workspace to keep the enormous parent workspace out of
the dependency graph for quick iteration.

## Consequences

**Positive**

- Deterministic ~2.4–2.6× reduction in mean row-to-row L2 distance
  inside each posting, measured on a 3-mode Gaussian mixture at
  d ∈ {64, 128, 256}, n ∈ {100k, 200k}. See research doc for full
  numbers.
- **Zero recall change** (100% top-k agreement with insertion order
  across all tested dimensions; reordering is a permutation, scan
  kernel is order-independent).
- **Composes with downstream nightlies**: Golomb-Rice IVF postings,
  StreamVByte HNSW adjacency, delta-encoded residual compressors all
  benefit from tighter neighbour deltas.
- Build-time only; no runtime cost after posting is laid out.
- Standalone crate, standalone workspace, ~800 LoC, 8 passing unit
  tests, two runnable `cargo run --release` examples.

**Negative**

- On Apple-Silicon-class OoO CPUs, bare full-scan latency on f32 rows
  is memory-bandwidth-bound and **not** meaningfully faster with
  Morton order alone. Timing wins here come from *downstream* kernels
  (early-abandon, compressed postings, ADC with residual delta).
- Early-abandon scan speedup is scan-kernel-dependent: 1.09–1.11× at
  d=64 but a *regression* at d≥128 with our 16-chunk partial-L2 —
  owed to chunking overhead, not to the ordering.
- Build-time only: online inserts drift away from Morton order and
  need periodic rebuild.
- With only 4 bits/dim and 16 dims, ties are common; intra-tie order
  is undefined and may differ run-to-run under parallel sort.

**Neutral**

- Expected real win materializes when Morton is **composed** with
  delta/entropy encoders, not standalone. Bench this in follow-up.
- A one-rotation OPQ-style preconditioner likely improves Morton's
  coherence by another 1.5–2× (rotation aligns high-variance
  directions with early Morton bits). Deferred.

## Alternatives Considered

1. **Hilbert curves.** Stronger locality guarantees at bit-plane
   boundaries (no Z-jumps) but ~10× more complex encoder. Deferred.
2. **Learned permutation** (e.g., TSP/Christofides over row pairs).
   Produces strictly better adjacency but is O(n² log n) at build
   time; unusable for 10M-row postings.
3. **Centroid-distance only.** Simple 1-D radial order; already
   partially helps early abandon (1.9× at d=64 vs Morton's 1.1×) but
   adjacency metric improves only 1.2× vs random (Morton: 2.6×). Kept
   as a comparison baseline, not a replacement.
4. **Random shuffle with fixed seed.** Deterministic but gains
   nothing; serves only as a reproducibility knob for A/B tests.
5. **PCA-rotated Morton** (OPQ-style preconditioner). Strongest
   nightly-scale option; deferred to a follow-up because the
   rotation matrix per posting is non-trivial additional state.
6. **Block-Morton** (reorder 16-row blocks, free intra-block).
   Preserves ADC/FastScan lane alignment at the cost of some
   adjacency. Recommended as the production integration path.

## Implementation Checkpoints

- [x] Nightly PoC crate compiles `cargo build --release`.
- [x] 8/8 unit tests pass.
- [x] Demo verifies 100% top-k agreement.
- [x] Bench harness produces real numbers at 3 dimensions.
- [x] Adjacency metric computed and reported.
- [ ] Integrate as opt-in `morton-layout` feature in
      `crates/ruvector-core` (follow-up).
- [ ] Compose with Golomb-Rice posting codec, measure size reduction.
- [ ] PCA-rotated variant (follow-up ADR).
- [ ] Block-Morton variant (follow-up ADR).

## Risks

- Scope creep into the full IVF rebuild path. Mitigation: keep PoC
  isolated, integrate behind a feature flag.
- Build-time cost on very large postings (sort by u64 is O(n log n)
  but highly parallelizable; not measured here).
- Observed early-abandon regression at d≥128 is in the scan kernel,
  not the layout; fix independently before claiming a Morton
  "speedup" in production.
