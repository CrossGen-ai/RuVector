# ADR-361 — Bloom-Join Shortlist Deduplication for Multi-Probe IVF

* **Status:** Proposed (research PoC, not yet in production path)
* **Date:** 2026-12-06
* **Crate:** `crates/ruvector-bloom-join-dedup`
* **Branch:** `research/nightly/2026-12-06-bloom-join-ivf-dedup`
* **Related:** ADR-357 (IVF search core), ADR-359 (e-means shared clustering)

## Context

Multi-probe IVF with SOAR-style spill places every vector in `spill`
posting lists. At query time, walking `nprobe` lists yields a stream
of candidate ids that contain real duplicates (spill of 3 produces
~22 % duplicates in our 200 K / 512-list synthetic workload). The
shortlist must be deduplicated before rerank. Today, ruvector uses an
ad-hoc `HashSet<u32>` in each IVF-based crate, duplicated across
`ruvector-ivf-progressive-shortlist`, `ruvector-pq-adc-early-abandon`,
and `ruvector-spann`. Each allocates per query and never shares a
touched-id reset path.

No prior ADR picks an explicit dedup contract, so library authors
default to `HashSet`, paying ~24 B/entry in memory and ~15 % CPU
overhead against the available alternatives.

## Decision

Introduce a single `Deduplicator` trait with three in-crate
back-ends, pick a sensible default per deployment, and route every
IVF-family crate through it.

```rust
pub trait Deduplicator {
    fn reset(&mut self);
    fn observe(&mut self, id: u32) -> bool;
    fn name(&self) -> &'static str;
    fn memory_bytes(&self) -> usize;
}
```

| Back-end      | When to pick it                                               |
|---------------|---------------------------------------------------------------|
| `HashSetDedup`| Low-nprobe (<16) ad-hoc code paths; non-performance-critical  |
| `SortDedup`   | Default for ruvector-ivf / pq-adc / spann; wins on throughput |
| `BloomDedup`  | Memory-constrained (edge, WASM, mobile); recall tolerance ≥99 %|

The default in `IvfConfig` becomes `shortlist_strategy = Auto`:
`SortDedup` when `universe * 1/8 B < L2 cache budget`, else
`BloomDedup`.

### Rationale

The 2026-12-06 benchmark (Apple M4 Max, `rustc 1.98.1`) shows:
* **SortDedup is 13–20 % faster** than HashSet across `nprobe ∈ [8,128]`
  on the full search pipeline, and **3.5 × faster** on the isolated
  dedup cost.
* **BloomDedup uses 8–10 × less memory** than HashSet at the design
  FPR of 1 %, and matches exact recall@1 (1.000) in every tested
  configuration.
* **HashSet is Pareto-dominated** by SortDedup on speed and by
  BloomDedup on memory.

## Consequences

**Positive**
* One code path for dedup across every IVF family crate; fewer
  per-query allocations.
* Memory footprint of the shortlist shrinks by ~10 × on edge
  deployments, which matters for the WASM and iOS targets.
* Benchmarks become comparable across crates — same trait, same
  reset semantics, same `observe` return.

**Negative**
* `SortDedup` needs `universe: u32` (index size) at construction;
  crates that treat the index as streaming (`ruvector-streaming-qng`)
  need to over-size the bitmap or fall back to Bloom.
* `BloomDedup` is probabilistic — callers that rely on exact unique
  counts (e.g. the receipt system in ADR-receipt-batch-fill-latency)
  must use `SortDedup`.
* One more trait object in the hot loop. Monomorphised generics keep
  the overhead at zero but the first time a crate is exposed to
  dynamic dispatch (e.g. via `Box<dyn Deduplicator>`), expect ~5 %
  regression. Mitigation: library APIs stay generic; CLI /
  user-exposed APIs box.

## Alternatives considered

1. **Per-crate `HashSet` (status quo).** Rejected on memory and speed.
2. **Global bitmap sized to the index.** Rejected because the reset
   cost dominates at low `nprobe` unless the touched-id stack is also
   kept — at which point we have `SortDedup`.
3. **`FxHashSet` / `ahash`.** Shaves ~10 % off HashSet but still a
   hash table; strictly worse than `SortDedup` on this workload.
4. **Cuckoo filter.** Smaller than Bloom at high FPR but 2–3 × slower
   on insert (Lang 2019). Wrong trade-off for the query-time dedup
   slot, which is insert-heavy.
5. **Register-blocked Bloom (Lang 2019).** Promising — single 64-bit
   register instead of a 64-byte block, 2 probes. Deferred to a
   follow-up ADR because the recall analysis needs a careful study on
   SIFT1M / Deep1B.

## Follow-up work

* Wire `Deduplicator` into `ruvector-ivf-progressive-shortlist` and
  measure end-to-end latency on SIFT1M.
* Add SIMD block-load (arm64 `vld1q_u64_x4`, x86_64 `_mm256_load_si256`).
* Register-blocked Bloom variant for recall-tolerant deployments.
* Evaluate hybrid (SortDedup → BloomDedup handoff) for billion-scale
  streaming cases.

## Receipts

* Research write-up: `docs/research/nightly/2026-12-06-bloom-join-ivf-dedup/README.md`
* PoC crate: `crates/ruvector-bloom-join-dedup/`
* Benchmark harness: `cargo run --release --example bench`
* Correctness: `cargo test --release` (8 tests pass, incl. recall
  tracking between exact and Bloom back-ends)
