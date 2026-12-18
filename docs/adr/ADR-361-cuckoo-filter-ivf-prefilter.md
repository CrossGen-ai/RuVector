# ADR-361: Cuckoo-filter IVF posting-list prefilter with deletion tombstones

Status: Proposed — nightly research, 2026-12-18
Branch: `research/nightly/2026-12-18-cuckoo-filter-ivf`
Related: ADR-354 (RVF strict policy), the long-running IVF gist series.

## Context

RuVector's IVF-family indexes (ruvector-core IVF, per-cluster-sq-ivf, the
rvforge posting-list layer) all accumulate deletions between
compactions. Today the tombstone layer is one of:

1. **Dual Bloom** — one Bloom for membership plus a second for
   tombstones, AND'd negatively at query time. This is the most common
   open-source pattern (Milvus growing segments, early Qdrant).
2. **Dense bitmap** — a per-segment bitmap indexed by the internal
   contiguous id (current Qdrant `DeletedMask`). Correct but O(n)
   memory; only fits when ids are dense.
3. **Set-of-deleted-ids** — a `HashSet<u64>` or `std::set<id>` checked
   per entry (FAISS IDMap). Correct but unfiltered: every posting entry
   pays the hash-lookup cost.

None of these supports a *deletable* filter that both skips tombstoned
entries AND prefilters the full scan. Running the measured bench in
this branch shows that dual-Bloom-1 % costs **2.62 B/entry** and
**12.1 ns/entry** at n = 100 k, which is both the admission lookup and
the tombstone lookup — twice the work a single filter would do.

## Decision

Introduce a new crate `cuckoo-filter-ivf` exposing a
`PostingDeletionFilter` trait and three reference backends — cuckoo
(8-bit fp), dual-Bloom, and single-Bloom (as a correctness-loss
baseline). IVF implementations opt into cuckoo filters per posting
list; the trait guarantees:

* O(1) `admit(id)`, O(1) `tombstone(id)`, O(1) `might_contain(id)`.
* Delete support: `tombstone` actually clears the filter slot (Bloom
  cannot do this; the dual-Bloom scheme approximates it with a second
  filter).
* Persistence: deterministic across process restarts via a per-index
  64-bit seed held by the index catalog.
* Bytes accounted via `bytes()`, so the catalog can enforce a memory
  budget per posting.

The default backend is cuckoo-8bit. Dual-Bloom stays available for
callers whose false-negative tolerance is zero (cuckoo has a Fan-2014
2×2⁻ᶠ delete-collision rate: 0.3 % at 8 bits in our measurements, 3 ×
10⁻⁵ at 16 bits).

## Consequences

* **Memory**: dual-Bloom callers who switch save ~37 % of filter memory
  at matched 95 % load. Postings with large churn (1 M-entry segments)
  save ~2 MiB per posting.
* **Latency**: scan paths get ~1.83× faster at n = 100 k, with the
  improvement growing at larger n (cuckoo's single-bucket load fits one
  cache line; dual-Bloom touches two bitmaps with k ≈ 7 hashes).
* **Recall**: callers pay the Fan-2014 delete-collision rate. Any index
  whose SLA forbids any FN must either stay on dual-Bloom or move to
  the 16-bit fingerprint variant (ADR-361 § future work).
* **Operational cost**: one 64-bit seed per posting must be persisted
  by the IVF catalog. No other on-disk format changes.
* **Reversibility**: the trait is opt-in; existing dual-Bloom users can
  stay on dual-Bloom until they decide.

## Alternatives considered

* **Morton filters** (blocked cuckoo) — potentially 2× throughput but
  cache-line-sized blocks complicate the small-posting-list case.
  Deferred until the base cuckoo backend is shipped and measured in
  the real IVF integration.
* **Vacuum filters** (length-adjustable buckets) — 25 % denser at 99 %
  load, but require a more complex insert path and are harder to make
  SIMD-friendly. Deferred to a follow-up ADR.
* **XOR / Ribbon filters** — smallest known static filter (1.05–1.23
  B/entry), but static (no insert, no delete). Would only fit sealed
  segments, not growing ones. Out of scope here.
* **Stay on dual-Bloom** — rejected because the measured scan cost is
  ~1.83× cuckoo and the memory cost is 2×.
* **Dense bitmap everywhere** — rejected: it degenerates to O(n) when
  the posting's ids are not contiguous (the common case once
  cross-segment merges land).

## References

* Fan, Andersen, Kaminsky, Mitzenmacher. *Cuckoo Filter: Practically
  Better Than Bloom*. CoNEXT 2014.
* Research doc: `docs/research/nightly/2026-12-18-cuckoo-filter-ivf/README.md`.
* Reference crate: `crates/cuckoo-filter-ivf/`.
* Reproduce: `cd crates/cuckoo-filter-ivf && cargo run --release --example bench`.
