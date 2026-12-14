# ADR-361: Golomb-Rice coded IVF posting lists

## Status
Proposed — research spike landed as `crates/ruvector-golomb-rice-ivf`.

## Context

ruvector already ships several IVF posting-list encoders: raw u32 lists,
StreamVByte on deltas (`ruvector-streamvbyte-hnsw-adjacency` for adjacency,
analogous trick in `ruvector-ef-ivf-posting`), PForDelta
(`ruvector-ivf-pfor-postings`), and Elias-Fano (`ruvector-ef-ivf-posting`).
Each wins a different cell: StreamVByte decodes fast but is loose on size,
PFor is tight but has exception overhead at small block sizes, Elias-Fano is
the smallest asymptotically but awkward to reorder and expensive to update.

A gap in the lineup: a **codec that is as cheap to produce as varint and
near-information-theoretically compact for geometric delta distributions**,
without the block-size tuning of PFor or the two-level structure of
Elias-Fano. Golomb-Rice fills it. For deltas distributed geometrically with
mean `μ`, the Rice code with parameter `k = ⌊log₂ μ⌋` is within ~0.03
bits/symbol of the entropy bound, and encode/decode use only shifts,
leading-zero counts, and bit I/O — no exception lists, no permuted layout.

## Decision

Add `crates/ruvector-golomb-rice-ivf` with a `PostingCodec` trait and three
concrete encoders: `RawU32`, `VarInt`, `GolombRice`. The Golomb-Rice encoder
picks `k` from the list's mean delta (Gallager–Van Voorhis rule) and stores
it in a 5-byte header `[n:u32][k:u8]` followed by the packed bitstream
(unary quotient + k raw remainder bits per delta).

Scope boundaries:

- Research-tier crate, standalone workspace (`[workspace]` empty table) to
  avoid pulling the entire ruvector workspace into its release matrix.
- Static k per list — no per-block retuning in this spike; left to the
  roadmap.
- Pure Rust, no `unsafe`, no SIMD; the point is the code structure, not
  peak throughput. SIMD unary-length decode is a known follow-on
  (see Lemire's `simdcomp` for the technique).

## Consequences

Positive:

- **2.78× smaller than raw u32, ~26% smaller than varint** on a 1M-id /
  1024-list IVF shape (real `cargo bench` numbers, see research doc).
- Simpler code path than PFor (no exception list) and smaller header than
  Elias-Fano (no upper-bits array).
- Easy to append-update: a new id becomes one more `(q, r)` pair at the
  tail without touching prior bits.

Negative:

- **Decode is slower than varint** (~50 Mids/s vs ~670 Mids/s in this
  implementation) because unary scanning walks one bit at a time. For
  recall-sensitive, scan-cold postings this is a good trade; for hot
  shortlist code paths, prefer `ruvector-streamvbyte-hnsw-adjacency`.
- One `k` per list means lists with mixed-density regions pay for the
  tail of the delta distribution everywhere.

## Alternatives considered

1. **Interpolative coding (Moffat–Stuiver).** Tighter than Rice on some
   distributions, but decode is recursive and branch-heavy; code size and
   cache behaviour hurt on short lists. Rejected for first spike.
2. **Simple-9 / Simple-16.** Fixed-width-per-word packing; competitive on
   speed but strictly weaker on size at the delta distributions we see.
3. **Elias-Fano (already in tree).** Smaller asymptotically for very
   dense lists, but requires a sorted append-only layout; Rice is kinder
   to IVF lists that get re-sorted after inserts.
4. **ANS / rANS (`ruvector-rans-pq`).** Closer to entropy than Rice, but
   needs a modelled probability table per list; too heavy for raw IDs.

## Roadmap

- Per-block k adaption (one k per 128 or 256 deltas).
- SIMD-accelerated unary length via `pext`/`clz`-pattern tables.
- Interop with `ruvector-ivf-progressive-shortlist` so a progressive scan
  decodes only the prefix of each list it actually needs.

## References

See `docs/research/nightly/2026-12-14-golomb-rice-ivf-postings/README.md`.
