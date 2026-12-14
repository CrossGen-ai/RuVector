# Golomb-Rice Coded IVF Posting Lists for ruvector

*Nightly research · 2026-12-14 · topic: `golomb-rice-ivf-postings`*

## Abstract

Inverted-file (IVF) vector indexes store a sorted list of vector IDs per
centroid. These lists dominate memory for large corpora and are the input
to every scan. ruvector already has several encoders — raw u32,
StreamVByte, PForDelta, Elias-Fano — each strong in one dimension.

This spike adds a **Golomb-Rice codec** that hits an underserved spot in
the design space: near-entropy compactness for geometric delta
distributions, trivial encoder, and append-friendly layout, at the cost of
slower bit-level decode. On a 1M-id / 1024-list benchmark it compresses to
**11.54 bits per ID** — 2.78× smaller than raw u32 and 25.7% smaller than
our StreamVByte-style varint — in under 300 lines of pure Rust with no
`unsafe` and no SIMD.

## SOTA survey

- **Rice 1979** (R. F. Rice, "Some practical universal noiseless coding
  techniques", NASA JPL Report 79-22) — the original Rice-k code; Rice is
  a special case of Golomb for `m = 2^k`.
- **Gallager & Van Voorhis 1975** — proved that for a geometric source
  `P(d) = (1−p) p^d`, the Golomb code with `m ≈ −log 2 / log p` is
  optimal. Mean-based k selection in this crate uses the standard
  simplification `k = ⌊log₂ μ⌋`.
- **Anh & Moffat 2005** ("Inverted index compression using word-aligned
  binary codes") — Simple-9/16; compared below.
- **Lemire & Boytsov 2015** ("Decoding billions of integers per second
  through vectorization") — SIMD-BP128 and FastPFor. These are the speed
  frontier; this spike is on the size side.
- **Pibiri & Venturini 2020** ("Techniques for inverted index
  compression", ACM Computing Surveys 53(6)) — surveys PEF, Simple-9,
  interpolative, Elias-Fano. Rice is noted as "simple but still
  competitive on small inputs".
- **Grossi et al. 2013** — interpolative coding; tighter than Rice but
  recursive decode. ruvector does not ship it today.
- **Moffat 2019** — "Compressing integer sequences", in *Encyclopedia of
  Algorithms*; good modern practitioner's overview.
- Competitor practice: **Milvus** uses raw u32 posting arrays per
  segment; **Qdrant** uses varint-delta on payload postings; **FAISS**
  IVF stores raw int32 IDs by default. None ship Golomb-Rice.

Takeaway: the slot "small, simple, append-friendly, near-entropy for
geometric sources" is empty in ruvector and empty in the leading
competitor products. That is the slot this crate fills.

## Proposed design

### Encoder

Given a sorted list `ids = [x₀, x₁, …, x_{n-1}]`:

1. Take first-difference deltas `d_i = x_i - x_{i-1}` (with `x_{-1} = 0`).
2. Pick `k = clamp(⌊log₂(x_{n-1} / n)⌋, 0, 31)` — Van Voorhis' rule using
   the mean delta estimate `span / n`.
3. For each `d`:  `q = d >> k`, `r = d & ((1<<k)-1)`. Write `q` zeros and
   one `1`-bit (unary quotient), then `k` raw bits of `r`.
4. Prefix the bitstream with a 5-byte header `[n : u32 LE][k : u8]`.

### Decoder

Mirror of the encoder: read `n` and `k` from the header, then for each
delta read the unary prefix (count zeros until a 1 bit), read `k` raw
bits, reconstruct `d = (q << k) | r`, and accumulate the running prefix
sum.

### Trait

```rust
pub trait PostingCodec {
    fn name(&self) -> &'static str;
    fn encode(&self, sorted_ids: &[u32]) -> Vec<u8>;
    fn decode(&self, bytes: &[u8]) -> Vec<u32>;
}
```

Three implementors: `RawU32` (baseline), `VarInt` (StreamVByte-style
1..4-byte varint on deltas, for a fair middle comparator), `GolombRice`.

## Implementation notes

- Pure Rust, no `unsafe`, no SIMD, no deps.
- Bit I/O is a 64-bit accumulator flushed byte-wise. `write_unary` emits
  in 32-bit blocks to keep the hot path short.
- `[workspace]` empty table so the crate is standalone and does not drag
  the full workspace in on `cargo build`.
- All three codecs share the `PostingCodec` trait so a future
  `ruvector-ivf` can select them at runtime.

## Benchmark methodology

- Synthetic IVF-shaped corpus: posting lists are 1000 IDs sampled
  (with dedup + sort) from a uniform `[0, span)` using an LCG with per-list
  seed. Two shapes:
  - 1M corpus · 1024 lists · ~1000 ids each · ~1.02M IDs total.
  - 10M corpus · 256 lists · ~10 000 ids each · ~2.56M IDs total.
- Encode / decode timed with `std::time::Instant` over 3 iterations each,
  dividing by iteration count to report per-run time. Decoded output and
  encoded byte counts are kept alive via `std::hint::black_box` to prevent
  the optimiser from eliding the work.
- Hardware: Apple Silicon, `cargo bench` (release profile, LTO off).
- Numbers below are from a single run of the shipped benchmark harness,
  reproducible with:
  `cargo bench -p ruvector-golomb-rice-ivf`
  (from inside the crate directory, since the crate is standalone).

## Results

### 1M IDs across 1024 lists

| Codec       | Bytes      | bits / ID | Encode (Mids/s) | Decode (Mids/s) |
|-------------|-----------:|----------:|----------------:|----------------:|
| raw_u32     |  4 093 812 |    32.000 |         2 358.6 |         9 838.3 |
| varint      |  1 988 603 |    15.544 |           419.4 |           669.1 |
| golomb_rice |  **1 476 256** | **11.539** |     123.3 |            50.2 |

### 2.56M IDs across 256 lists (denser)

| Codec       | Bytes      | bits / ID | Encode (Mids/s) | Decode (Mids/s) |
|-------------|-----------:|----------:|----------------:|----------------:|
| raw_u32     | 10 234 996 |    32.000 |         2 526.4 |         9 561.4 |
| varint      |  4 962 453 |    15.515 |           528.9 |           681.5 |
| golomb_rice |  **3 678 553** | **11.501** |     128.7 |            50.4 |

**Headlines:**
- Golomb-Rice is **2.78× smaller** than raw u32 and **25.7% smaller**
  than the varint baseline.
- Decode cost: ~50 Mids/s, roughly 13× slower than varint, driven by
  per-bit unary scanning. This is the expected trade; the roadmap
  section below names the fix (SIMD `clz`-based unary length).

## How it works (walkthrough)

Imagine an IVF posting list for a centroid that owns 1000 out of 1 000 000
vectors. Deltas between consecutive IDs are ~1000 on average — each takes
about 10 bits to describe. Raw u32 wastes 22 of its 32 bits per ID
encoding leading zeros. Varint rounds up to 1-byte or 2-byte boundaries,
so "deltas around 1024" always spend 2 bytes = 16 bits. Golomb-Rice with
`k ≈ 10` spends about 1 unary bit + 1 terminator + 10 raw bits ≈ 12 bits
on the typical delta and gracefully degrades (a few extra unary bits) on
the outliers. The information-theoretic limit for a geometric source with
mean 1000 is ≈ `log₂(1001) + log₂ e ≈ 11.42` bits — Rice at 11.54 sits a
hair above it.

## Practical failure modes

1. **Pathologically bursty deltas.** A list of mostly-small deltas with a
   handful of near-u32::MAX jumps blows up: each jump costs ~`q = 2²²`
   unary zeros. Mitigation (not in this spike): block-wise k and/or
   escape codes.
2. **Very short lists.** The 5-byte header is amortised across the list,
   so lists of < 20 IDs pay a heavy overhead; keep raw u32 as an option.
3. **Random access by position.** Rice is strictly sequential — no fast
   `nth()` without a skip index. Pair with `ruvector-ef-hnsw-adjacency`
   or a sparse prefix-sum table where random access matters.

## What to improve next

- **Per-block k.** One k per 128 or 256 deltas with a 1-byte k-header per
  block. Expect another 5–10% size win on real-world IVF where the delta
  distribution shifts along the list.
- **SIMD unary-length decode.** Use `clz`/`pext` to pull the full `q`
  out of a 64-bit word in one step; target ~300–500 Mids/s decode.
- **Interleaving with scan.** Hand decoded chunks straight into
  `ruvector-ivf-progressive-shortlist` so we only decode as far as the
  shortlist cutoff.
- **Trait-level integration** — wire `PostingCodec` into the IVF read
  path in `ruvector-pq-search` behind a config flag.

## Production crate layout (proposal)

If promoted out of research:

```
crates/ruvector-golomb-rice-ivf/
  src/
    lib.rs          — PostingCodec trait + three impls (this spike)
    block.rs        — per-block k adaption (future)
    simd.rs         — gated by `simd` feature (future)
  benches/gr_bench.rs
  examples/demo.rs
  tests/            — property tests via proptest (future)
```

Feature flags: `simd` (nightly only), `block` (per-block k).

## References

- R. F. Rice, *Some practical universal noiseless coding techniques*,
  JPL Pub. 79-22, 1979.
- R. G. Gallager & D. C. Van Voorhis, *Optimal source codes for
  geometrically distributed integer alphabets*, IEEE Trans. Inf. Theory
  21(2), 1975.
- V. Anh & A. Moffat, *Inverted index compression using word-aligned
  binary codes*, Information Retrieval, 2005.
- D. Lemire & L. Boytsov, *Decoding billions of integers per second
  through vectorization*, Software: Practice and Experience, 2015.
- G. E. Pibiri & R. Venturini, *Techniques for inverted index
  compression*, ACM Computing Surveys 53(6), 2020.
- A. Moffat, *Compressing integer sequences*, in *Encyclopedia of
  Algorithms*, Springer, 2019.
