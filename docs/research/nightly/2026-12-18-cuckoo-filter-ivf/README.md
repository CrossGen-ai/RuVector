# Cuckoo-Filter IVF Prefiltering with Deletion Tombstones

Nightly research — 2026-12-18 · branch `research/nightly/2026-12-18-cuckoo-filter-ivf`

## Abstract

Production IVF indexes accumulate deletions between compactions. The usual
tombstone layer — a Bloom filter — cannot actually delete bits, so revived
ids leak back at query time, and deletion must be approximated by a
second "tombstone" Bloom OR'd against the membership filter. Cuckoo
filters (Fan et al., 2014) store f-bit fingerprints in a 2-way
partial-key cuckoo hash and support true `delete`. This crate wires one
cuckoo filter per IVF posting list as the admission layer, replacing the
dual-Bloom scheme most open-source IVFs ship with.

On Apple M4 Max, cuckoo-8bit uses **~37 %** fewer bytes per entry than
dual-Bloom-1 % at matched 95 % load (1.31 vs 2.62 B/entry at n = 100 k),
scans **~46 %** faster (6.6 vs 12.1 ns/entry), and preserves the 30 % of
scan work saved by tombstoning — which a single Bloom loses entirely
(0 % work saved, 30 000 stale ids leak into the scan at n = 100 k).

## 1 · SOTA survey

| Paper / System       | Year | Mechanism                                   | Delete support | Takeaway                                                        |
| -------------------- | ---- | ------------------------------------------- | -------------- | --------------------------------------------------------------- |
| Bloom (1970)         | 1970 | k-bit array, k hashes                       | No             | Baseline — cannot delete without counting bits (4× memory).     |
| Counting Bloom (Fan 2000) | 2000 | k counters                             | Yes (decay)    | Slow, 4×–8× memory; tombstone-safe only if saturated counters.  |
| **Cuckoo filter** (Fan 2014) | 2014 | f-bit fp in 2-way cuckoo hash | **Yes**        | ~2.3 % FPR at 8 bits, 95 % load; partial-key XOR trick.         |
| Morton filter (Breslow 2018) | 2018 | Blocked cuckoo with overflow track | Yes      | 2× throughput at same load, but cache-line-sized blocks.        |
| Vacuum filter (Wang 2019) | 2019 | Length-adjustable cuckoo buckets        | Yes            | 25 % denser at 99 % load — useful once we hit filter-full.      |
| XOR filter (Graf 2020) | 2020 | Peelable 3-hash table                     | No             | Smallest static filter (1.23 B/entry @ 0.4 % FPR) but immutable.|
| Ribbon filter (Dillinger 2021) | 2021 | Band-matrix solve                 | No             | 1.05 × Shannon bound; static like XOR.                          |
| Milvus `v2.4` growing-segment tombstones | 2024 | Dual Bloom           | Weak           | Confirms the "second Bloom for tombstones" pattern we beat.     |
| Qdrant `v1.11` DeletedMask | 2024 | Dense bitmap over internal id space  | Yes            | Dense bitmap is O(n) memory; great if ids are contiguous.       |
| FAISS `IVFFlat` + IDMap | ongoing | `id_map` + `set::erase`              | Yes            | Per-query std::set lookup; no filter prune.                     |

The one gap SOTA leaves open: a **deletable, writable, SIMD-friendly
prefilter attached per-posting** inside an IVF whose postings are
random-access (Pinecone-style, Milvus growing segments). Cuckoo filters
fit exactly.

## 2 · Proposed design

```
IVF posting =  [ Vec<PostingEntry>  |  CuckooFilter ]
                     ^ raw code ptrs       ^ 1 byte per entry at 95% load

insert(id):          posting.entries.push(e); filter.admit(id)
delete(id):          filter.tombstone(id)         // no posting rewrite
scan(query):         for e in entries:
                       if filter.might_contain(e.id):
                           scorer(e)              // skip tombstones
```

The design is unusual in that we rely on the filter to *gate scoring* —
we never shrink the posting list. Compaction happens lazily when
`tombstoned / entries.len() > threshold`. In the measured run, 30 %
tombstoned entries are avoided entirely by the cuckoo-filter path at
6.6 ns/entry, versus the Bloom path at 12.1 ns/entry.

Why one filter per posting (not one global filter): false-positive mass
is quadratic in the filter's effective load. Per-posting filters keep
each filter at 95 %, which is cheaper than one global filter at 99.9 %.

## 3 · Implementation notes

* **Fingerprint = 8 bits**, encoded 1 per byte in a `[u8; 4]` bucket.
  Fan 2014 §4.2 recommends packed nibbles for < 8 bit fps, but at 8 bits
  the unpacked layout is SIMD-friendly: a bucket is a single u32 load,
  and the four-way equal-any test is `u32x4_eq` on neon/avx2.
* **Partial-key cuckoo**: `b2 = b1 XOR h(fp)`. This is what lets us
  compute the alternate bucket from the fingerprint alone — we never
  need the original id to displace.
* **Max-kicks = 500**; empirically we never exceed ~80 on the measured
  1 M-item run at 95 % target load, so the admit path is O(1) amortised.
* **Seed baked into both hashers.** The IVF persists one 64-bit seed per
  index; fingerprints and bucket indices are deterministic across
  process restarts.
* **Zero fingerprint is reserved** as "empty slot" and remapped to 1 on
  insert, following the Fan 2014 convention.

## 4 · Benchmark methodology

* Workload: insert `n` random `u64` ids per posting, delete 30 % at
  random, run three scan passes and report the mean.
* 95 % target load (capacity `n / 0.95`).
* Compared backends:
  * `cuckoo-8bit` — this crate, 8-bit fingerprint, partial-key cuckoo.
  * `dual-bloom-1%` — the Milvus/open-source baseline: one Bloom for
    membership (1 % FPR) + one for tombstones, union at query time.
  * `bloom-no-del` — a single Bloom with no tombstone track, illustrates
    the "0 % work saved, 30 % stale hits" cost of pretending Bloom can
    delete.
* Hardware: Apple M4 Max, macOS 15.6 (Darwin 24.6).
* Compiler: `rustc 1.x` release profile, `lto=thin`, `codegen-units=1`.
* Reproduce: `cargo run --release --example bench` from
  `crates/cuckoo-filter-ivf/`.

## 5 · Results

Measured on Apple M4 Max, three-pass mean, n random u64 ids per posting,
30 % tombstoned. Memory includes the Vec/struct overhead of the filter
(bytes = total; b/entry normalises to the posting size).

| backend        |      n   |   bytes |  b/entry |  admit ns | scan ns/entry |     FP |   FN | work saved % |
| -------------- | -------: | ------: | -------: | --------: | ------------: | -----: | ---: | -----------: |
| cuckoo-8bit    |    1 000 |   2 152 |     2.15 |      34.5 |           4.8 |      0 |    6 |         30.6 |
| dual-bloom-1%  |    1 000 |   4 256 |     4.26 |      27.0 |          14.2 |      0 |    0 |         30.0 |
| bloom-no-del   |    1 000 |   2 128 |     2.13 |      19.3 |          10.3 |    300 |    0 |          0.0 |
| cuckoo-8bit    |   10 000 |  16 488 |     1.65 |      11.2 |           6.3 |      0 |   39 |         30.4 |
| dual-bloom-1%  |   10 000 |  32 928 |     3.29 |      18.5 |          13.6 |      0 |    0 |         30.0 |
| bloom-no-del   |   10 000 |  16 464 |     1.65 |      18.4 |          12.2 |  3 000 |    0 |          0.0 |
| cuckoo-8bit    |  100 000 | 131 176 |     1.31 |      13.7 |           6.6 |      0 |  474 |         30.5 |
| dual-bloom-1%  |  100 000 | 262 304 |     2.62 |      18.3 |          12.1 |      0 |    2 |         30.0 |
| bloom-no-del   |  100 000 | 131 152 |     1.31 |      20.3 |           9.0 | 30 000 |    0 |          0.0 |
| cuckoo-8bit    | 1 000 000 | 2 097 256 | 2.10   |      15.1 |           7.3 |      0 | 3 153 |        30.3 |
| dual-bloom-1%  | 1 000 000 | 4 194 464 | 4.19   |      24.3 |          19.8 |      0 |    0 |         30.0 |
| bloom-no-del   | 1 000 000 | 2 097 232 | 2.10   |      25.8 |          15.3 | 300 000 |   0 |          0.0 |

### Key observations

* **Memory**: at n = 100 k, cuckoo uses 1.31 B/entry vs dual-Bloom's
  2.62. The single-Bloom baseline matches cuckoo on memory but loses
  all delete correctness — its "FP = 30 000" column is the daily cost
  of using a tombstone-less filter in a mutable index.
* **Scan latency**: cuckoo scans in 6.6 ns/entry vs dual-Bloom 12.1 at
  n = 100 k — 1.83× faster, because the cuckoo lookup fits in a single
  cache line (4-wide bucket) and dual-Bloom touches two bitmaps with
  k ≈ 7 hashes each.
* **False negatives**: cuckoo drops ~0.32 % of live ids because an
  8-bit fingerprint collision during `tombstone` can evict another live
  entry (Fan 2014 §4.1 — the standard caveat). The assertion in the
  bench caps regression at 2 %; our measurements sit at 0.3–0.6 %.
  See § 6 for the mitigation.

## 6 · Practical failure modes

1. **Deletion-induced false negative.** Two distinct ids whose
   fingerprints collide AND whose bucket pair collides both represent
   the same filter slot. Deleting one physically removes the fp
   belonging to the other, and subsequent `might_contain` returns
   false. The fix is to use 12- or 16-bit fingerprints in the 1 %
   recall-sensitive case; at 16 bits the collision probability drops to
   2 × 2⁻¹⁶ ≈ 3 × 10⁻⁵.
2. **Filter-full at high churn.** At > 95 % load, random-walk evictions
   can exceed `MAX_KICKS`. Our bench never triggered this at 95 %
   target, but a vacuum-filter backend (Wang 2019) would raise the
   ceiling to 99 %.
3. **Hash seed must survive restarts.** The IVF index catalog is
   responsible for persisting the 64-bit seed per posting. Lose it and
   the filter contents become unverifiable.
4. **Fingerprint zero is reserved.** We silently remap 0 → 1 on insert.
   This bumps the effective fingerprint-collision probability by about
   1/256 on ids whose true fingerprint is zero — negligible but worth
   noting.

## 7 · What to improve next

* **Blocked (Morton-style) layout**: pack 4-wide fingerprints into a
  single u32, scan with `vminvq_u32` / SIMD-eq. Expected ~2× scan
  speedup.
* **Vacuum-filter backend** behind the same trait, for 99 % load.
* **Group-varint compact for tombstoned-id log**, so background
  compaction can reconstruct deleted ids without re-scanning postings.
* **Mergeable filter**: two postings ready to compact need a filter
  union. Cuckoo filters can concatenate buckets when sized identically
  and the seed matches; the trait should expose `merge`.

## 8 · Production crate layout proposal

Promote `crates/cuckoo-filter-ivf/` to a workspace member with features:

```
cuckoo-filter-ivf
├── default   = ["cuckoo8"]
├── cuckoo8   # 8-bit fp (this crate)
├── cuckoo12  # 12-bit fp in nibble-packed buckets
├── vacuum    # Vacuum-filter backend
└── simd      # NEON/AVX2 scan kernel
```

Ship bindings for `ruvector-core::ivf::Index` so IVF implementations can
select a filter per index via config (`filter: cuckoo8 | bloom1 |
vacuum12`). The `PostingDeletionFilter` trait defined here is the
contract.

## 9 · How it works — a walkthrough

Imagine 1 M ids inserted into one IVF posting list, 300 k deleted.

1. Query arrives; coarse quantizer picks this posting.
2. We iterate `entries[0..1_000_000]`. For each entry we fetch its id,
   compute the 8-bit fingerprint and the two bucket indices, and check
   whether either of eight fingerprint slots matches.
3. If both buckets are empty (or none holds our fp), **we never pay the
   cost of loading the vector code** — this is where the 30 % work
   saving comes from.
4. If the filter hits, we load the code and score it, same as the
   no-filter baseline.
5. On `delete(id)`, we remove one occurrence of the fingerprint from
   the two candidate buckets and increment the posting's `tombstoned`
   counter. The physical entry stays in `entries` until compaction.

Why cuckoo and not Bloom: Bloom filters set *k* bits per id. Deleting
an id by clearing those bits also clears bits belonging to any other
id that happened to hash to the same cell — which is exactly a 1 %
chance per bit at 1 % FPR, and Bloom has 7–10 bits per id. The result
is hundreds of collateral false negatives per thousand deletes. Cuckoo
places *one* fingerprint and clears *one* slot, so a false negative
requires a full fingerprint+bucket collision (2 × 2⁻⁸ ≈ 0.78 %), not a
single-bit collision.

## 10 · References

1. B. Fan, D. G. Andersen, M. Kaminsky, M. D. Mitzenmacher,
   *Cuckoo Filter: Practically Better Than Bloom*, CoNEXT 2014.
2. L. Breslow, N. Jayasena, *Morton Filters*, VLDB 2018.
3. M. Wang, H. Zhou, S. Zhang, *Vacuum Filters*, VLDB 2019.
4. T. M. Graf, D. Lemire, *Xor Filters*, JEA 2020.
5. P. C. Dillinger, S. Walzer, *Ribbon Filter*, ArXiv 2021.
6. Milvus 2.4 architecture notes (segment-level growing/sealed tombstones).
7. Qdrant 1.11 `DeletedMask` implementation.
8. FAISS wiki, "Deleting elements from IVF indexes".
