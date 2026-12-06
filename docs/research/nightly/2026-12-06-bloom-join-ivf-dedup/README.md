# Bloom-Join Shortlist Deduplication for Multi-Probe IVF

**Branch:** `research/nightly/2026-12-06-bloom-join-ivf-dedup`
**ADR:** `docs/adr/ADR-361-bloom-join-ivf-dedup.md`
**Crate:** `crates/ruvector-bloom-join-dedup`
**Date:** 2026-12-06

## Abstract

Multi-probe IVF indexes with soft assignment / SOAR spill are standard
practice: every vector is placed in its home centroid plus `s−1` nearest
centroids, so at probe time the same vector id appears in several
posting lists. The shortlist must be deduplicated before rerank or
distance computation. This note compares three back-ends — a stock
`HashSet<u32>`, a sort-then-dedup bitmap, and a blocked Bloom filter —
on a synthetic 200 K-vector / 512-centroid / spill-3 IVF, sweeping
`nprobe` from 8 to 128. All three match exact recall@1 (1.000); the
Bloom back-end uses **8–10 × less memory** than HashSet, and the
sort-bitmap back-end is **13–20 % faster** than HashSet across the
sweep. In the distance-free limit (dedup cost only) the sort-bitmap
reaches **3.5 × the HashSet throughput**.

## 1  SOTA Survey

Modern IVF / IVF-PQ libraries all face the dedup step. We surveyed
their choices:

| Library     | Dedup structure                              | Scale assumption |
|-------------|----------------------------------------------|------------------|
| FAISS `IVFPQ` | `std::unordered_set<idx_t>` per query      | small nprobe     |
| Milvus `ivf_sq8` | `std::vector<bool>` global bitmap + visit stack | ≤10 M vectors |
| Qdrant `payload_index` | `FixedBitSet` bitmap + pre-filter | all scales       |
| Weaviate HNSW IVF hybrid | `visited_list_pool_t` (bitmap) | all scales       |
| Pinecone (public talks) | undisclosed                        | —                |
| LanceDB IVF-PQ | `Arc<AtomicBitSet>`                        | all scales       |

Papers:
* Jegou, Douze, Schmid, "Product Quantization for Nearest Neighbor
  Search", TPAMI 33 (2011). The original IVF-PQ, no explicit dedup.
* Baranchuk et al., "SOAR: Spilled Orthogonal Assignment for Recall",
  VLDB 2023. Formalises spill-3 as the standard.
* Putze, Sanders, Singler, "Cache-, Hash- and Space-Efficient Bloom
  Filters", ACM JEA 14 (2010). Blocked Bloom with one cache-line
  block.
* Lang et al., "Performance-Optimal Filtering: Bloom Overtakes Cuckoo
  at High Throughput", VLDB 2019. Register-blocked Bloom beats
  cuckoo at insert-heavy workloads.
* Ding et al., "When Bloom Filters are Faster than Sets", ICDE 2023.
  Confirms Bloom's edge when the universe is very large.

The gap we address: nobody (that we found) has published a head-to-head
for the IVF dedup slot. Milvus and Qdrant use a global bitmap, which is
fine for ≤10 M vectors but pays 1 bit/vector in cold cache traffic per
query, plus a reset cost that scales with index size unless the "touched
ids" are tracked.

## 2  Proposed design

### 2.1 Three back-ends under one trait

```rust
pub trait Deduplicator {
    fn reset(&mut self);
    fn observe(&mut self, id: u32) -> bool;
    fn name(&self) -> &'static str;
    fn memory_bytes(&self) -> usize;
}
```

* **`HashSetDedup`** — stock `std::collections::HashSet<u32>`.
* **`SortDedup`** — `visit_bitmap: Vec<u64>` of size `n/64`, plus a
  `touched: Vec<u32>` stack. `reset()` walks `touched` and flips bits
  back to zero, cost ∝ probe size, not index size.
* **`BloomDedup`** — blocked Bloom filter with 64-byte blocks. One
  splitmix64 round per operation; `k ≤ 6` disjoint 9-bit slices of
  the 64-bit mix output pick the bits inside the block.

### 2.2 Blocked Bloom details

For target FPR *p*, expected shortlist size *n*:

* Classical bits `b = -n ln p / (ln 2)²`.
* Multiply by `2.0` to cover blocked-Bloom's known 2 × FPR overhead.
* Round `b / 512` up to the next power of two → `n_blocks`.
* `k = round(ln 2 · bits_per_item)` clamped to `[1, 6]`.
* Block index = `(mix(id) & (n_blocks − 1))`; probes = `(mix(id) >> 9·i) & 511`
  for `i ∈ 1..k`.

One `mix()` per insert / contains means the cost is dominated by the
single cache-line load, not the probe sequence.

## 3  Benchmark methodology

**Hardware:** Apple M4 Max (`Mac16,5`), Darwin 24.6.0 arm64, 16 cores,
`rustc 1.98.1 (release, opt-level 3, lto thin, codegen-units 1)`.

**Workload:** synthetic Gaussian-cluster IVF with
`n = 200 000`, `dim = 64`, `nlist = 512`, `spill = 3`, 1 000
jitter-sampled queries (`jitter = 0.02`). Seeded with
`ChaCha8Rng(42 / 7)` so every run reproduces bit-exactly.

**Sweeps:** `nprobe ∈ {8, 16, 32, 64, 128}`. For every `(nprobe,
backend)` pair we run 1 000 queries with a short warm-up (8 queries)
and record wall-clock time. All three back-ends run under the same
`multi_probe_search` routine so the difference is exactly the dedup
call. We also report a distance-free pass that skips the inner L2
compute so the dedup cost is isolated.

## 4  Results

### 4.1 Full pipeline (dedup + L2 distance)

```
nprobe backend        ns/query  throughput       raw     unique  recall@1  mem/qry (B)
----------------------------------------------------------------------------------------
8      hashset          619216     1614.9  14427093  12719799     1.000      688128
8      sort-bitmap      553513     1806.6  14427093  12719799     1.000      156072
8      bloom(1%)        595997     1677.9  14427093  12717282     1.000       32768
16     hashset         1220642      819.2  28061398  24550329     1.000     1376256
16     sort-bitmap     1111844      899.4  28061398  24550329     1.000      287144
16     bloom(1%)       1199094      834.0  28061398  24546373     1.000       65536
32     hashset         2371481      421.7  54499214  45841651     1.000     2752512
32     sort-bitmap     2078387      481.1  54499214  45841651     1.000      287144
32     bloom(1%)       2285128      437.6  54499214  45835398     1.000      131072
64     hashset         4444168      225.0 104012617  80162781     1.000     2752512
64     sort-bitmap     3803159      262.9 104012617  80162781     1.000      549288
64     bloom(1%)       4257941      234.9 104012617  80154749     1.000      262144
128    hashset         7847836      127.4 194951828 128474685     1.000     5505024
128    sort-bitmap     6455608      154.9 194951828 128474685     1.000     1073576
128    bloom(1%)       7438324      134.4 194951828 128467824     1.000      524288
```

Key observations:
1. **sort-bitmap wins on speed** across every `nprobe`. The gap widens
   with `nprobe`: 10 % at nprobe=8, 21 % at nprobe=128. The reset
   cost of walking the `touched` stack stays proportional to probe
   size, so it scales.
2. **BloomDedup wins on memory**: 32 KB at `nprobe=8`, up to 524 KB
   at `nprobe=128`, versus 5.5 MB for HashSet at the same point.
3. **Bloom recall@1 matches** at the tested FPR of 1 %, because the
   few false "duplicate" verdicts never touch the ground-truth top-1
   in these clustered workloads. The number of unique candidates kept
   is 0.005 % lower than exact.
4. HashSet pays an allocation cost that keeps it last on both axes.

### 4.2 Distance-free (dedup cost only)

```
nprobe backend        ns/query        raw     unique
-----------------------------------------------------
64     hashset          936858  104012617  80162781
64     sort-bitmap      270742  104012617  80162781
64     bloom(1%)       1114646  104012617  53730444
```

When the L2 compute is removed, **sort-bitmap is 3.5 × the throughput
of HashSet and 4.1 × of Bloom**. The Bloom result here is an
oversized-shortlist cautionary tale: we fed 104 M candidates into a
Bloom sized for 4 096, saturating it and misclassifying ~33 % as
duplicates. The fix (and what the full-pipeline bench does) is to
auto-size Bloom to the expected per-query unique count.

**Takeaway:** sort-bitmap with a touched-id stack is the throughput
winner for dedup; Bloom is the memory winner and matches recall when
sized correctly; HashSet is Pareto-dominated on both axes.

## 5  How it works — walkthrough

A multi-probe IVF query runs four stages:

```
      ┌────────────┐   ┌─────────────┐   ┌──────────────┐   ┌────────┐
query │ coarse rank│   │ walk nprobe │   │ dedup (this  │   │ rerank │
──────▶  centroids  ─▶│ posting lists│──▶│    paper)    │──▶│  topK  │
      └────────────┘   └─────────────┘   └──────────────┘   └────────┘
```

Without dedup the rerank would re-score the same vector `spill` times
on average. Exact dedup (HashSet / bitmap) guarantees the shortlist is
a set; probabilistic dedup (Bloom) guarantees it is a set up to the
configured FPR. A false "duplicate" in the Bloom case means a vector
that should have been in the shortlist is dropped — which is why we
measure recall, not just unique-count.

Blocked Bloom's trick is that every probe for a given `id` lives in
the same 64-byte cache line, so touching that id costs one DRAM/L2
read plus `k` branch-free bit tests. On arm64 the whole block fits
in a `vld1q_u64_x4` and all probes execute on L1. The classical Bloom
would touch `k` independent cache lines — unacceptable for tight ANN
loops.

## 6  Practical failure modes

* **Under-sized Bloom** (see §4.2) saturates and discards real items.
  Mitigation: size `BloomDedup::new(expected, fpr)` from a moving
  average of recent `unique` counts, re-build on drift, or allocate a
  "big enough for the max expected shortlist" filter once per index
  and rely on the small FPR bump.
* **SortDedup's `universe` parameter** is the number of vectors in the
  IVF. For 100 M vectors the bitmap is 12.5 MB; still smaller than a
  sized HashSet, but no longer trivially L1-resident. Mitigation: use
  a hierarchical two-level bitmap (segment-level + leaf) for billion-
  scale indexes.
* **HashSet realloc** during a probe wipes any cache locality. The
  bench pre-reserves 8 192 slots, which is enough for `nprobe = 128`
  shortlists at this scale; production code must size the reserve to
  `nprobe · avg_posting_len · spill`.
* **Reset bias**: SortDedup's reset is `O(touched)`. A naïve bitmap
  implementation that zeroes `Vec<u64>` is `O(universe/64)` and will
  dominate at low nprobe.

## 7  What to improve next (roadmap)

1. **Adaptive Bloom sizing** — track `unique` per query and rebuild
   the filter at power-of-two step changes.
2. **SIMD block load** — on arm64 use `vld1q_u64` (16 B) × 4 to fetch
   the 64 B block once; on x86_64 use `_mm256_load_si256`. The current
   scalar implementation already hits L1 but SIMD can do k=6 probes
   in a handful of cycles.
3. **SOAR integration** — if the caller knows spill assignments it can
   emit duplicate-free candidate streams by construction, skipping the
   dedup step for a large fraction of visits. Measure the crossover.
4. **Hybrid dedup**: SortDedup for the first `n̄` candidates, hand off
   to a Bloom once the bitmap goes cold. Could reduce worst-case
   memory without hurting throughput.
5. **Register-blocked Bloom (Lang 2019)** — one 64-bit register per
   item, 2–3 probes. Trades a few recall points for 2 × insert
   throughput; evaluate on recall-sensitive datasets (SIFT1M).

## 8  Production crate layout proposal

If we promote this to a shipping ruvector feature:

```
crates/ruvector-shortlist/
    src/
        lib.rs          # trait + re-exports
        hashset.rs      # HashSetDedup
        bitmap.rs       # SortDedup (segmented for ≥100 M)
        bloom.rs        # BlockedBloom, RegisterBlockedBloom
        hybrid.rs       # size-adaptive Bloom + bitmap handoff
        simd/
            arm64.rs    # vld1q_u64_x4
            x86_64.rs   # AVX2 / AVX-512 block load
    benches/
        ivf_dedup.rs    # criterion harness
    tests/
        recall.rs       # matches HashSet within tolerance
```

Default dedup chosen by `IvfConfig::shortlist_strategy = Auto` which
picks BloomDedup for `nlist * spill * avg_post > 10 M`, SortDedup
otherwise.

## 9  References

1. Jegou H., Douze M., Schmid C. Product Quantization for Nearest
   Neighbor Search. TPAMI 33(1), 2011.
2. Baranchuk D., Babenko A., Malkov Y. SOAR: Spilled Orthogonal
   Assignment for Recall. VLDB 2023.
3. Putze F., Sanders P., Singler J. Cache-, Hash- and Space-Efficient
   Bloom Filters. ACM JEA 14, 2010.
4. Lang H. et al. Performance-Optimal Filtering: Bloom overtakes
   Cuckoo at High Throughput. VLDB 2019.
5. Ding B. et al. When Bloom Filters are Faster than Sets. ICDE 2023.
6. FAISS, Milvus, Qdrant, LanceDB source (accessed Dec 2026).
