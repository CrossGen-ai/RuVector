# ADR: Entropy-coded PQ code storage (rANS / canonical Huffman)

**Status:** Proposed (nightly spike)
**Date:** 2026-12-04
**Branch:** `research/nightly/2026-12-04-rans-pq-codes`
**Related:** `docs/research/nightly/2026-12-04-rans-pq-codes/README.md`

## Context

ruvector stores PQ codes at fixed 8 bits per subspace, matching FAISS /
Milvus / Qdrant / Weaviate / Pinecone / LanceDB. On real text and image
embedding datasets, PQ-centroid usage is heavily skewed — Shannon entropy
of a well-trained 256-centroid histogram typically falls to 3.5 – 6.5 bits
per subcode, so fixed 8-bit storage wastes 20 – 55 % of the shard. Memory
is the dominant cost at serving scale, and IVF posting-list traversal is
sequential — exactly the access pattern an entropy coder can serve.

## Decision

Introduce a swappable `CodeCodec` trait with three backends — `FixedCodec`
(baseline), `HuffmanCodec` (canonical length-limited), `RansCodec` (32-bit
state, 12-bit precision, 16-bit renorm). All three are lossless and return
identical ADC-scan results. Ship as a standalone spike crate
(`crates/ruvector-rans-pq`) and, if real-workload numbers survive review,
promote to `crates/ruvector-entropy-codes` and wire into `ruvector-pq-search`
behind a feature flag.

## Consequences

**Positive.**
* 1.3 – 3.4× smaller PQ shards on realistic centroid-usage distributions
  (measured on Zipf-α = 1.0 – 2.0 synthetic codes). rANS tracks Shannon
  entropy within 0.05 bits/subcode across the range.
* No recall loss — all three codecs are bit-exact.
* API surface is a two-method trait; existing ADC-scan loops change by
  one virtual call per vector in the default path.

**Negative.**
* Scan throughput drops 16 – 25× in scalar Rust (`290 → 12 – 17` Mvec/s).
  This is acceptable for memory-bandwidth-bound serving but loses to
  `fastscan` / SIMD ADC on tiny in-cache shards. Mitigation: SIMD rANS
  (ryg_rans_simd, 4-way interleaved) is slated for the next spike.
* Entropy coding is useless when centroid usage is near-uniform
  (entropy ≈ log₂ k), e.g., Lloyd-converged k-means on well-separated
  Gaussian mixtures. Must gate on measured entropy at train time.
* Random access to a single code requires decoding from the last block
  boundary. For IVF this is fine (sequential scan); for graph-based
  indexes with random neighbour fetches it needs a block structure.

## Alternatives considered

1. **FastPFor / StreamVByte on PQ codes.** These are integer-sequence
   coders tuned for *sorted* IDs. PQ codes are already in `0..256` with
   no sortable structure — FastPFor overhead would dominate. Rejected.
2. **4-bit PQ (PQ4).** Halves memory unconditionally but loses ≈ 3 – 8 %
   recall. Our entropy coders achieve equivalent compression at α ≥ 1.0
   *without* any recall loss. Complementary, not alternative: a hybrid
   PQ4 + rANS-overflow is on the roadmap.
3. **Zstandard over raw PQ codes.** Zstd on 8-bit code shards achieves
   similar compression but its decode is not integrated with ADC scan;
   you'd have to decompress the whole shard to a scratch buffer first,
   losing all the memory-bandwidth savings. Rejected.
4. **Arithmetic coding.** Same compression ratio as rANS but ~3× slower
   in Rust and more complex to interleave. Rejected.

## Verification

* `cargo test --release -p ruvector-rans-pq` — 3 / 3 pass.
  * `roundtrip_per_vector` — all three codecs decode identically to
    encoded input over 2 000 vectors × 4 subspaces.
  * `scan_batch_matches_fixed_baseline` — Huffman and rANS return the
    same `(best_dist, best_index)` as `FixedCodec` on 5 000 vectors.
  * `rans_beats_fixed_on_skewed_batch` — rANS compresses below the
    8-bit baseline on skewed input (gates the compression claim).
* `cargo run --release -p ruvector-rans-pq --example demo` — runs both
  Scenario A (k-means) and Scenario B (α ∈ {1.0, 1.5, 2.0}), prints bits
  per vector, encode / scan throughput, and `winner` cross-check.
* `cargo run --release -p ruvector-rans-pq --example bench` — best-of-7
  scan measurement at `n = 200 000`.
