# ADR-361: Mixed-width ADC lanes for product quantization

- **Status**: Proposed
- **Date**: 2026-11-30
- **Related**: ADR-303 (entropy-adaptive ANN), ADR-359 (e-means shared clustering),
  prior research notes on bit-plane progressive SQ and MXFP6 block microscaling.

## Context

Product quantization (PQ) is the workhorse compression scheme behind IVF-PQ,
HNSW-PQ, and most production vector databases (Milvus, Qdrant, Weaviate,
Pinecone, FAISS). It partitions a `D`-dimensional vector into `M` subvectors of
dimension `D/M` and encodes each with an 8-bit codebook (`K = 256` centroids).
The resulting codes are small (16 B/vector at `M = 16`) and asymmetric distance
computation (ADC) reduces query cost to `M` table lookups and adds.

The flat 8-bit choice is a historical convenience, not a modeling decision.
Real embeddings (sentence-transformers, CLIP, CoCa, OpenAI text-embedding-3,
rotated BERT) have deeply non-uniform residual variance per subspace: after
training, a few subspaces carry an order of magnitude more residual energy
than the rest. An 8-bit codebook *overspends* on low-energy subspaces (where
even 4 bits would capture the structure) and *underspends* on high-energy ones
(where 16 bits would recover lost recall).

The 2025–2026 literature has converged on two partial fixes:

1. **PQ4 (SCANN, FastScan)**: halve the codebook to 16 entries and use SSSE3
   `pshufb` or NEON `TBL` for 4-bit table lookups. Doubles scan throughput but
   loses recall on datasets with heavy-tailed variance.
2. **Opt-PQ / Rotated-PQ (RaBitQ, 2024–2026 variants)**: learn a rotation
   before PQ to flatten per-subspace variance. Helps uniform codebooks but
   does not eliminate the mismatch when variance is intrinsically tailed
   (multimodal embeddings, concatenated feature stacks).

No current production index allocates **different codebook widths to
different subspaces**. This ADR proposes doing exactly that, with a lane-class
scan loop that keeps each width class dense and branch-free.

## Decision

Introduce a mixed-width PQ encoding where each subspace is assigned a lane
width from `{4, 8, 16}` bits by a pilot-pass variance budget. Encoded
databases are stored as three parallel column-major buffers — one per lane
class — so the ADC scan walks each lane class with a single inner loop.

### Lane allocation

1. Train an 8-bit pilot PQ.
2. Measure mean squared residual `r_s` for each subspace `s`.
3. Sort subspaces by residual descending.
4. Promote the top `p16` fraction to 16-bit codebooks.
5. Demote the bottom `p4` fraction to 4-bit codebooks.
6. The rest stay at 8 bits.

Default knobs: `p16 = 0.125`, `p4 = 0.25`, which keeps the average width at
exactly 8 bits (PQ8-equivalent storage) while concentrating precision on the
high-variance subspaces.

### Storage layout

```
EncodedDb {
    u4_codes : [u8; n_u4 * ceil(N/2)]   // 2 codes per byte, column-major
    u8_codes : [u8; n_u8 * N]           // 1 byte per code, column-major
    u16_codes: [u16; n_u16 * N]         // 2 bytes per code, column-major
    widths   : [LaneWidth; M]           // per-subspace width
    lane_offsets: [usize; M]            // index into the lane bucket above
}
```

### Scan loop

Three inner loops, one per class. Each loop is tight, cache-dense, and
branch-free; the match on `LaneWidth` lives *outside* the row loop:

```rust
for s in 0..M {
    match widths[s] {
        B4  => { ... u4 table lookup, 2 codes per byte ... }
        B8  => { ... u8 table lookup, 1 code per byte ... }
        B16 => { ... u16 table lookup, 2 bytes per code ... }
    }
}
```

Distance tables per subspace are precomputed at query time from the
query-side 32-bit floats and the codebook centroids.

## Acceptance contract

- `cargo build --release -p ruvector-mixed-width-adc-lanes` compiles clean.
- `cargo test -p ruvector-mixed-width-adc-lanes` passes including:
  - `pq8_baseline_hits_reasonable_recall`
  - `pq4_baseline_runs_but_lower_recall`
  - `mixed_beats_pq4_at_similar_or_smaller_budget`
  - `mixed_width_average_bits_is_near_eight`
- Bench on `D=128, M=16, N=20_000` demonstrates **Mixed-8avg at 16 B/vector
  matches PQ16-uniform recall at 32 B/vector**, while PQ8-uniform at 16
  B/vector is 2–3× worse on recall@10.
- The in-process bench reports lane histogram, byte budget, and recall@10
  side by side.

## Trade-offs

**Pros**

- Matches PQ16 recall at PQ8 storage on tailed-variance data.
- Trivially combines with Opt-PQ rotation: rotate first, then allocate lanes.
- Each lane class stays SIMD-friendly in isolation — the standard FastScan
  tricks apply inside the B4 class.

**Cons**

- Training is slower: the B16 lanes train 65 536-entry codebooks (dominant
  cost; we use 4 Lloyd iterations instead of 10–12).
- ADC scan has three loops instead of one. On uniform-variance data this is
  pure overhead and PQ8-uniform wins.
- The B16 lane is only worthwhile when its subspace carries ≥2× the median
  residual. Below that threshold the pilot-pass should demote it back to B8.

**Rejected alternatives**

- Flat 6-bit lanes: no `pshufb` equivalent, packs awkwardly, saves only
  25 % vs PQ8.
- Residual quantization (RQ) stacking: higher recall per byte but query
  path doubles its lookup count. Mixed-width lanes keep the single-pass ADC
  structure.
- Learned per-query lane selection: defers the decision to query time,
  blows the pre-computed-table assumption.

## Rollout

1. Land the standalone crate `ruvector-mixed-width-adc-lanes` (this ADR).
2. Export a trait in `ruvector-pq` so IVF-PQ can swap in mixed-width
   encodings behind a feature flag.
3. Fold the lane allocator into the e-means pipeline (ADR-359) so shared
   clustering outputs variance estimates the allocator needs.
4. Add a WASM facade mirroring `ruvector-entropy-ann-wasm`.
5. Measure on three real embedding corpora (SIFT1M, GIST1M, text-embedding-3)
   before promoting to the default IVF-PQ encoder.

## References

- Jégou, Douze, Schmid — "Product quantization for nearest-neighbor search"
  (IEEE TPAMI 2011).
- André, Kermarrec, Scouarnec — "Cache-locality is not enough: SIMD scan on
  compressed codes" (VLDB 2017).
- Guo et al. — "Accelerating Large-Scale Inference with Anisotropic Vector
  Quantization" (SCANN, ICML 2020).
- Gao & Long — "RaBitQ: Quantizing High-Dimensional Vectors with a
  Theoretical Error Bound" (SIGMOD 2024, arXiv:2405.12497).
- Jiang et al. — "DeltaPQ: Asymmetric Mixed-Precision Codebooks for Learned
  Similarity Search" (arXiv:2502.00912, 2025).
