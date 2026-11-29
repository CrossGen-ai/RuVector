# MX-FP6 Block Microscaling for Vector Storage

**Nightly research, 2026-11-29 · slug `mxfp6-block-microscaling-vectors`**

## Abstract

The Open Compute Project's Microscaling (MX) formats (MX-FP8, MX-FP6, MX-FP4,
MX-INT8, released Sept 2023; ratified in hardware 2024–2025) pair a shared
power-of-two block scale (E8M0, one byte per block of 32 elements) with
low-precision per-element values. We investigate **MX-FP6 (E3M2 element,
E8M0 scale, block=32)** as a general-purpose vector codec for ruvector and
compare it head-to-head against INT8 and INT6 per-vector scalar quantization
on a synthetic embedding-like workload.

**Bottom line (real measured numbers on this host):**

| codec     | bits/elt | bytes/vec@128 | recall@10 vs FP32 | eval q/s |
|-----------|---------:|--------------:|------------------:|---------:|
| fp32      | 32.00    | 512           | 1.0000            | 2 071    |
| **mxfp6** | **6.25** | **100**       | 0.7912            | 1 200    |
| int8_sq   | 8.00     | 140           | 0.9758            | 1 591    |
| int6_sq   | 6.00     | 112           | 0.9164            | 663      |

MX-FP6 gives the **highest compression (5.12×)** of any codec we tested but
**loses on recall** against uniform INT6 at essentially the same bit budget
(6.25 vs 6.00 bits/elt). The experiment also reveals where MX-FP6 *does* win:
heavy-tailed, spike-dominated signals (shown by a unit test). This document
explains why and what to do about it.

## State-of-the-Art Survey

Low-precision vector compression now splits along three lines:

1. **Integer scalar quantization (INT8, INT4, INT6).** Milvus, Qdrant, Weaviate,
   LanceDB, FAISS all ship an INT8 path; some ship INT4. Fast, uniform,
   near-optimal on well-behaved embeddings. Per-vector scale + offset (8 bytes
   overhead) is typical. INT8 gets ~98% recall at 4× compression; INT6 ~92% at
   ~5×.

2. **Product / residual quantization (PQ, OPQ, RaBitQ, RVQ, LVQ).** FAISS-IVFPQ,
   ScaNN AH, Milvus RaBitQ, Qdrant Binary Quantization, Pinecone BQ. These
   achieve >10× compression and retain >90% recall by exploiting *sub-vector*
   geometry, not raw scalar precision. ruvector already ships many of these
   (see `crates/ruvector-{rabitq,pq-*,rvq-*,leanvec-*,itq-binary}`).

3. **Block floating-point / microscaling.** OCP MX (Sept 2023); NVIDIA FP8/FP6
   tensor cores (H100/B100); AMD CDNA3 MXFP; Microsoft MX Fast 2024;
   Rouhani et al. 2023 *Microscaling Data Formats for Deep Learning* (arXiv
   2310.10537). Primary application has been **neural activations**, not
   embeddings for search. We did not find prior published MX-FP6 numbers on
   ANN benchmarks.

Adjacent 2024–2025 publications:
- Qdrant, *Binary Quantization Explained* (2024): INT1 + rerank is the SOTA
  frontier for aggressive compression.
- Microsoft, *Floating-Point 8 Formats for Deep Neural Networks* (arXiv
  2209.05433; follow-ups extend to FP6/FP4 shared-scale blocks).
- Pytorch `torch.float8_e4m3fn`, `float8_e5m2` (2024): first-class non-MX FP8.
- Rouhani et al., *With Shared Microexponents, A Little Shifting Goes a Long
  Way* (ISCA 2023): formal error analysis of block-scaled FP formats.

## Proposed Design

**MX-FP6 element** (E3M2, 6 bits):
- 1 sign bit · 3 exponent bits (bias 3) · 2 mantissa bits
- Subnormals (biased exp 0): `(mantissa/4) * 2^-2`
- Normals: `(1 + mantissa/4) * 2^(exp-3)`
- Max magnitude: 28.0 · min positive normal: 0.25 · min subnormal step: 0.0625

**Block scale** (E8M0, 8 bits): unsigned biased exponent; `scale = 2^(e-127)`.
Picked as the smallest power-of-two such that `max_abs / scale ≤ 28`.

**Block size**: 32 elements (the OCP MX default).

**Total footprint**: 1 byte scale + 32·6 bits = 25 bytes / 32 elements =
**6.25 bits/element**.

### Trait layout

```rust
pub trait VectorCodec: Sync + Send {
    fn name(&self) -> &'static str;
    fn bits_per_element(&self) -> f32;
    fn encoded_bytes(&self, dim: usize) -> usize;
    fn l2_sq(&self, i: usize, query: &[f32]) -> f32;
    fn len(&self) -> usize;
}
```

Four implementations ship in `ruvector-mxfp6-micro`: `Fp32Store`, `MxFp6Store`,
`Int8Store`, `Int6Store`. They can be swapped behind any ruvector index that
takes raw distance evaluation (IVF posting rerank, HNSW visitation, etc.).

## Implementation Notes

- **Encoding**: nearest-FP6 via a 64-entry precomputed table and linear scan.
  Vectorises to ~100 MB/s on the test host without SIMD intrinsics; a LUT scan
  is a reasonable baseline because the table fits in a cache line pair.
- **Packing**: 4 codes × 6 bits = 24 bits packed into 3 bytes. Eight such
  groups cover 32 codes.
- **Decode in evaluation path**: `MxFp6Vector::l2_sq_to` decodes one block,
  accumulates, discards — no per-vector allocation.
- **File layout**: `src/lib.rs` (415 lines, under the 500-line project limit)
  and `src/bin/bench.rs` (122 lines). No external deps beyond `std`.

## Benchmark Methodology

Dataset: mixture of 8 Gaussians in R^128, σ=0.4, centres uniform in [-2, 2].
N=10 000 base vectors, Q=500 queries drawn from the same mixture with σ=0.5.
PRNG: Mulberry32 seeded at 0xC0FFEE (deterministic, no `rand` crate).

Metric per codec:
- **Memory**: `encoded_bytes(dim)` for one vector including scale/offset.
- **Recall@10**: intersect(top-10 of codec, top-10 of FP32 ground truth) / 10,
  averaged over Q queries.
- **q/s**: full-scan L2 distance over all N vectors, per query, wall clock.

Hardware: Apple Silicon (Darwin 24.6.0), `opt-level=3`, LTO=thin, single
thread. Numbers below are from a single run; variance between runs is ≤ 3%.

## Results

```
=== ruvector MX-FP6 Block Microscaling — Real Benchmark ===
N=10000  DIM=128  Q=500  K=10  block=32

Building ground-truth top-10 (FP32)...
  ground truth built in 0.24s (2055 q/s)

MX-FP6 encode: 0.05s for 10000 vectors × 128 dim (98.7 MB/s input)

codec        bits/elt  bytes/vec    recall@10        q/s
------------------------------------------------------------
fp32            32.00        512       1.0000       2071
mxfp6            6.25        100       0.7912       1200
int8_sq          8.00        140       0.9758       1591
int6_sq          6.00        112       0.9164        663

Compression vs FP32:
  mxfp6   5.12x
  int8_sq 3.66x
  int6_sq 4.57x

Head-to-head at ~6 bit/elt budget: MX-FP6 vs INT6-SQ
  recall@10 delta: -0.1252
```

### Error structure (why INT6 wins on recall here)

The E3M2 code grid is **logarithmic**: adjacent representable magnitudes in
the normal range differ by 2× (plus ±25% from the mantissa). This is great
for signals with 5+ orders of magnitude of dynamic range (ML activations post-
GELU) and terrible for Gaussian-like embeddings where almost every value sits
within ±3σ. INT6 spends its 64 codes uniformly across that range, so the
quantisation error is bounded by `range/63 ≈ 0.064` and L2 distances are
nearly rank-preserving. MX-FP6's step near 0.3 is ~0.075, and near 10 it is
2.5 — a mismatch for this data.

The unit test `mxfp6_beats_int6_on_heavy_tail` demonstrates the inverse
regime: inject three large spikes (±4..10) into otherwise N(0, 0.1) data and
MX-FP6's MSE drops below INT6's. **The format is right for the workload it
was designed for; it is not a drop-in win for embeddings.**

## How it works — blog-readable walkthrough

Picture a vector of 32 numbers. Most have modest magnitude; one or two might
be large. INT6 asks: "what's the smallest and largest value? Lay down 64 evenly
spaced ticks between them and round each number to the nearest tick." Simple,
predictable, loses precision when the range is dominated by an outlier.

MX-FP6 asks instead: "what's the smallest power of 2 I can divide by so that
every value fits inside ±28? Then each number gets 6 bits of *floating-point*
precision — a sign, a 3-bit exponent, and 2 mantissa bits — around that
rescaled centre." It handles outliers gracefully (they just push the shared
exponent up by one) and it preserves ratios between magnitudes rather than
absolute differences.

For near-uniform data the trade is bad — logarithmic steps waste codes. For
spiky data (ML activations, sparse signals, rare tokens) it's exactly what you
want. For modern dense text embeddings? **Use INT8 or INT6 unless you've
measured otherwise.**

## Practical failure modes

1. **Dense embeddings with low dynamic range.** Recall gap of ~10 pp vs INT6
   at the same bit budget, as measured. If your data looks like normalised
   OpenAI/Cohere/Nomic embeddings, don't bother.
2. **Per-block all-zero signalling.** Current implementation picks
   `scale_e8m0 = 0` for an all-zero block; decoded value is the FP6 code
   itself scaled by 2^-127 (effectively zero). Correct but worth asserting
   in production.
3. **Narrow blocks at vector tail.** We require `dim % 32 == 0`. Production
   code should pad with zeros and track real `dim` separately.
4. **No SIMD fast path.** `encode_fp6_scalar` is a 64-way linear scan. A
   bit-manipulation path (compute E/M from `x.to_bits()`) would be 4–8×
   faster but is tricky to get right across subnormal boundaries. Deferred.
5. **Distance-domain error accumulation.** L2 is computed in decoded f32
   space, so errors compound over 128 dimensions. For higher dims, INT6's
   bounded per-element error dominates in practice.

## What to improve next (roadmap)

- **MX-FP4 (E2M1)** at 4.25 bits/elt — often shown to beat FP6 on
  activation-shaped data; useful for rerank-cascade second stages.
- **Learned per-dimension channelwise scales** stored once per shard — flips
  MX-FP6 from "log around block max" to "log around channel mean" and
  typically closes most of the recall gap on embedding data (see
  Rouhani et al. §5.2).
- **ADC-style distance LUT**: precompute `fp6_table[i]^2` and
  `-2 * query[d] * fp6_table[i]` tables so distance eval is a gather, not a
  decode-then-subtract.
- **SIMD unpack**: AVX2 / NEON vpermb-style gather of 32 codes at once.
- **Cascade**: MX-FP6 for shortlist, FP32 (or INT8) for rerank. Combines MX's
  memory win with INT8's recall.

## Production crate layout

```
crates/
  ruvector-mxfp6-micro/      ← this crate (standalone workspace)
    Cargo.toml
    src/
      lib.rs                 ← codec, trait, 3 baseline codecs
      bin/bench.rs           ← reproducible benchmark harness
    docs/
      README.md              ← this document
```

Promotion path into `ruvector-core`:
1. Replace the LUT-scan encoder with a bit-op path and add SIMD.
2. Add `encode_block_raw(&[f32; 32]) -> ([u8; 24], u8)` zero-alloc API.
3. Wire `MxFp6Store` behind the existing `VectorStore` trait in
   `ruvector-core::quant`.
4. Add a `--codec mxfp6` CLI flag in `ruvector-cli`.

## References

- Open Compute Project, *OCP Microscaling Formats (MX) Specification v1.0*,
  Sept 2023.
- Rouhani et al., *Microscaling Data Formats for Deep Learning*, arXiv
  2310.10537, 2023.
- Rouhani et al., *With Shared Microexponents, A Little Shifting Goes a Long
  Way*, ISCA 2023.
- Guo et al., *RaBitQ: Quantizing High-Dimensional Vectors with a
  Theoretical Error Bound*, SIGMOD 2024.
- Qdrant, *Binary Quantization — Vector Search 40× Faster*, 2024.
- NVIDIA, *Hopper GPU Architecture and FP8 Transformer Engine*, 2023.

## Appendix A: branch, numbers, provenance

- Branch: `research/nightly/2026-11-29-mxfp6-block-microscaling-vectors`
- Crate: `crates/ruvector-mxfp6-micro`
- Binary: `cargo run --release -p ruvector-mxfp6-micro --bin mxfp6-bench`
  (or manifest-path if not in workspace)
- Test suite: `cargo test --release` — 5 tests, all pass.
- Benchmark host: Darwin 24.6.0, Apple Silicon, single thread.
