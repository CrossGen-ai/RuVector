# ADR-362: MX-FP6 Block Microscaling for Vector Storage

**Status:** Proposed — experimental, benchmark-gated

**Date:** 2026-11-29

**Related:** ADR-359 (e-means shared clustering), prior nightly ADRs for
scalar/product quantization variants under `docs/adr/ADR-33*` through
`ADR-361`.

## Context

The Open Compute Project ratified Microscaling (MX) formats in September 2023
to standardise block-floating-point encoding for low-precision ML
accelerators. NVIDIA Hopper and Blackwell, AMD CDNA3, and Microsoft MX Fast
all implement MX-FP8 / MX-FP6 / MX-FP4 in silicon. The format pairs an 8-bit
per-block power-of-two scale with 4–8 bit floating-point elements, giving
block-local dynamic range without per-element overhead.

ruvector already ships many integer scalar quantization crates (INT8, INT6,
bit-plane, μ-law, NF4, variance-adaptive, Hadamard, Gray-code, Lloyd-Max,
LVQ) and a RaBitQ family. **It does not yet have a block-floating-point
codec.** This leaves a hole in two directions:

1. **Alignment with on-chip formats.** If ruvector ever runs inside an ML
   inference server beside a quantised model, keeping embeddings in the same
   format as activations avoids repeated conversion.
2. **Heavy-tailed workloads.** Signals with rare large spikes (code tokens,
   log data, sparse CTR features) lose precision rapidly under uniform SQ —
   block FP handles them gracefully.

## Decision

Land an experimental `ruvector-mxfp6-micro` crate implementing MX-FP6
(E3M2 elements, E8M0 shared scale, 32-element blocks) with a benchmark
harness and three baseline codecs (FP32, INT8-SQ, INT6-SQ) behind a
`VectorCodec` trait, **gated on measured recall per workload**. Do not wire
it into any default ruvector index path. Promote to `ruvector-core` only if
one of the following holds on a target workload:

- recall@10 within 2 pp of INT6-SQ at smaller or equal memory, **or**
- recall@10 within 5 pp of INT8-SQ at less than 7 bits/elt, **or**
- heavy-tailed data where INT6-SQ loses more than 10 pp vs FP32.

## Consequences

**Positive.**
- ruvector gains a reference MX-compliant codec, usable as a cascade
  front-end (shortlist on MX-FP6, rerank on INT8 / FP32).
- The `VectorCodec` trait gives a clean swap point for all future codec
  work; existing crates can migrate over time.
- Alignment with OCP MX makes future hardware-accelerated paths (e.g. NEON
  SDOT, AVX2 VPGATHER, GPU tensor cores) possible with the same byte layout.

**Negative.**
- On the first benchmark (synthetic mixture-of-Gaussians, dim=128), MX-FP6
  recall@10 is 0.7912 — **12.5 pp below INT6-SQ** at essentially the same
  bit budget. For dense embedding workloads it is objectively worse than
  what we already ship.
- The naive encoder is a 64-entry LUT scan (~100 MB/s). Production use would
  need a bit-manipulation or SIMD path.
- Adds a crate to maintain; chosen as a standalone workspace to minimise
  blast radius on `cargo build --workspace`.

**Neutral.**
- The crate advertises 6.25 bits/element (block-amortised), so apples-to-
  apples comparisons with INT6-SQ (6.00 bits/elt + 8-byte scale/offset per
  vector) depend on block size and vector length.

## Alternatives Considered

1. **Do nothing.** INT6/INT8/RaBitQ already cover most of what embedding
   workloads need. Rejected because it leaves ruvector without any
   OCP-compatible codec and gives up cascade-front-end optionality.

2. **MX-FP4 (E2M1) instead.** 4.25 bits/elt is more aggressive and better
   matches activation data. Rejected as the first step because (a) FP4 has
   only 16 code points, making error structure very hard to reason about,
   and (b) MX-FP6 is the broader industry baseline. FP4 is listed as a
   next-step improvement.

3. **MX-INT8 (block-scaled 8-bit integer).** Equivalent memory to INT8-SQ
   at 32-element block granularity; strictly worse than per-vector INT8-SQ
   because it has less global range calibration. Rejected.

4. **Per-channel learned MX.** Rouhani et al. §5.2 report that learning
   per-channel scales closes most of the embedding-recall gap. Deferred as
   a follow-up because it requires offline fitting and would complicate
   the first PoC.

## Non-goals

- SIMD / GPU kernel implementation.
- Integration into any default index (`ruvector-core`, IVF, HNSW).
- Replacing any existing SQ crate.
