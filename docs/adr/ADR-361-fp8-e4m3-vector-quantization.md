# ADR-361: FP8 E4M3 Scalar Quantization Backend

- **Status**: Proposed (PoC on `research/nightly/2026-12-01-fp8-e4m3-vector-quantization`)
- **Date**: 2026-12-01
- **Related**: [ADR-359](./ADR-359-e-means-shared-clustering.md), prior nightlies: `ruvector-mxfp6-micro`, `ruvector-nf4-quantization`, `ruvector-variance-adaptive-sq`

## Context

Scalar quantization (SQ) is ruvector's cheapest form of memory compression
for stored vectors. We ship symmetric INT8 (SQ8) as the default, with
richer variants (variance-adaptive SQ, bit-plane progressive SQ, μ-law
SQ, Gray-code SQ) on branches. External hardware (NVIDIA Hopper,
Sapphire Rapids, Apple M3 Pro+) now supports native FP8 E4M3 conversion
and matmul. Three questions:

1. Does FP8 E4M3 — a floating-point 1-4-3 format with a 448 peak and
   mantissa-3 precision — beat INT8 on retrieval recall at the same
   byte budget?
2. Is a pure-Rust reference implementation tractable and spec-correct?
3. Does a disciplined `VectorQuantizer` trait keep the three formats
   interchangeable?

## Decision

Ship a standalone PoC crate `ruvector-fp8-e4m3` with:

- A spec-correct pure-Rust FP8 E4M3 encode / decode pair, aligned with
  OCP Microscaling v1.0 (bias 7, no infinities, single NaN pattern,
  round-to-nearest-even). Encode never produces the NaN byte from
  finite input; this is unit-tested.
- A `VectorQuantizer` trait and three backends: `F32Flat` (truth),
  `Sq8` (symmetric per-vector scale INT8), `Fp8E4m3` (same storage
  envelope as SQ8, FP8 codes + f32 scale + 256-entry decode LUT).
- A reproducible `cargo run --release --bin fp8-bench` that reports
  recall@10, scan latency, and bytes/vector on 50 000 synthetic d=256
  vectors.
- 4 integration tests exercising the format spec, NaN safety, and
  recall floor.

The crate is **standalone** (its own `[workspace]`) so it does not
perturb the main workspace until promotion criteria are met.

## Measured outcome (M-series, release, 2026-12-01)

| backend    | recall@10 | scan ms/q | B/vec |
|------------|-----------|-----------|-------|
| f32-flat   | 1.0000    | 11.34     | 1024  |
| sq8-int8   | 0.9766    | 6.69      | 260   |
| fp8-e4m3   | 0.9606    | 9.67      | 260   |

On L2-normalised embeddings, SQ8 wins by 1.6 pp and 45% latency. FP8
E4M3's dynamic-range advantage does not pay on this data regime; the
LUT-based decode is the latency drag.

## Consequences

**Positive**
- First-in-class pure-Rust FP8 E4M3 vector-search kernel in the Rust
  ecosystem (competitors have no FP8 story yet).
- Format is now wired behind a trait — adding E5M2, asymmetric FP8,
  or hardware-kernel variants is incremental.
- Honest negative result on the naive variant steers us toward
  99th-percentile scaling and hardware-conversion kernels next.

**Negative**
- FP8-E4M3 in its default-scaled form is **not a win** over SQ8 on
  normalised embeddings. We do not expose it as a default; it is an
  opt-in backend.
- Adds a 256-entry static LUT per process (~1 KB; one-time init).

**Neutral**
- No change to any main-workspace crate.

## Alternatives Considered

1. **Skip FP8 entirely, continue on INT8 variants.** Rejected: the
   ecosystem is moving to FP8 on the hardware side, and we need the
   reference codec in-tree before we can benchmark the asymmetric and
   hardware-kernel variants that *will* win.
2. **E5M2 instead of E4M3.** Rejected: E5M2 doubles range but halves
   mantissa precision — the opposite of what retrieval wants.
3. **Full IVF+FP8 pipeline this night.** Rejected: too large for one
   session. The trait-based PoC is the right unit; IVF integration
   lands behind this ADR.

## Promotion criteria

`ruvector-fp8-e4m3` joins the main workspace when both of:

- The 99th-percentile-scaled FP8 variant matches or beats SQ8
  recall@10 on both the normalised bench and a heavy-tailed un-
  normalised bench.
- A hardware FP8 conversion kernel (AVX-512, NEON, or Apple AMX) beats
  SQ8 scan latency by ≥ 1.2× on at least one tier-1 target.

Until then it remains a research branch deliverable.
