# ADR-361: Trellis Coded Quantization for Vector Reconstruction

**Status:** Proposed (PoC in `crates/ruvector-tcq`)
**Date:** 2026-12-03
**Deciders:** ruvector maintainers
**Related:** ADR-359 (e-means clustering), prior nightlies on rvq-early-exit, bit-plane-progressive-sq, rabitq variants, binary-centroid-probe-shortlist.

## Context

ruvector already carries a shelf of scalar and product quantizers: binary (sign) SQ, uniform K-level SQ, LVQ, Lloyd-Max SQ, bit-plane progressive SQ, PQ-fastscan, RaBitQ, ITQ binary rotation. The common 1-bit baseline is sign quantization with recall around 0.28 on gaussian data at top-10.

No ruvector crate exploits **trellis coding** — the technique that LLM weight-compression systems (QuIP, AQLM, QTIP) use to beat uniform PQ at 1-2 bits/weight by running Viterbi over a finite-state trellis of signal cosets. The relevant theory (Marcellin 1990) predicts up to 3 dB coding gain over uniform SQ at the same bit rate, closing most of the gap from ECSQ to Shannon R(D).

This ADR proposes landing a first-class TCQ quantizer in ruvector to explore whether that theoretical headroom translates into measurable recall improvement on embedding workloads, and to expose the API shape needed for later 8/16/64-state variants.

## Decision

Add `ruvector-tcq` as a standalone crate (its own `[workspace]` to avoid entangling the main build graph, matching the pattern used by other nightly crates) implementing:

1. A 4-state, 1 bit/dim Ungerboeck trellis with a 4-ary `{-3δ, -1δ, +δ, +3δ}` signal set and `(1, 1 ⊕ D²)` convolutional constraint.
2. A Viterbi encoder (`TcqCodec::encode`) with per-dim O(8) work.
3. A forward-walk decoder (`TcqCodec::decode`) and asymmetric scoring (`TcqCodec::dot_with_query`).
4. A δ fitter that sweeps scale factors × `mean(|x|)` over a training sample.
5. Baseline `BinarySq` and `UniformSq` quantizers plus a runnable demo and bench harness producing real numbers.

The PoC is **not** wired into any index crate yet. Integration against `ruvector-ivf-progressive-shortlist` and the shared `Quantizer` trait is deferred to a follow-up ADR once the two improvements noted under *Consequences* are either tried or explicitly declined.

## Consequences

### Positive

- First trellis-based quantizer in ruvector; opens the door to 8- and 16-state variants that closer approach the 3 dB asymptote.
- At 1 bit/dim TCQ beats binary SQ by +2.3 pp recall@10 and -3.6% MSE at the same storage footprint (32.5 vs 32.0 B/vec at D=256).
- Codebook is fully analytic — δ is the only parameter and takes <1 s to fit on a sample.
- Clean trait boundary: `encode`/`decode`/`dot_with_query` match the shape `ruvector-core::quantizer::Quantizer` already uses, so integration is a mechanical impl.

### Negative

- Scan throughput is ~4× slower than binary SQ (3.5 vs 1.0 ns/dim at D=256) due to the trellis's state-carried dependency. No block LUT in the PoC.
- Measured coding gain over binary SQ is +0.16 dB — well below the 3 dB asymptote. A 4-state code on i.i.d. gaussian signals is the hardest case; real embeddings should do better, but this must be demonstrated on actual embedding datasets before shipping.
- Adds another quantizer users must choose among; expands API surface.

### Alternatives considered

- **Keep using binary SQ.** Simpler scan, nearly-free encode. The +2.3 pp recall improvement is real but the scan cost may wipe it out at latency budgets below 2 ms/query. Reject only if a block-LUT TCQ scan materializes.
- **Go straight to QuIP-style 2-bit TCQ with random rotations.** More competitive in the literature but 2-4× more scratch and a trained rotation matrix. Deferred — land the base case first.
- **Stay with PQ-fastscan and tune code size.** Yields similar recall at 1 B/subspace but needs k-means and offline training. Orthogonal choice; both can coexist.

## Rollout

1. `crates/ruvector-tcq` lands on `research/nightly/2026-12-03-trellis-coded-quantization` (fork only).
2. Follow-up ADR evaluates the three near-term improvements: 16-state trellis, OPQ rotation front-end, block LUT scan.
3. Only after those are tried does TCQ move into `ruvector-core` and wire into index crates.

## Verification

- `cargo test  --release` — 3 unit tests pass (trellis round-trip, coset membership, round-trip length).
- `cargo run   --release --bin tcq_demo` — produces the recall/MSE/throughput table in the research doc.
- `cargo bench --bench bench` — reports ns/dim across D ∈ {128, 256, 512, 1024}.
