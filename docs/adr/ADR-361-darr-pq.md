# ADR-361: Dominant-Axis Residual Refinement for IVF-PQ (DARR-PQ)

Status: Proposed, PoC on `research/nightly/2026-12-06-darr-pq`
Date: 2026-12-06

## Context

IVF-PQ's recall ceiling at a fixed code width is set by the quantization
error of the PQ codebook on each posting's residuals. That error is
anisotropic: for clusters with a stretched residual distribution (the
common case on real embeddings), nearly all of the reconstruction error
lives along a small number of principal directions of the residual
covariance. Standard PQ spends its 128-bit budget uniformly across
subspaces and cannot preferentially spend it on the direction that
matters.

Existing fixes either (a) rotate before PQ to equalize variance globally
(OPQ), (b) reweight the loss anisotropically at training time against a
representative query distribution (Guo 2020), or (c) cascade a second
quantizer (RVQ, RabitQ, additive). None give per-posting adaptive error
correction at scan time.

## Decision

Introduce an optional per-posting sidecar, "DARR", that records:

- one f32 unit vector `v_P` per posting (leading eigenvector of residual
  covariance, obtained by 8 power-iteration steps), and
- one u8 per vector encoding that vector's residual projection onto
  `v_P`, quantized over the posting's observed min/max projection range.

At scan time, the ADC distance is corrected by replacing the PQ-decoded
projection along `v_P` with the exact stored projection. The correction
is one additional LUT-style sum (projection LUT, m × 256 f32) plus a
three-op fused-multiply-add per candidate.

The crate `ruvector-darr-pq` exposes three swappable search backends
sharing the same IVF + PQ build (`BaselineAdc`, `NormAugmentedAdc`,
`DarrAdc`) so the correction can be ablated against (a) plain ADC and
(b) a 1-byte-per-vector residual-norm correction.

## Consequences

- **Recall**: +3.76 pp absolute (0.3530 → 0.3706) on this crate's
  synthetic anisotropic benchmark at m_pq=16, dim=128, N=50 000,
  nprobe=8. Expected to be dataset-dependent but consistently positive
  whenever residuals are measurably anisotropic.
- **Memory**: +10.35 % on vector storage (+1 B/vec + ~512 B per posting
  at d=128 for `v_P`). Lower overhead at higher posting count (the
  per-posting cost is amortized).
- **Latency**: 2.4× baseline in the portable scalar PoC. A FastScan
  implementation reusing the same `pshufb` kernel on an int8-quantized
  projection LUT should narrow the gap to ~1.2×.
- **Build time**: negligible (28 ms for 64 postings of ~781 vectors each
  on an M4 Max).
- **Compatibility**: fully opt-in sidecar; existing PQ codes are
  unchanged, so DARR can be built incrementally for a hot subset of
  postings.
- **Failure mode handled by design**: postings with isotropic residuals
  or very small populations fall back to baseline ADC via a per-posting
  flag.

## Alternatives considered

- **LVQ-8 sidecar** (one byte per vector encoding the vector's largest
  absolute coordinate). Simpler and already shipped in open LVQ
  implementations; applies globally and doesn't adapt to per-posting
  anisotropy.
- **Anisotropic PQ** (Guo et al., ICML 2020). Build-time only and
  requires a representative query distribution.
- **RVQ/additive stage** on top of PQ. Captures all of the residual
  error but doubles codebook work and complicates the scan kernel.
- **Residual-norm correction** (also measured in this crate). Underperformed
  baseline at the same byte budget in this run: unweighted addition of
  (‖r‖²−‖r̂‖²) pushes all distances up by a sign-biased quantity, degrading
  ranking. Deferred pending a learned per-posting scale factor.

## Follow-ups

1. Promote `ruvector-darr-pq` to a production crate after SIFT1M /
   GIST1M validation (see research note §9).
2. Add FastScan-kernel path reusing the LUT16 layout.
3. Store projection LUT at build time so query latency pays only the
   scan cost.
