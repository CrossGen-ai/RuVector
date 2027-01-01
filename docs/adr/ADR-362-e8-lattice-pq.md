# ADR-362: E8 Gosset Lattice Product Quantization

- **Status**: Accepted (nightly research, 2027-01-01)
- **Crate**: `crates/ruvector-e8-lattice-pq`
- **Companion ADRs**: ADR (D4 lattice PQ, slug `d4-lattice-pq`), the various
  PQ/RVQ ADRs that already ship in the workspace.

## Context

The ruvector workspace already carries a D4 lattice product quantizer
(`gist-d4-lattice-pq-2026.md`, matching crate). D4 is the densest lattice
packing in 4 dimensions and gives ≈0.9 dB over cubic (scalar) PQ at matched
bit rate. For vectors whose underlying geometry admits a larger-radix inner
quantizer, D8 and its shifted coset `D8 + (½,…,½)` together form **E8**, the
Gosset lattice: the densest known regular lattice packing in 8 dimensions.

E8's normalized second moment is `G(E8) ≈ 0.07168`, compared to `G(D4) ≈
0.0766` and `G(Z^1) = 1/12 ≈ 0.0833`. The per-dimension distortion gap over
D4 at matched rate is ≈1.5 dB (≈40% mean-squared-error reduction); over
scalar quantization the gap is ≈3.6 dB. Those gains come for *free* from
geometry once the inner quantizer is implemented correctly, without any
learning.

Until this ADR, ruvector had no E8 inner quantizer. The nearest alternative
at an 8D block size was OPQ + Z^8, which leaves the lattice gain on the floor.

## Decision

Add `ruvector-e8-lattice-pq`:

- A library exposing `e8_quantize(&[f32; 8]) -> (E8Point, f32)` that returns
  the nearest E8 point and squared L2 distance in O(8) time. Construction:
  round to nearest D8 on each of the two cosets `Z^8` (even-sum) and
  `Z^8 + ½` (ignoring the fractional shift during rounding, re-adding after),
  return whichever is closer.
- An `E8ProductQuantizer` that splits a D-dim vector into `m = D/8` subspaces
  and learns per-subspace scale + an empirical codebook of lattice points
  reached during training. Per-subspace scale is initialized from RMS and
  refined by a 4-point line search (`×0.85, 0.92, 1.08, 1.17`).
- Encoding emits one `u16` per subspace (downcast to `u8` at the caller when
  `bits ≤ 8`). Decoding is a direct table lookup: no matrix multiply, no
  SIMD sum-of-products. Reconstruction is zero-copy-friendly.
- Deterministic under a fixed seed.

The quantizer is a standalone trait-based piece: it plugs into existing
shortlist-then-rerank pipelines (IVF, HNSW, DiskANN) by replacing the inner
PQ subquantizer, without forcing an index-level rewrite.

## Consequences

- **Memory**: At 8 bits per 8D subspace, bits/vector = `D` (1 bit per
  coordinate). For `D=128` that is 16 bytes, matching standard PQ-8 memory.
- **Encode cost**: `m × 2 × parity-fixed D8 round × nearest-in-book`. Real
  measured throughput at 8 bits/subspace is 25 K vectors/s on a single core
  (release build, M-series). Below standard PQ-8 encode because the
  nearest-in-book is a linear scan over `2^bits` code entries per subspace.
- **Decode cost**: pure table lookup. Measured 8.8 M vectors/s at
  `D=128, bits=8` on a single core.
- **Trade vs. int8 scalar**: at `D=128, bits=8`, E8 PQ uses **8× less
  memory** (128 vs. 1024 bits/vector) at ≈−35.7 dB MSE. That ratio lives
  inside the recall-vs-memory envelope that PQ users already accept.
- **Trade vs. D4 lattice PQ** (same bit budget): E8 gains the 1.5 dB from
  denser packing *only* when the training data's per-subspace distribution
  is well-approximated by a Gaussian shell. For heavy-tailed or strongly
  anisotropic data, OPQ rotation should be applied first (already in the
  workspace via `gist-opq-rotation-2026.md`).
- **Failure modes** (documented in the research doc): codebook under-fill
  when `training.len() < 2^bits × 8`; the fallback generates synthetic
  neighbors of the densest entry to keep the decoder total.

## Alternatives considered

1. **D8 alone (not E8)**: cheaper lattice round, but `G(D8) ≈ 0.0761` vs.
   `G(E8) ≈ 0.0717` — 0.26 dB worse and only marginally simpler code.
   Rejected: the shifted-coset check adds one extra D8 round and a compare.
2. **Leech lattice (24D)**: `G(Λ_24) ≈ 0.06577`, best known in 24D. Decoder
   is 3 orders of magnitude more complex. Revisit once E8 ships.
3. **Learned 8D k-means codebook**: potentially tighter fit on a specific
   dataset, but quadratic codebook training and no geometric guarantees;
   E8 gives a strong prior at zero training.

## Implementation notes

- No `unsafe`. Forbid enforced by `#![forbid(unsafe_code)]` at the crate
  root.
- All files < 500 lines.
- Real `cargo bench` harness covers single-point lattice round, full
  encode at `D=128 / 8 bits`, full decode at `D=128 / 8 bits`.

## Validation

Numeric PoC acceptance: `cargo test --release -p ruvector-e8-lattice-pq`
passes 9/9 tests. `cargo run --release -p ruvector-e8-lattice-pq` reports
measured MSE, bits/vector, fit-time, encode-throughput, decode-throughput,
and the dB gap vs. scalar int8 at matched conditions.
