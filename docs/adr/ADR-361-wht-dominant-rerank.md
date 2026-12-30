# ADR-361: Walsh-Hadamard Truncated Dominant-Coefficient Rerank

- **Status**: Proposed (nightly research, 2026-12-30)
- **Related**: ADR-003 (SIMD strategy), nightly `hadamard-sq-2026`,
  `conformal-ivf-shortlist-2026`, `multi-pivot-rerank-2026`.

## Context

Rerank is the stage after an IVF/HNSW shortlist narrows the candidate
set to a few hundred vectors per query. Memory bandwidth dominates:
dense f32 at d=256 costs 1 KiB per candidate, and PQ codes lose fidelity
on high-dot-product residuals. A representation that (a) stores fewer
bytes than f32, (b) scores faster than rotation-plus-SQ when codes fit
in cache, and (c) ships with a proven error bound for safe pruning
would unlock tighter shortlists.

Existing nightlies rotate (`hadamard-sq`, `butterfly-rotation-pq`) and
keep **all** coefficients. None exploit the energy concentration that
appears after an orthogonal rotation of non-isotropic embeddings.

## Decision

Introduce a new experimental crate `crates/wht-dominant-rerank` that
implements **Walsh-Hadamard Truncated Dominant-Coefficient Rerank
(WHT-DCR)**:

1. Forward WHT per vector (O(d log d), in-place, pure safe Rust).
2. Keep the top-k coefficients by magnitude as a sparse (u16 idx, f32
   value) list sorted by idx.
3. Store per-vector `tail_energy = ‖discarded coefficients‖²` so a
   Cauchy-Schwarz sandwich bound on `<x, y>` is available at query
   time.
4. Score two codes via merge-join over sorted indices.

Keep WHT-DCR experimental until it is evaluated on real embedding
spectra (SIFT, image, text) — see Consequences.

## Consequences

**Positive**

- Per-vector bytes drop from 4·d to 4+6·k. At d=256, k=32 that is 19%
  of dense f32.
- The tail-energy field enables proven-safe candidate pruning, unlike
  pure heuristic PQ-ADC lower bounds.
- Transform is parameter-free and zero-training: no codebook learning.
- Pure safe Rust, no SIMD required for correctness; opt-in SIMD later.

**Negative**

- On isotropic / whitened data the WHT spectrum is near-flat and recall
  degrades sharply (verified in this nightly's demo on random
  Gaussians). WHT-DCR is **not** a drop-in replacement for PQ.
- Merge-join on short codes is not faster than a dense inner product
  at d ≤ 256 on modern CPUs — the win is memory, not CPU.
- Requires power-of-two dim; non-aligned dims must be padded.
- Current encode is O(d log d) for the FWHT plus O(d log d) for sort.
  A size-k heap would be O(d log k) and is a quick follow-up.

**Operational**

- Added as a workspace member; builds and tests clean in isolation.
- 4 unit tests cover: WHT self-inverse up to scale, Parseval identity,
  exactness at k=d, and the Cauchy-Schwarz tail bound.
- Benchmark (criterion) and example (`demo`) produce real numbers, no
  mocks.

## Alternatives considered

1. **DCT / DFT truncation.** Similar in spirit but needs complex
   arithmetic or real-DCT tables. WHT is {+1, -1} only, trivially
   portable, and already used elsewhere in the repo.
2. **Random projection (FastJL, Count-Sketch).** Reduces dim but keeps
   all projected coordinates. Equivalent asymptotic footprint only when
   k ≈ d'. No spectrum concentration exploited.
3. **Keeping sign bits only (RaBitQ, cross-polytope LSH).** 1 bit per
   coefficient, extremely compact, but loses magnitude ordering that
   the top-k selection relies on. Complementary rather than
   alternative.
4. **Full-precision Hadamard rotation + 4-bit SQ** (`hadamard-sq`).
   Keeps all coefficients. Smaller k is the differentiator here.

## Scope and non-goals

- Not a scan index. WHT-DCR is a rerank layer on top of IVF or HNSW.
- No GPU path. Pure CPU, pure Rust.
- No persistence format yet; serialization is out of scope for this
  nightly.

## Next steps

Tracked in `docs/research/nightly/2026-12-30-wht-dominant-rerank/README.md`
§8. Priority order: (1) heap-based encode, (2) u8 value quantization,
(3) real embedding evaluation.
