# ADR-361: Signed Count-Sketch as a Zero-Multiply IP Prefilter

- **Status**: Proposed
- **Date**: 2026-12-10
- **Owner**: ruvector nightly research track
- **Related**: ADR-352 (Python SDK), ADR-359 (e-means), prior nightly research on
  butterfly rotation PQ, D4 lattice PQ, Hadamard SQ, RaBitQ rotation ensemble,
  bit-sliced Hamming, Cross-Polytope LSH — none of which use Count-Sketch.

## Context

Dimensionality reduction is a routine precursor to inner-product (IP) and cosine
scoring inside ruvector. The code paths that currently reduce `d` floats to `m`
floats fall into three families:

1. **Dense Gaussian JL projection** (used in various quantizer learn-time
   rotations, baseline for comparison). Cost: `O(d·m)` multiplies per vector.
   Memory for the matrix: `d·m·4` bytes.
2. **Structured orthogonal rotations** — Hadamard, butterfly, random
   Walsh-Hadamard, D4 lattice. Cost: `O(d log d)` multiplies, but with hard
   constraints on `d` (power-of-two or lattice-dimension multiples), and no
   dimension reduction (`m == d`).
3. **Sparse Rademacher / Achlioptas (density ≤ 1/3)**. Cost: expected
   `O(d·m/3)` adds, still proportional to `m`. Build cost dominates for
   short-TTL vectors.

None of these matches the ideal profile for an **IP prefilter**:
cheap-to-construct, cheap-to-apply-at-ingest, unbiased inner-product
estimator, backend-agnostic, trivially shardable. A vector DB taking burst
ingest (chat memory, log events, edge-captured embeddings) spends real wall
time on projection matrices. The workload is bottlenecked on projection, not
scan.

## Decision

Adopt the **signed Count-Sketch projection** (Charikar '02, Weinberger '09)
as a first-class prefilter projector in the ruvector stack, behind a
`Projector` trait that also includes `GaussianJL` and `SparseRademacher`
backends.

Count-Sketch assigns each input dimension `i ∈ [0, d)`:

- a **bucket** `h(i) ∈ [0, m)`, uniform
- a **sign** `s(i) ∈ {-1, +1}`, uniform

Projection of `x` is a single pass:

```
for i in 0..d:
    out[h(i)] += s(i) * x[i]   # one add; no multiply (sign is ±1)
```

For two inputs `a, b` the raw dot product of their sketches is an **unbiased
estimator** of `<a, b>`: `E[<Pa, Pb>] = <a, b>`. No normalisation needed.
Variance is governed by self-inner-product ‖a‖²·‖b‖² divided by `m`.

### Trait-based design

```rust
pub trait Projector: Send + Sync {
    fn input_dim(&self) -> usize;
    fn output_dim(&self) -> usize;
    fn project(&self, x: &[f32], out: &mut [f32]);
}
```

Implementations ship in `crates/ruvector-count-sketch-ip`:

- `CountSketch { bucket: Vec<u32>, sign: Vec<i8> }`
- `SparseRademacher { nz: Vec<Vec<(u32,i8)>>, scale: f32 }` (density 1/3)
- `GaussianJL { mat: Vec<f32> }`

A database integrates by owning a `Box<dyn Projector>`, calling `project` once
per ingest, and storing the `n × m` table alongside raw vectors. Query path
projects the query then scores the compact table; shortlist is reranked
against raw vectors for exact IP.

## Consequences

### Positive

- **Ingest-time projection becomes ~free.** Measured 0.015 s to project 20 000
  vectors at `d=256, m=256` vs 0.595 s for Gaussian — a **40× speed-up on
  table build** (see benchmarks in research doc).
- **State fits in two small `Vec`s** (`bucket`: `d` × `u32`; `sign`: `d` × `i8`)
  — `5 · d` bytes total. For `d=256`: 1 280 bytes. Gaussian baseline at
  `d=256, m=256`: 262 144 bytes — **205× smaller projector state**.
- **Unbiased IP estimator** with no re-scaling or centering needed.
- **Updates and inserts are branch-predictable adds**, friendly to vector
  databases backing high-churn workloads (agent memory, chat history, edge).
- **Composable**: nothing stops stacking Count-Sketch *after* a learned
  Hadamard whitening (ADR-track precedent, Hadamard SQ) — the sketch inherits
  the better-conditioned basis.

### Negative

- **Recall is similar to, not better than, Gaussian/Sparse Rademacher** at
  equal `m`. The win is on projection cost, not accuracy; Count-Sketch is a
  cost-optimised peer of its unbiased siblings, not a dominator.
- **Variance scales with ‖a‖²‖b‖²**: for high-norm, low-cosine pairs, the
  estimator is noisy. Mitigation: always rerank the shortlist with exact IP
  against raw (or quantised) vectors — a standard prefilter pattern.
- **No orthogonality guarantee** unlike Hadamard/butterfly. This matters only
  if you need isometric-ish preservation of the full basis; for Top-k IP
  prefiltering it does not.
- **Not a replacement for learned quantisation** (PQ, RaBitQ, D4). This sits
  *before* quantisation and *below* cost-sensitive paths where even JL is too
  expensive.

### Alternatives considered

1. **Reuse Gaussian JL everywhere.** Accurate, well-studied, but build cost
   linear in `d·m`. Measured 40× slower at `d=m=256`; the gap grows with `d`.
2. **Hadamard rotation.** `O(d log d)`, zero-storage. Does not reduce
   dimension. Useful as a preconditioner, not a prefilter.
3. **Sparse Rademacher (Achlioptas 1/3).** Matrix-based so row-by-row
   layout; ~33× slower build than Count-Sketch in our run. Same variance
   class.
4. **Learned LSH / Spherical LSH** (cross-polytope — prior ADR). Requires
   codebook training; Count-Sketch has none.
5. **Do nothing; rely on the quantiser.** Fine when ingest is slow and
   latency-insensitive. Breaks for agent-memory-style burst ingest.

## Rollout

1. Land `crates/ruvector-count-sketch-ip` (this PR; already behind a trait).
2. Expose `Projector` in `ruvector-core`'s index-build pipeline as an optional
   stage, gated by a feature flag.
3. Follow-up: a *streaming* variant that maintains the sketch under vector
   updates in place (`O(d)` update, no rebuild).
4. Longer-term: measure on real embedding corpora (BEIR, MS MARCO) vs the
   existing butterfly and Hadamard preconditioners.

## References

- Charikar, Chen, Farach-Colton. *Finding Frequent Items in Data Streams*.
  ICALP 2002.
- Weinberger, Dasgupta, Langford, Smola, Attenberg. *Feature Hashing for Large
  Scale Multitask Learning*. ICML 2009.
- Dasgupta, Kumar, Sarlos. *A sparse Johnson-Lindenstrauss Transform*. STOC
  2010.
- Clarkson, Woodruff. *Low-Rank Approximation and Regression in Input
  Sparsity Time*. JACM 2017.
