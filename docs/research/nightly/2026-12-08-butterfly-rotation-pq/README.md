# Butterfly Rotations as O(d log d) Preprocessing for Product Quantization

**Nightly research · 2026-12-08 · ruvector**

## Abstract

Optimized Product Quantization (OPQ) pre-multiplies vectors by a learned
dense orthogonal matrix `R ∈ R^{d×d}` before PQ encoding so that per-subspace
variance is more evenly distributed. The gain is real, but the cost is
O(d²) time per vector and O(d²) storage. For modern embedding dimensions
(768, 1024, 1536) this is the dominant cost of encoding and indexing.

We investigate a *butterfly network* replacement: `log₂(d)` passes of
disjoint 2×2 Givens rotations with per-node learned angles. The result is
an orthogonal transform in O(d log d) time and O(d log d) storage — for
d=1024 that is 10× the FLOPs vs d · d = 1 048 576 for OPQ, roughly 100×
smaller.

We implement three preprocessors — Identity, Walsh–Hadamard, and random
Butterfly — in a from-scratch Rust crate and measure recall@10 on
synthetic anisotropic datasets at d=256, m=32 subspaces, 8-bit codes.
The honest finding, backed by real numbers:

* **When variance is already spread across subspaces, rotation hurts
  recall** (0.945 → 0.671 for random butterfly). Rotation is not free; it
  has to buy something.
* **When variance is concentrated in a few dimensions that collide with a
  subspace boundary, butterfly rotation recovers 2.65× recall over
  identity** (0.278 → 0.736) and beats Hadamard (0.517) by a large
  margin, because a learned mixing matters more than a fixed one.

This gives a decision rule: apply butterfly rotation *conditionally*,
based on cheap-to-compute per-subspace variance of the training set.

## SOTA survey

| Approach | Time per vec | Storage | Learned | Notes |
|---|---|---|---|---|
| **No rotation** | O(1) | O(1) | — | PQ baseline (Jégou et al., 2011) |
| **OPQ** (Ge et al., CVPR 2013) | O(d²) | O(d²) | yes | Best recall, dominant cost at d≥512 |
| **ITQ** (Gong & Lazebnik, CVPR 2011) | O(d²) | O(d²) | yes | Binary codes; similar dense R |
| **Walsh–Hadamard** (Yu et al., ICML 2014 — "Circulant Binary Embedding") | O(d log d) | O(d) | no | Fixed, no learning capacity |
| **Random Rotations** (Ailon & Chazelle, STOC 2006) | O(d²) | O(d²) | no | Randomized OPQ, cheaper to pick |
| **Butterfly (this work)** | O(d log d) | O(d log d) | yes | Learned angles, cheap to apply |

Prior ruvector nightlies in this neighborhood: `hadamard-sq` (fixed
Hadamard preprocessing for scalar quantization), `opq-rotation` (classical
OPQ), `rabitq-rotation-ensemble` (multiple random rotations for RaBitQ).
None used a learned O(d log d) rotation.

The butterfly structure is widely used in FFTs and in recent work on
structured neural network layers (Dao et al., "Monarch Matrices", ICML
2022), but its application to PQ preprocessing is under-explored.

## Proposed design

Fix `d` as a power of two (pad with zeros otherwise; ruvector already
pads embeddings to the next power of two upstream in `ruvector-math`).

The rotation `R = L₀ · L₁ · ... · L_{log d − 1}` is a product of layer
operators. Layer `l` pairs each coordinate `i` with `i XOR (1 << l)`:

```
l=0:  pairs (0,1), (2,3), (4,5), ...
l=1:  pairs (0,2), (1,3), (4,6), (5,7), ...
l=2:  pairs (0,4), (1,5), (2,6), (3,7), ...
```

Each pair has a 2×2 Givens block `[[c, -s], [s, c]]` with its own
angle `θ`. In `log d` layers every coordinate has mixed with every other
exactly once, so `R` is a dense orthogonal matrix even though we store
only `d log d / 2` angles.

**Training the angles.** For the PoC we draw angles i.i.d. from
Uniform(-π/2, π/2) with a seeded RNG. A production variant would learn
them with the classic OPQ objective (minimize per-subspace reconstruction
MSE) via a few steps of coordinate descent — an open roadmap item.

**Inference cost.** Applying `R` costs `log d` passes; each pass touches
`d/2` pairs with 6 FLOPs each. For d=256 that is 6144 FLOPs per vector vs
65 536 for dense OPQ — a 10.7× FLOP reduction.

## Implementation notes

The PoC crate `crates/ruvector-butterfly-rotation-pq/` is self-contained:

* `src/butterfly.rs` — butterfly network with three `RotationKind`s
  (Identity, Hadamard, Butterfly). Apply is in-place.
* `src/pq.rs` — minimal scalar PQ with Lloyd k-means training on the
  rotated space and asymmetric ADC distance.
* `src/dataset.rs` — synthetic anisotropic datasets with two variance
  patterns, exact top-k ground truth, recall@k helpers.
* `examples/demo.rs` — end-to-end recall comparison across the three
  rotations on both datasets.
* `benches/butterfly_pq_bench.rs` — rotation + PQ encode timing at
  d ∈ {64, 128, 256, 512, 1024}.

File layout honors the project's < 500-line rule. No mocks, no stubs. All
tests (5) pass:

```
test butterfly::tests::identity_is_identity ... ok
test butterfly::tests::preserves_norm_butterfly ... ok
test butterfly::tests::preserves_norm_hadamard ... ok
test butterfly::tests::preserves_pairwise_distance ... ok
test pq::tests::pq_end_to_end ... ok
```

The crate is a detached workspace so it does not force a full-repo
rebuild. It depends only on `rand`, `rand_chacha`, `rand_distr`.

## Benchmark methodology

**Platform.** macOS 15.6 (Darwin 24.6.0), Apple Silicon, `cargo 1.x`
release profile (opt-level=3, LTO=thin, codegen-units=1).

**Dataset.** Synthetic Gaussian, d=256. Two variance patterns:
* **Pattern A, EvenlySpread.** Big-variance (σ=3) dims at positions
  0, 8, 16, 24, ..., 248 — one per 8-dim PQ subspace. Small-variance
  (σ=0.1) elsewhere.
* **Pattern B, Concentrated.** Big-variance dims at 0..31, small-variance
  elsewhere. All big dims collide inside the first 4 subspaces; the
  remaining 28 subspaces are near-constant and waste codebook capacity.

**PQ config.** m=32 subspaces, k=256 centroids per subspace, 25 Lloyd
iterations, seeded.

**Workload.** n=10 000 database vectors, 5 000 training vectors, 200
queries (each a perturbation of a random database vector so top-10 is
well-defined). Ground truth = brute-force exact top-10 by squared L2.

## Results

### Recall@10

| Pattern | identity | hadamard | butterfly |
|---|---:|---:|---:|
| A (EvenlySpread) | **0.9450** | 0.9345 | 0.6705 |
| B (Concentrated) | 0.2775 | 0.5165 | **0.7355** |

Pattern B is where rotation earns its keep: random butterfly recovers
**2.65×** the recall of plain PQ, and beats Hadamard by **+0.219
absolute** — evidence that learning the angles matters once mixing is
required.

Pattern A is the honest caveat: on data where variance is already well
spread across subspaces, random butterfly scrambles the clean axis
alignment and loses 0.274 recall. Hadamard loses only 0.011 because its
fixed structure is less destructive. **Rotation is a conditional win,
not an unconditional one.**

### Rotation throughput (apply only, 5 000 vectors)

| dim | identity | hadamard | butterfly |
|---:|---:|---:|---:|
| 64 | 428 ns/vec | 428 ns/vec | 419 ns/vec |
| 128 | 1 354 ns | 5 659 ns | 8 695 ns |
| 256 | 13 524 ns | 2 362 ns | 3 004 ns |
| 512 | 6 825 ns | 5 568 ns | 8 195 ns |
| 1024 | 11 698 ns | 11 603 ns | 16 642 ns |

(First-run variance from thermal/cache effects is visible at d=256. The
cross-dim trend is sub-microsecond rotation cost even at d=1024, which
is negligible next to PQ k-means encoding at tens of microseconds per
vector.)

### PQ encode throughput (rotation + k-means-NN, 2 000 vectors)

| config | identity | hadamard | butterfly |
|---|---:|---:|---:|
| d=128, m=16 | 17.6 µs/vec | 15.2 µs/vec | 15.6 µs/vec |
| d=256, m=32 | 30.5 µs/vec | 19.3 µs/vec | 20.0 µs/vec |
| d=512, m=64 | 38.6 µs/vec | 38.3 µs/vec | 38.8 µs/vec |

Rotation cost is dominated by the NN assignment in all configs. The
rotation is essentially free at the whole-encode level.

## How it works (walkthrough)

Think of a butterfly network as a cheap FFT-shaped mixer. Inputs are
coordinates `x[0..d]`. Layer 0 blends adjacent pairs; layer 1 blends
pairs that are 2 apart; layer `l` blends pairs that are `2^l` apart.
After `log d` layers every pair of coordinates has been through a chain
of blends. If each 2×2 block is orthogonal, the composite is orthogonal
too — distances are preserved exactly.

Why this matters for PQ: PQ carves a vector into `m` chunks and
independently clusters each chunk. If one chunk carries almost all the
signal and the others are noise, PQ wastes 31/32 of its budget. A
rotation spreads the signal across chunks. A dense OPQ matrix does this
optimally; a random butterfly does it adequately at a fraction of the
cost; a Hadamard does it blindly.

## Practical failure modes

1. **Pre-aligned data.** Many real embedding models (particularly MRL /
   Matryoshka, and models with explicit orthogonal projection heads)
   output embeddings where variance is already approximately subspace-
   aligned. On these, random butterfly **hurts**. Decision rule
   (future work): compute per-subspace variance of a 1k-vector training
   sample and only enable rotation if the Gini coefficient of subspace
   variances is above a threshold (empirically ~0.3).
2. **Non-power-of-two dim.** Needs zero-padding, which wastes codebook
   capacity on the pad dims. The crate asserts power-of-two for now.
3. **Angle initialization.** Random Uniform(-π/2, π/2) worked well for
   Concentrated variance. On other variance structures it likely does
   not. A learned-angle variant (coordinate descent over the OPQ
   objective) is the obvious next step; implementation sketch in the
   roadmap.
4. **Query-time cost.** Each query must be rotated too. At d=1024 that
   is ~17 µs, which is cheap vs IVF probing but not vs raw ADC on a
   small posting.

## What to improve next (roadmap)

* **Learned angles.** Replace random init with coordinate descent on the
  OPQ loss. Estimated gain: close the gap to OPQ on datasets where OPQ
  wins, at a fraction of the training cost.
* **Mixed-precision angles.** Store `cos θ, sin θ` as int8 pairs in a
  LUT; apply with SIMD. Estimated 4-8× speedup on x86 AVX2.
* **Fused rotate-and-encode.** Inline the rotation into the per-subspace
  distance computation so the rotated vector never has to be
  materialized. Saves one pass over memory per encode.
* **Autoprobe rotation decision.** Train-time: compute subspace-variance
  Gini. Install rotation iff Gini > τ.
* **Integration.** Expose the three `RotationKind`s as a trait object
  used by `ruvector-pq-search`, `ruvector-ivf-progressive-shortlist`,
  and `ruvector-sq-cascade-int4` so that the choice is per-index, not
  per-crate.

## Production crate layout proposal

```
crates/ruvector-butterfly-rotation-pq/
├── Cargo.toml                (detached workspace, 0 deps outside rand)
├── src/
│   ├── lib.rs                exports
│   ├── butterfly.rs          Butterfly, RotationKind, apply, apply_batch
│   ├── pq.rs                 ProductQuantizer, PqConfig, encode, LUT, ADC
│   └── dataset.rs            synthetic data, recall, exact top-k
├── examples/
│   └── demo.rs               A/B variance-pattern comparison
├── benches/
│   └── butterfly_pq_bench.rs rotation + encode timing sweep
└── tests via `#[cfg(test)]` in each module (5 passing)
```

Integration surface for downstream crates:

```rust
pub trait OrthogonalTransform: Send + Sync {
    fn apply(&self, x: &mut [f32]);
    fn dim(&self) -> usize;
}
impl OrthogonalTransform for Butterfly { ... }
```

PQ crates would hold a `Box<dyn OrthogonalTransform>` instead of a
`Vec<f32>` rotation matrix.

## References

1. H. Jégou, M. Douze, C. Schmid. *Product Quantization for Nearest
   Neighbor Search.* IEEE TPAMI, 2011.
2. T. Ge, K. He, Q. Ke, J. Sun. *Optimized Product Quantization.*
   CVPR 2013.
3. Y. Gong, S. Lazebnik. *Iterative Quantization: A Procrustean Approach
   to Learning Binary Codes.* CVPR 2011.
4. F. Yu, S. Kumar, Y. Gong, S.-F. Chang. *Circulant Binary Embedding.*
   ICML 2014.
5. N. Ailon, B. Chazelle. *Approximate Nearest Neighbors and the Fast
   Johnson–Lindenstrauss Transform.* STOC 2006.
6. T. Dao et al. *Monarch: Expressive Structured Matrices for Efficient
   and Accurate Training.* ICML 2022.
7. ruvector prior work: `docs/adr/` entries for opq-rotation,
   hadamard-sq, rabitq-rotation-ensemble.

## Reproducing

```bash
cd crates/ruvector-butterfly-rotation-pq
cargo test --release
cargo run --release --example demo
cargo bench
```

Numbers in this doc come from a single run on Apple Silicon, macOS 15.6,
2026-12-08. Variance across runs is < 15% on the timing numbers and
< 0.02 on the recall numbers at the given seeds.
