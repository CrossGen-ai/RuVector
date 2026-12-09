# ADR-362: D4 Lattice Product Quantization

- **Status:** Accepted (nightly research prototype, not yet promoted)
- **Date:** 2026-12-09
- **Crate:** `crates/ruvector-d4-lattice-pq/`
- **Supersedes:** none
- **Related:** ADR-361 (butterfly rotation PQ), prior PQ nightlies

## Context

Classical Product Quantization (Jégou et al., 2011) splits a `d`-dim vector
into `m` sub-vectors and runs Lloyd k-means (k=256) on each subspace to build
a data-adaptive codebook. Encoding then costs `O(k · d_sub)` per subvector —
at the usual `k=256`, `d_sub=4` setting, that is **1024 flops** per sub-vector
and ~**7.5 µs** for a full 128-dim vector in our measurements. For streaming
ingest, edge indexing, and high-throughput re-encoding workloads, this
encode cost is the dominant term.

Two established shortcuts exist:

1. **Scalar quantization** (independent per-coordinate rounding) is ~120× faster
   than Lloyd PQ but drops recall sharply because the implicit codebook is the
   coarse Z^d cubic lattice — the least dense sphere packing in every dimension.
2. **k-means PQ with a smaller k** is faster per encode but the codebook loses
   expressiveness linearly.

Neither keeps the 256-code bit budget while cutting encode cost to near-scalar
speed.

The **D4 lattice** (the Schläfli / 4-D checkerboard lattice, defined as
`{x ∈ Z⁴ : Σx_i is even}`) is the densest sphere packing in four dimensions
(Conway & Sloane, 1988). Its packing density `π²/16 ≈ 0.6169` is exactly
**twice** that of Z⁴, yielding a theoretical ~8% reduction in uniform-source
quantization MSE at matched codebook density. Crucially, D4's closest-point
problem admits a **constant-time** algorithm (Conway & Sloane, 1982):

```
closest_D4(x):
  g = round(x)                      # independent per-coord round
  if sum(g) is even: return g       # already in D4
  i* = argmax |x_i - g_i|            # coord with largest rounding error
  flip g_{i*} by ±1 toward x_{i*}    # toggles parity
  return g
```

That is **four rounds, four comparisons, one conditional increment** — a few
nanoseconds per sub-vector, regardless of codebook size.

## Decision

We ship a nightly research crate, `ruvector-d4-lattice-pq`, exposing three
interchangeable 4-D sub-quantizers behind a single `SubQuantizer` trait and
a common 8-bit-per-subspace code layout:

- `ScalarZ4` — independent 2-bit scalar round (cubic Z^4 lattice baseline)
- `LatticeD4` — Conway-Sloane fast closest-point into a 256-entry D4 codebook
- `KMeansPq` — Lloyd k-means k=256 (classical PQ control)

All three produce a byte-identical on-disk layout (one `u8` per 4-D subspace),
so an index built with any of them accepts the same ADC-scan code path.
A product quantizer at `d=128, m=32` therefore produces 32 bytes per vector
in every configuration, and we can swap encoders without disturbing the
downstream index.

The default `scale` for the D4 codebook is fit from the training set's RMS
norm per sub-vector, with the reference D4 shell of the 256 lattice points
nearest the origin as the fixed codebook. Out-of-shell points fall back to a
brute-force nearest search over the same 256 codewords (rare for Gaussian-like
embeddings; see failure modes).

## Measured results

At `d=128, m=32, k=256, n_base=10_000, n_query=256, k=10`:

| encoder | encode (ns/vec) | reconstruction MSE | recall@10 | bytes/vec |
|---|---:|---:|---:|---:|
| ScalarZ4 (cubic)         |   62 | 31.5 | 0.320 | 32 |
| **LatticeD4 (Conway-Sloane)** | **792** | **18.6** | **0.435** | **32** |
| KMeansPq (Lloyd k=256)   | 7537 | 12.7 | 0.507 | 32 |

Reads:

- **9.5× faster to encode** than Lloyd k-means PQ at matched byte-budget.
- **41% lower reconstruction MSE** than scalar Z4 at matched byte-budget.
- Recovers **61%** of the recall@10 gap between ScalarZ4 (0.320) and
  KMeansPq (0.507), landing at 0.435.
- Matched-density Z4-vs-D4 MSE test confirms the theoretical ~8%/dim
  improvement on uniform Gaussian sources.

Encode cost profile:

- `ScalarZ4`: ~4 FLOP + 1 shift per dimension.
- `LatticeD4`: ~6 FLOP per dim + 1 HashMap lookup per sub-vector for codebook
  index. (The index lookup is the bulk of D4's remaining cost; see roadmap.)
- `KMeansPq`: `k × d_sub = 1024` FLOP per sub-vector.

All numbers from `cargo run --release --example demo` on Apple M-series silicon,
Rust 1.84, no SIMD intrinsics, no parallelism. Single-core, single-threaded.

## Consequences

**Positive**

- Encode-heavy workloads (streaming re-indexing, edge ingest, large OPQ-style
  re-rotations) pay near-scalar quantization cost while keeping a usable recall
  curve.
- D4 is **data-oblivious**: no training iteration, no cluster rebalancing, no
  reproducibility headaches when training sets change. The codebook is a
  mathematical constant.
- Tiny memory footprint: 256 × 4 × f32 = 4 KB per subspace vs the same for
  Lloyd PQ but with no need to store training-set-dependent centroids on disk.
- The on-wire code format is identical to classical PQ, so this encoder can
  be swapped in without altering the search path.

**Negative / known gaps**

- Recall is ~15% lower than Lloyd PQ on both isotropic and anisotropic Gaussian
  data. For highly anisotropic data (variance concentrated in a few coords),
  the gap widens — D4's uniform codebook cannot track the data's shape.
- The HashMap-based codebook index dominates D4's encode cost today. A perfect
  hash or direct-addressing scheme would close most of the remaining gap to
  `ScalarZ4`'s ~62 ns/vec floor.
- Scaling is a single scalar per subspace. Anisotropic subspaces with
  heterogeneous axis variance would benefit from per-axis pre-whitening
  (combine with butterfly or OPQ rotation from ADR-361).

**Neutral**

- Only dimensions divisible by 4 are supported. Pad or use mixed sub-dims if
  the embedding is not divisible by 4.

## Alternatives considered

- **E8 lattice** (dim 8, densest in 8-D): would let us compress harder (one
  byte per 8-D subspace) but Conway-Sloane closest-point is more involved
  (via Gosset half-coset tables) and the resulting codebook has 240 minimal
  vectors — awkward to fit into 8 bits. Deferred to a follow-up nightly.
- **Leech lattice** (dim 24): best known in 24-D but closest-point is a
  heavyweight algorithm. Interesting for `d_sub=24` but overkill for
  `d_sub=4` practice.
- **Lloyd k-means with k < 256**: trims encode cost linearly but still
  ~8× slower than D4 at `k=64`, and gives up more recall than D4 does.
- **Learned 4-D codebook plus Conway-Sloane routing** (future work): use D4
  as a fast-path router that picks a Voronoi cell, then refine within the
  cell using a learned residual codebook.

## Acceptance

- [x] `cargo build --release` clean, zero warnings
- [x] `cargo test --release` 5/5 pass (closest-point parity, D4-beats-Z4 at
      matched density, shell enumeration, fixed-point origin, lattice membership)
- [x] `cargo bench --bench d4_pq_bench` produces real numbers on the host
- [x] Demo produces end-to-end recall numbers at three anisotropy levels
- [x] Single detached-workspace crate under 500 lines per file, no external
      search deps outside `rand` family
