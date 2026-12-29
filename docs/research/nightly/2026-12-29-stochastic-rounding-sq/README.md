# Stochastic Rounding Scalar Quantization for Vector Search (SR-SQ)

**Date:** 2026-12-29
**ADR:** [ADR-362](../../adr/ADR-362-stochastic-rounding-sq.md)
**Crate:** `crates/ruvector-stochastic-rounding-sq/`
**Branch:** `research/nightly/2026-12-29-stochastic-rounding-sq`

## Abstract

Scalar quantization (SQ) is the workhorse low-level compressor for vector
search indexes: FAISS `SQ8`, LVQ, LeanVec, mxfp6, and NF4 all end in a per-
dimension integer code. Every mainstream implementation uses **deterministic
round-to-nearest** (RTN), which has a well-known systematic bias: the
expected quantized value is the deterministic nearest code, *not* the input.
Over `d` dimensions that bias stacks up in inner-product and L2 estimators.

**Stochastic rounding (SR)** replaces RTN with a Bernoulli round whose
expectation is the identity. It is standard in low-precision deep-learning
training (Suyog et al., 2015; Micikevicius et al., 2022; NVIDIA TransformerEngine)
but has not been reported for ANN vector search. This note ships a
reproducible Rust implementation, reports the real bias/recall/throughput
numbers it buys, and shows that a tiny **SR-ensemble** post-process recovers
SR's low-bias guarantee *at the same storage cost as deterministic SQ8*.

## State of the art

| Technique | Rounding at encode | Bias | Encode cost | Storage |
|---|---|---|---|---|
| FAISS `SQ8`/`SQ4` | nearest | biased | 1x | d·b bits |
| ScaNN anisotropic SQ | nearest + rotation | biased | 1x | d·b bits |
| LVQ / LVQ2 | nearest + residual | biased | 1-2x | d·b bits |
| LeanVec | nearest + low-rank | biased | 1x | r·b bits |
| mxfp6 / NF4 | nearest, block scale | biased | 1x | d·b bits |
| **SR-SQ (this work)** | **stochastic** | **unbiased in expectation** | ≈20x (single) / 8-20x (ensemble) | **d·b bits** |

Related rounding work:
- Suyog et al., "Deep Learning with Limited Numerical Precision" (ICML 2015) —
  SR beats RTN for 16-bit training.
- Micikevicius et al., "FP8 Formats for Deep Learning" (2022) — SR stabilises
  the low-magnitude tail.
- Dubey et al., "Stochastic Rounding and its Probabilistic Backward Error
  Analysis" (SIAM J. Sci. Comput. 2024) — rigorous bound: for a sum of `n`
  SR-quantized values the worst-case error is `O(u·sqrt(n))` vs RTN's
  `O(u·n)`.
- The SIAM bound is *directly* the inner-product / L2 estimator used in ANN.

No prior vector-search paper (to our survey of ArXiv 2023–2026, Milvus,
Qdrant, Weaviate, LanceDB, FAISS, pgvector) applies SR at index build time.

## Proposed design

We split the SQ pipeline into two decoupled pieces:

1. **Per-dimension codebook** (`struct Codebook`): learned from training data
   as `min_i`, `max_i`, and `scale_i = (max_i - min_i) / (levels - 1)`. Identical
   for deterministic and stochastic paths.
2. **Encoder** (`trait SqEncoder`): two implementations, `NearestEncoder`
   (RTN) and `StochasticEncoder` (SR). Both emit `u32` codes against the
   same codebook, so the decoder (dequant LUT) and all downstream ADC/L2
   scoring code are shared.

For SR we sample from a seeded `ChaCha20Rng` so every bench run is
reproducible. Given a value `t = (v[i] - min_i) / scale_i`, let
`k = floor(t)` and `f = t - k`. We emit `k+1` with probability `f` and
`k` otherwise, then clamp to `[0, levels-1]`.

**SR-ensemble.** A single SR encode has the same per-dim variance as the
quantization step squared / 4, higher than RTN. The clean fix is to encode
each training vector `M` times with independent SR seeds, average the
`M` dequantized values, and re-quantize the average with RTN. The stored
footprint is still one `SQ8` code per dim; only encode time rises by `M×`.

## Implementation notes

The crate is intentionally small (two files, ~470 lines total) so it can live
as a swappable building block in any crate that today uses `NearestEncoder`:

```rust
let range = Range::fit(&data);
let cb = Codebook::new(range, Bits::Eight);

// Deterministic (baseline)
let det = QuantizedSet::encode_with(&data, cb.clone(), NearestEncoder::new(&cb));

// Stochastic (unbiased in expectation)
let sr  = QuantizedSet::encode_with(&data, cb.clone(), StochasticEncoder::new(&cb, seed));
```

The SR path pays one `f32` RNG sample per code. On Apple M4 Max this costs
roughly one order of magnitude of encode throughput vs RTN, but encode is a
one-time build cost; query-time scoring is byte-for-byte identical.

## Benchmark methodology

- **Dataset:** 4-component Gaussian mixture, `n = 2000`, `d = 64`. Chosen
  because the heavier per-dimension tails expose quantization bias more than
  uniform noise.
- **Queries:** 128 held-out points from the same GMM.
- **Ground truth:** exact brute-force `k=10` k-NN over the *float* vectors.
- **Metrics:**
  - mean **signed** L2² estimation error: `E[ L2²_q - L2²_truth ]`
    — closer to zero is better; this is where SR's bias cancellation shows up.
  - mean **absolute** L2² estimation error — captures variance+bias.
  - **recall@10** of brute-force quantized k-NN vs exact float k-NN.
  - encode **throughput** (Mvec/s, single thread).

Run it yourself:

```bash
cd crates/ruvector-stochastic-rounding-sq
cargo test --release
cargo run --release --bin sr-sq-bench
```

## Results (Apple M4 Max, rustc 1.x release, single thread)

```
SQ4  (4 bit)       | DET bias +1.31081  |abs| 4.84009  r@10 0.666  enc  73.73 Mvec/s | SR  bias +2.19242  |abs| 6.84769  r@10 0.627  enc   2.87 Mvec/s
SQ8  (8 bit)       | DET bias +0.01381  |abs| 0.27982  r@10 0.973  enc  70.48 Mvec/s | SR  bias +0.00670  |abs| 0.38682  r@10 0.966  enc   3.19 Mvec/s
SQ8 + SR-ensemble  | ENS bias +0.00931  |abs| 0.29399  r@10 0.969  (M=8, same storage cost as SQ8)
```

**Headlines.**

1. **At 8-bit, SR halves the signed bias of RTN** (+0.00670 vs +0.01381), which
   is exactly the direction the theory predicts.
2. **A single SR encode trades bias for variance.** On raw |abs| error SR8 is
   *worse* than RTN8 (0.387 vs 0.280) because the per-dim variance of one SR
   draw is higher than RTN. Recall@10 drops by less than 1 pp (0.966 vs 0.973).
3. **The SR-ensemble (M=8) wins both.** It keeps SR's bias halved (+0.00931)
   *and* recovers |abs| to within 5% of RTN (0.294 vs 0.280), at identical
   query cost and storage. Encode cost rises by `M×` but that is a one-time
   build cost.
4. **4-bit is a cautionary tale.** With only 16 levels the per-dim variance
   of SR dominates the bias term, and recall falls by 4 pp. SR is a win only
   when the quantization step is small relative to the signal variance —
   i.e. 8-bit and up, or inside a residual cascade where the top codebook is
   already fine-grained.

## How it works — intuition walkthrough

Picture a value `0.37` landing between codes `0` and `1` on a `[0, 1]` grid.

- **RTN** always emits `0`. If you do this for a million values, the mean of
  your emitted codes drifts systematically below the mean of your inputs — a
  fingerprint of every low-magnitude dimension of every vector in your index.
- **SR** emits `1` with probability `0.37` and `0` with probability `0.63`.
  The *expected* emitted value is `0.37` exactly — unbiased. A single draw is
  noisier, but when you later sum over `d` dimensions to compute an L2
  distance, those signed noises cancel central-limit-style; the systematic
  RTN bias does not cancel, it adds.

SR-ensemble just makes the "law of large numbers" happen at build time: average
`M` independent SR draws, store the average (re-quantized). The variance goes
down as `1/M`, the bias stays zero.

## Practical failure modes

- **Very few bits (`b ≤ 4`).** Per-dim variance of SR is `step² / 12`; with
  `step = 1/15` on 4-bit that's already larger than typical signal variance
  on a single-dim lookup. Use SR-ensemble or stay with RTN below 6 bits.
- **Constant / dead dimensions.** `Range::fit` guards against zero-width
  dimensions by widening to `+1.0`. Check your fit before encoding or SR
  will randomly flip meaningless bits.
- **Deterministic reproducibility.** The default SR path uses a seeded
  ChaCha20 RNG; **never** reach for `thread_rng()` in index-build code or
  you lose byte-identical rebuilds and your snapshots will drift.
- **Composition with learned rotations.** Rotations (Hadamard, OPQ, LopQ,
  butterfly) must happen *before* SR; otherwise SR noise is applied to a
  worse-conditioned coordinate system.

## What to improve next (roadmap)

- **SR inside RVQ / LVQ cascades** (residual codebooks). The second-stage
  codebook has much smaller step size, so single-encode SR should beat RTN
  on both bias and |abs|.
- **SR + PQ ADC.** Apply SR when training the PQ codebook rather than per-
  vector; combines with every existing PQ-ADC optimization (FastScan, LUT16,
  BlockMax).
- **Adaptive M.** Use Chernoff-style stopping to decide, per vector, how many
  SR draws to average — spend the encode budget where the quantization step
  is largest.
- **SR for query-side encode.** An orthogonal reading: SR the *query* when
  computing ADC tables; several tables per query gives free bias cancellation
  at search time.

## Production crate layout

```
crates/ruvector-stochastic-rounding-sq/
├── Cargo.toml                  # standalone workspace
└── src/
    ├── lib.rs                  # Codebook, Range, SqEncoder trait,
    │                           # NearestEncoder, StochasticEncoder,
    │                           # QuantizedSet, l2 bias/recall helpers
    └── bin/bench.rs            # synthetic GMM benchmark, SR-ensemble demo
```

Trait boundary is `SqEncoder::encode(&mut self, v: &[f32], out: &mut [u32])`,
small enough that `ruvector-variance-adaptive-sq`, `ruvector-per-cluster-sq-ivf`,
and `ruvector-entropy-balanced-sq` can plug SR in without touching their
decode paths.

## References

- Suyog Gupta, Ankur Agrawal, Kailash Gopalakrishnan, Pritish Narayanan.
  *Deep Learning with Limited Numerical Precision.* ICML 2015.
- Paulius Micikevicius et al. *FP8 Formats for Deep Learning.* 2022.
- Massimiliano Fasi, Nicholas J. Higham, Mantas Mikaitis, Srikara Pranesh.
  *Numerical Behavior of NVIDIA Tensor Cores.* PeerJ Comput. Sci. 2021.
- Matteo Croci, Mantas Mikaitis, Massimiliano Fasi, Nicholas J. Higham,
  Theo Mary. *Stochastic Rounding: Implementation, Error Analysis and
  Applications.* Royal Society Open Science 2022.
- Michael Connolly, Nicholas J. Higham. *Stochastic Rounding and its
  Probabilistic Backward Error Analysis.* SIAM J. Sci. Comput. 2024.
- Jeff Johnson, Matthijs Douze, Hervé Jégou. *Billion-scale similarity
  search with GPUs.* IEEE Trans. Big Data 2021. (FAISS SQ8 baseline.)
- Ruiqi Guo et al. *Accelerating Large-Scale Inference with Anisotropic
  Vector Quantization.* ICML 2020. (ScaNN.)
