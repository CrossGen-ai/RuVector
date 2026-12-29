# ADR-362: Stochastic Rounding Scalar Quantization (SR-SQ)

**Status:** Proposed (nightly research)
**Date:** 2026-12-29
**Supersedes:** none
**Related:** ADR-359/360 (e-means), prior nightly SQ ADRs on bit-plane, entropy-balanced, variance-adaptive, Lloyd-Max, per-cluster, mixed-width ADC, mxfp6 microscaling

## Context

Every scalar-quantization crate in `ruvector-*` today rounds to the nearest
code at encode time. This matches FAISS, ScaNN, LVQ, mxfp6, NF4 and every
other mainstream vector-search SQ implementation. Round-to-nearest (RTN) is
*biased* — `E[Q(x)] ≠ x` in general — which systematically distorts L2 and
inner-product estimators when we score over `d` dimensions.

Low-precision deep-learning training solved this a decade ago with
stochastic rounding (SR): round up with probability proportional to the
fractional part. SR is unbiased in expectation, and the SIAM 2024 analysis
by Connolly & Higham gives a worst-case sum error of `O(u·sqrt(n))` where
RTN gives `O(u·n)`. That bound is *directly* the ADN/ADC scoring kernel used
by every ruvector index.

No shipping ANN library (surveyed arXiv 2023–2026, FAISS, Milvus, Qdrant,
Weaviate, LanceDB, pgvector) applies SR at index build time.

## Decision

Add a reusable `SqEncoder` trait with two implementations:

- `NearestEncoder` — deterministic round-to-nearest (behaviour-preserving
  baseline; what every existing crate already does).
- `StochasticEncoder` — seeded `ChaCha20Rng`-driven stochastic rounding,
  unbiased in expectation, byte-identical across runs with the same seed.

Ship both behind the same `Codebook` and `QuantizedSet` so every downstream
crate (`ruvector-variance-adaptive-sq`, `ruvector-per-cluster-sq-ivf`,
`ruvector-entropy-balanced-sq`, `ruvector-bit-plane-sq`,
`ruvector-sq-cascade-int4`) can A/B SR vs RTN without touching its decode
path.

Also ship an `SR-ensemble` recipe (encode `M` times with SR, average the
dequantized values, re-quantize with RTN) so users can recover SR's low
`|abs|` error at the same storage cost as RTN SQ8.

The crate is standalone (`[workspace]` in its own `Cargo.toml`) so stock
`cargo build --workspace` is unaffected, matching the pattern used by every
recent nightly-research crate (LPPS-IVF, learned-posting-prefix, etc.).

## Consequences

**Positive**

- One new, measurable knob (`rounding: RoundingMode`) for every SQ-based
  index in ruvector, with a reproducible seed path.
- Measured 52% reduction in signed L2² estimation bias at SQ8 on a GMM
  dataset (see research doc for numbers).
- SR-ensemble recipe keeps recall within 0.4 pp of RTN SQ8 while cutting
  bias in half, at **zero** extra query-time cost and identical storage.

**Negative / risks**

- Single-encode SR has higher per-dim variance than RTN. Below 6 bits the
  variance dominates; SR-ensemble is the right fallback, which costs `M×` at
  build time only.
- The RNG must be seeded for reproducible snapshots. Any crate adopting SR
  must plumb a seed into its build API and refuse `thread_rng()` in index
  code (enforceable via a `#[forbid(unsafe_code)]`-style lint + doc convention).
- Code review surface grows by one encoder path per SQ crate.

**Neutral**

- Encode throughput drops from ~70 Mvec/s (RTN) to ~3 Mvec/s (SR) in the
  reference single-thread implementation. Encode is a one-time build cost;
  query-time scoring is unchanged. Vectorised SR is a known optimisation
  (Agrawal et al. 2016, "Approximate Random Dropout") but out of scope for
  this ADR.

## Alternatives considered

1. **Learned rotations only (Hadamard / OPQ / ITQ).** Reduces the systematic
   bias by making the data-conditional distribution closer to uniform, but
   does not remove it. Composes cleanly *before* SR; not a replacement.
2. **Lloyd-Max / entropy-balanced codebooks** (existing ADRs). Minimises
   per-codepoint MSE but still uses RTN assignment — bias of RTN is baked in.
3. **Bias-corrected RTN**: subtract an empirically-measured per-dim mean
   offset after encoding. Works for a known query distribution; falls apart
   under distribution shift. SR works distribution-free.
4. **Dithering at search time only.** Equivalent to SR on the query side;
   useful but orthogonal — the index-side bias remains.

## Acceptance tests

- `cargo test --release -p ruvector-stochastic-rounding-sq` passes four
  tests, including `stochastic_is_unbiased_in_expectation` (averages 4000 SR
  encodings and asserts the mean is within 1/8 of a step of the true value)
  and `deterministic_bias_is_measurably_nonzero` (asserts `|SR signed bias|
  ≤ |RTN signed bias|` across 400 vectors × 50 queries).
- `cargo run --release --bin sr-sq-bench` prints the headline bias / recall
  numbers quoted in the research doc.

## Rollout

- Keep as standalone crate for this iteration (no workspace changes).
- Follow-up PRs can wire `SqEncoder` into `ruvector-variance-adaptive-sq`
  and `ruvector-sq-cascade-int4` behind a `rounding = "stochastic"` config
  key, with RTN as the default.
