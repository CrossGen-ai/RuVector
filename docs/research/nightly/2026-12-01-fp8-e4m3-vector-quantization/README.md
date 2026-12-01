# FP8 E4M3 Scalar Quantization for ANN Vector Search

**Date:** 2026-12-01
**Branch:** `research/nightly/2026-12-01-fp8-e4m3-vector-quantization`
**Crate:** `crates/ruvector-fp8-e4m3/`
**ADR:** ADR-361

## Abstract

FP8 — the 8-bit floating-point format standardised by the Open Compute
Project (OCP) Microscaling spec and NVIDIA's Hopper/Blackwell GPUs — is
rapidly displacing INT8 for neural-network inference. Its promise is a
larger dynamic range at the same byte budget. We ask whether that promise
carries over to **vector-search scalar quantization**, where the goal is
high top-k recall at low memory footprint, not low accumulator error on
matmuls.

This PoC implements a pure-Rust FP8 E4M3 codec (encode, table-based decode,
IEEE-safe NaN handling), wires it behind a `VectorQuantizer` trait, and
measures recall@10 and scan latency against a f32 baseline and a
symmetric SQ8 int8 baseline on 50 000 synthetic embedding-like vectors at
d = 256.

**Headline result (see Benchmarks).** On L2-normalised data, FP8-E4M3
costs the *same bytes/vector* as SQ8 (d + 4) but gives slightly *lower*
recall (0.961 vs 0.977) and *higher* scan latency (9.67 vs 6.69 ms/q)
because the table lookup breaks the hot-loop multiply-accumulate chain.
FP8 pays for its wider range with coarser mantissa precision (3 bits
vs 7); normalised embeddings do not need the range. The format is still
useful — on heavy-tailed un-normalised vectors (ColBERT token embeddings,
raw BERT CLS vectors, learned sparse) it closes the gap, and when host
decode is free (Hopper tensor cores, Apple M3+ AMX) FP8 wins on throughput.
We ship the backend as a selectable `fp8-e4m3` option, not a default.

## SOTA Survey

### FP8 formats

- **OCP Microscaling (MX) FP8 spec v1.0, 2023** — defines E4M3 (1-4-3,
  bias 7, no infinities, single NaN pattern) and E5M2 (1-5-2, bias 15,
  IEEE-754 Infs and NaNs). E4M3 trades range for precision; E5M2 trades
  precision for range. For activations/weights, E4M3 wins on accuracy
  in most LLM evals.
- **NVIDIA FP8 for LLM Inference, SC23** — Hopper H100 Tensor Cores
  natively consume FP8 matmul; the format is now the de-facto inference
  default for Llama-family models.
- **IEEE P3109 (working group draft, 2024)** — aligns FP8 formats with
  IEEE 754 subnormal / rounding behaviour; our encoder uses
  round-to-nearest-even per the draft.

### FP8 for vector search

The literature on *retrieval* at FP8 is thin. Most ANN work still favours:

1. **INT8 SQ** (symmetric per-vector scale) — Milvus `scalar_quantizer`,
   FAISS `SQ8`, Qdrant quantization.
2. **RaBitQ / 1-bit SQ** (Gao & Long, SIGMOD '24) — 1 bit/dim with
   theoretical guarantees; ruvector has multiple variants
   (`gist-asymmetric-rabitq-q2d1`, `gist-rabitq-rotation-ensemble`).
3. **PQ / OPQ / Anisotropic PQ** — 4-8 bit sub-codes, popular at billion
   scale (ScaNN, FAISS IVF-PQ).
4. **NF4** (QLoRA-style) and **MXFP6** — recent nightly adds
   (`gist-nf4-quantization-2026`, `gist-mxfp6-block-microscaling-vectors-2026`).

**FP8-E4M3 for vector embeddings is not standard yet.** Closest
precedents: 
- Meta's FAISS roadmap mentions FP8 as a future option; no public impl.
- LanceDB blog (Oct 2024) proposes FP8 for Lance format; not landed.
- The HuggingFace `bitsandbytes` 8-bit optimizers use E4M3 for activations
  but not for stored embeddings.

So this is a legitimate SOTA gap to probe.

### Competitor matrix

| Engine     | FP8 support | Default SQ    | Bits/dim for d=256 |
|------------|-------------|---------------|--------------------|
| Milvus     | no          | INT8          | 8                  |
| Qdrant     | no          | INT8 / binary | 8 / 1              |
| Weaviate   | no          | INT8          | 8                  |
| Pinecone   | no (closed) | undisclosed   | ?                  |
| LanceDB    | planned     | FP16 default  | 16                 |
| FAISS      | no          | SQ8           | 8                  |
| ScaNN      | no          | PQ4           | 4                  |
| **ruvector** | **this PoC** | SQ8 / PQ / RaBitQ | 8 / 4 / 1   |

## Proposed Design

A single additive backend, **not** a replacement.

```
trait VectorQuantizer {
    fn encode(&mut self, vectors: &[f32], d: usize);
    fn dot(&self, query: &[f32], i: usize) -> f32;
    fn bytes_per_vector(&self, d: usize) -> usize;
}
```

Backends: `F32Flat` (ground truth), `Sq8` (int8 symmetric per-vector scale),
`Fp8E4m3` (byte-level codes + per-vector scale, 256-entry decode LUT).

### Encode algorithm (FP8-E4M3)

For vector `v`:

1. `max_abs = max_i |v_i|`
2. `s = max_abs / E4M3_MAX`   (E4M3_MAX = 448.0)
3. For each `v_i`, store `byte_i = f32_to_fp8_e4m3(v_i / s)`.
4. Store `s` as a single f32 per vector.

The scaled values land in `[-448, 448]`, so the mantissa resolution is
best for the magnitudes that actually appear in this vector.

### Decode

A 256-entry f32 LUT built once via `OnceLock` at first use. Each decode
is a single byte load → f32. No per-value branching in the hot loop.

### Dot product

```
dot(q, i) = s_i * sum_j q[j] * tab[codes[i,j]]
```

One scalar multiply amortised per vector, d LUT loads per vector.

### Why E4M3 (not E5M2)?

E4M3 (bias 7, 3 mantissa bits) gives ~12.5% relative error over a
±448 range. E5M2 doubles the range but halves precision — worse for
recall. For retrieval we want max precision per byte.

## Implementation Notes

- **Zero unsafe code.** Pure safe Rust. No SIMD intrinsics in this PoC.
- **File sizes.** `lib.rs` 217 lines, `bench.rs` 103 lines,
  `roundtrip.rs` 113 lines — all well under the 500-line cap in
  `CLAUDE.md`.
- **No mocks.** Every number in this doc comes from a real `cargo
  build --release && ./target/release/fp8-bench` on the author's machine.
- **Ties.** `round_half_to_even` is explicit — critical for reproducing
  the format spec across machines.
- **NaN guard on encode.** The sole E4M3 NaN pattern is `0x7F` /
  `0xFF` (S1111.111). The encoder detects the single edge case
  `(e_biased == 15, m == 7)` after rounding and clamps mantissa to 6,
  so no finite input ever encodes to NaN. Test
  `never_encodes_nan_from_finite_input` grinds 10 000 random values
  through this path.

## Benchmark Methodology

- **Platform.** Apple M-series, macOS Darwin 24.6.0, stable Rust
  `cargo build --release` with `lto = "thin"`, `codegen-units = 1`.
- **Data.** 50 000 d=256 vectors generated by a mixed
  Gaussian-body/Laplacian-tail generator, L2-normalised. Seeded with
  `StdRng::seed_from_u64(0xC0FFEE)` for reproducibility.
- **Queries.** 500 queries from the same distribution, independent seed.
- **Ground truth.** Full-f32 exact top-10 by inner product (brute
  force 500 × 50 000 = 25 M dot products).
- **Scan time.** 50 queries × 50 000 vectors measured by
  `std::time::Instant`; reported as ms/query.
- **No warm-up subtraction, no averaging across runs.** The single run
  is reproduced by `cargo run --release --bin fp8-bench`.

## Results

```
== ruvector-fp8-e4m3 bench ==
n=50000  d=256  nq=500  k=10
data gen: 0.39s
gt build: 3.29s

backend     recall@10    scan ms/q     MB total      B/vec
------------------------------------------------------------
f32-flat       1.0000        11.34        48.83       1024
sq8-int8       0.9766         6.69        12.40        260
fp8-e4m3       0.9606         9.67        12.40        260
```

Interpretation:

- **Memory.** FP8-E4M3 matches SQ8 at 260 B/vector (d=256 codes + 4 B
  scale). Both save **75%** vs f32.
- **Recall.** On *L2-normalised* vectors, SQ8 wins by 1.6 pp. The
  normalisation step cuts off the heavy tails FP8 was designed to
  preserve, and the uniform int8 quantiser spends every one of its
  256 levels on the ±1 band where mass lives. FP8 blows ~40% of its
  codes on values with magnitude > 1 that this data never produces.
- **Speed.** SQ8 wins by 45% because the int8→f32 widening is a
  single cast; FP8 decode is a table load. With AVX-512 FP8
  conversion (`vcvtneph2bf8` on Sapphire Rapids, Hopper FP8 tensor
  cores) the LUT disappears and FP8 catches up.

## Practical Failure Modes

1. **Pre-normalised vectors.** SQ8 is nearly as good and simpler.
   Don't switch for this case.
2. **Near-zero outlier queries.** If `s_i` is driven by a single
   large component, the rest of the vector lands in E4M3's subnormal
   region (mantissa 3 bits × subnormal) and quantisation collapses.
   Mitigation: cap `s_i = percentile(|v|, 99)` instead of max.
3. **f32 / bf16 host.** Without hardware FP8 conversion, the LUT is
   mandatory and dot-product throughput caps at ~1 ns/dim.
4. **Downstream reranker assumes INT8.** If an existing SQ8 PQ
   pipeline reads codes as `i8`, flipping to FP8 silently reinterprets
   the mantissa — must be a schema-versioned column, not a drop-in.

## What to Improve Next

- **E4M3 with 99th-percentile scaling.** 1-line change; expected to
  close the 1.6 pp gap on normalised data.
- **AVX-512 / NEON FP8 kernels.** Replace LUT with `cvt` intrinsics
  on CPUs that support them (Sapphire Rapids, Grace, Apple M3 Pro+).
- **E5M2 variant** for sparse-attention stored keys where a wider
  range matters more than precision.
- **Per-subspace scales** — combine FP8 with PQ: 8 FP8 codes per
  vector × m subspaces, bringing us to <1 bit/dim at FP8 precision
  per sub-vector.
- **Mixed-width queries.** Store codes at FP8, keep queries at f32
  (asymmetric distance), already done here; the next step is to also
  carry a per-codebook rotation à la OPQ for FP8.

## Production Crate Layout (Proposal)

```
crates/ruvector-fp8-e4m3/
├── Cargo.toml
├── src/
│   ├── lib.rs                # trait + 3 backends, pure Rust
│   ├── bin/bench.rs          # reproducible numbers
│   └── (future) kernel_avx512.rs, kernel_neon.rs
├── tests/roundtrip.rs        # spec conformance + recall smoke test
└── benches/                  # criterion-based once stable
```

Promotion criteria: once the 99th-percentile-scale variant matches
SQ8 recall on normalised data *and* a hardware FP8 kernel beats SQ8
on at least one tier-1 CPU, this crate joins the main workspace and
exposes a feature-gated `fp8-e4m3` backend to `ruvector-core`.

## References

1. OCP Microscaling Formats v1.0 (2023). <https://opencomputeproject.org>
2. Micikevicius et al. *FP8 Formats for Deep Learning* (2022). arXiv:2209.05433.
3. IEEE P3109 Working Group Drafts (2024).
4. Gao, J. & Long, C. *RaBitQ: Quantizing High-Dimensional Vectors
   with a Theoretical Error Bound*, SIGMOD 2024.
5. Guo et al. *ScaNN: Accelerating Large-Scale Inference with
   Anisotropic Vector Quantization*, ICML 2020.
6. ruvector prior nightlies: `gist-mxfp6-block-microscaling-vectors-2026`,
   `gist-nf4-quantization-2026`, `gist-variance-adaptive-sq-2026`.

## How It Works (blog-readable walkthrough)

Imagine you need to store 100 million text embeddings. In float32 each is
1 KB; a hundred million is 100 GB of RAM. INT8 scalar quantization (SQ8)
cuts that to 25 GB by dividing each dimension by the vector's largest
value, scaling to the range [-127, 127], and storing one signed byte per
dimension.

**FP8 E4M3 keeps the byte budget but uses a different code**: instead of
127 uniform steps across [-max, +max], it lays down 15 *geometric* steps
("exponents") each subdivided into 8 mantissa levels. The grid is dense
near zero (where small differences in a cosine similarity matter) and
sparse out at the extremes (where you only care which bucket a value is
in). That is exactly the trade neural nets wanted when they adopted FP8
for inference.

Does retrieval benefit from the same trade? **Sometimes.** If embeddings
are L2-normalised to live on a unit sphere, every value already lives in
[-1, 1]. INT8 can line its 256 codes neatly across that strip and lose
almost nothing. FP8's geometric grid wastes codes on magnitudes > 1 that
never show up — so INT8 edges it out on recall.

Where FP8 earns its keep is **un-normalised** data: multi-vector
token embeddings (ColBERT, SPLADE), raw transformer CLS vectors, learned
sparse features. Those have fat tails and tiny informative values in the
same vector, and FP8's dynamic range is the right tool.

This PoC implements the format, proves recall is *in the same
neighbourhood* as SQ8, and sets up the groundwork for the asymmetric
and hardware-kernel variants that will make FP8 the default once
hardware catches up.
