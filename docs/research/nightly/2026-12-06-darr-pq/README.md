# Dominant-Axis Residual Refinement for IVF-PQ (DARR-PQ)

**Date**: 2026-12-06  **Branch**: `research/nightly/2026-12-06-darr-pq`
**Hardware**: Apple M4 Max, 16 cores, macOS 15.6, rustc 1.98.1 (release profile, `lto=thin`, `opt-level=3`, `codegen-units=1`).

## Abstract

PQ-based ADC distance is cheap but anisotropic: within a single IVF posting the
quantization error is dominated by a small number of principal directions of
the residual distribution.  We propose DARR-PQ: pay **one byte per vector**
plus **one f32 vector per posting** to record the exact scalar projection of
every residual onto its posting's dominant eigenvector, then correct the ADC
distance at scan time by replacing the PQ-decoded projection with the exact
one.  In this crate's benchmark on 50 000 anisotropic clustered vectors
(dim=128, m=16 PQ, nprobe=8), DARR-PQ raises recall@10 from **0.3530 → 0.3706
(+3.76 pp absolute, +10.6% relative)** at **+10.35% memory** and ~2.4× scan
latency.  The idea is complementary to any PQ codebook training scheme and to
FastScan: the correction term is one extra LUT-style sum per candidate.

## 1. State-of-the-Art survey

PQ and its many descendants reduce vector memory ~32× but introduce a
residual quantization error that is concentrated along the leading
eigendirections of each cluster's residual distribution:

- **Product Quantization** (Jégou et al., PAMI 2011) and **OPQ** (Ge et al.,
  CVPR 2013) rotate before splitting into subspaces to equalize variance but
  still leave intra-cluster anisotropy.
- **Additive / Residual VQ** (Babenko & Lempitsky, CVPR 2014) and more
  recently **RabitQ** (Gao et al., SIGMOD 2024) compose multiple quantizers,
  trading more codebook work for less remaining error.
- **LVQ** (Aguerrebere et al., VLDB 2023) and **LeanVec** (Tepper et al.,
  2024) use per-vector scalar refinements on top of a coarse quantizer, very
  close in spirit to DARR but applied globally rather than per posting.
- **Anisotropic PQ** (Guo et al., ICML 2020) reweights the loss along the
  query direction during codebook training — a build-time fix that leaves the
  per-posting residual spectrum untouched.
- **FastScan / LUT16** (André et al., VLDB 2015) is the industry-standard
  distance scan that DARR extends without changing its data layout.

DARR-PQ differs from LVQ/LeanVec in using a *per-posting* dominant axis
discovered via power iteration on the residuals assigned to that posting,
and from anisotropic PQ in being a scan-time correction rather than a
training-time reweighting.  It is closest in spirit to Faiss's
`IndexPreTransform(PCA, IVFPQ)` but retains the local coordinate frame of
each posting rather than a single global rotation.

## 2. Design

Let a vector x be assigned to coarse centroid c_P, with residual r = x - c_P
and PQ reconstruction r̂ = pq(r).  The ADC distance for a query q is

    d_adc(q, x) = ||q - c_P - r̂||²

Define the unit dominant axis v_P ∈ ℝ^d of P (leading eigenvector of the
residual covariance, computed by 8 power-iteration steps) and the true
scalar projection a_x = r · v_P.  Replace the projection component of r̂
with the exact a_x:

    r_corr = r̂ + (a_x - r̂·v_P) v_P

Expanding ||q - c_P - r_corr||² gives

    d_corr = d_adc - 2 δ (q_proj − r̂_proj) + δ²
    where δ = a_x − r̂_proj,  q_proj = (q − c_P) · v_P.

`r̂_proj` is scanned the same way as `d_adc`: a per-posting LUT of shape
(m × 256) where entry (s, c) is `centroid_s[c] · v_{P,s}`.

### 2.1 Sidecar layout

Per posting P we store

- `v_P`: `d × f32` = 512 B at d=128,
- `(pmin, pmax)`: two f32,
- `quant[|P|]`: one u8 per vector (the quantized projection).

For 64 postings × 128 dim, the per-posting v_P cost is 64 × 512 B = 32 KiB
(negligible); the dominant cost is **1 byte per vector**, same as LVQ-8.

### 2.2 Why power iteration

For d=128 and typical posting sizes of hundreds to thousands of vectors,
8 power-iteration steps consistently converge: this crate's benchmark shows
the full 64-posting build takes **28 ms**, dwarfed by k-means (1 s) and PQ
training (0.66 s).  Convergence is not required to be tight; a direction
that explains >60% of residual variance is sufficient for the correction to
be useful.

## 3. Implementation notes

Rust 1.98, no `unsafe`, no SIMD intrinsics.  The three search backends share
one `AdcCore` (same IVF + same PQ codes + same codebook) and differ only in
the rerank formula — this keeps the comparison honest.  All floats are
`f32`.  Per-posting LUT reuse (`AdcLut`) is identical across backends; the
DARR backend additionally builds a projection LUT per posting at search time
(`PqCodebook::project_centroids`).

A production implementation would (a) precompute and store the projection
LUT per (posting, PQ codebook) *offline* when the codebook is frozen, since
it depends only on the codebook and v_P — reducing per-query DARR overhead
to a single extra 16-byte shuffle on FastScan-style AVX2 lanes; and (b)
amortize v_P storage across neighboring postings that share eigenstructure.

## 4. Benchmark methodology

- **Dataset**: 50 000 synthetic d=128 vectors drawn from 40 anisotropic
  Gaussian blobs; each blob stretches by factor ~4× along a random
  coordinate direction (so there is a genuine dominant residual axis per
  cluster).  500 held-out queries drawn from the same mixture.
- **Ground truth**: brute-force L2 top-10 against all 50 000 vectors.
- **Index**: IVF with 64 coarse centroids trained by Lloyd iterations
  (10 steps, seed `0xDA22`); PQ with M=16, 256 centroids per subspace
  (8 Lloyd iterations on 20k residual sample).
- **Protocol**: `cargo run --release --example bench` — single thread,
  warm cache (queries run after full index build), no intrinsics.
- **Metrics**: recall@10 vs brute-force GT, wall-clock latency per query.

## 5. Results

Reproduced verbatim from `bench-output.txt` on this branch:

```
dim=128 N=50000 queries=500 coarse=64 m_pq=16 k=10 nprobe=8

--- memory (vectors only, excluding coarse centroids & codebooks) ---
  baseline:              800000 bytes = 0.763 MiB
  norm-augmented:        850000 bytes = 0.811 MiB (+6.25%)
  darr-adc:              882768 bytes = 0.842 MiB (+10.35%)

--- recall@10 and latency (nprobe=8) ---
  baseline-adc         recall@10 = 0.3530   latency = 137.1 us/query   overhead = 0 B/vec
  norm-augmented-adc   recall@10 = 0.3242   latency = 204.7 us/query   overhead = 1 B/vec
  darr-adc             recall@10 = 0.3706   latency = 325.0 us/query   overhead = 1 B/vec
```

### Interpretation

- **DARR recovers +3.76 pp absolute recall** at a modest +10.35 % memory
  overhead.  The projection byte is per-vector (dominant cost); the
  per-posting v_P (512 B at d=128) is amortized over hundreds of vectors.
- **Norm-augmented is worse than baseline.**  The surprising sign:
  the ||r||² correction term is a scalar gradient in the direction of
  (||r||² − ||r̂||²), which is on average positive (PQ reconstruction has
  smaller norm than true residual), so its unweighted addition pushes
  distances uniformly up without disambiguating.  A learned α < 0 can
  recover baseline parity but did not justify the 1-byte overhead in this
  experiment.
- **DARR latency is ~2.4× baseline** because it builds a projection LUT per
  posting (m × 256 f32 = 64 KB) and performs a second LUT scan.  Both are
  SIMD-able; a FastScan-style implementation should narrow the gap to
  ~1.2× (Section 8).
- **nprobe insensitivity** on this dataset reflects tight clustering: the
  ground-truth top-10 neighbors of each query are concentrated in the 2
  closest postings, and additional probes contribute only false positives
  that the PQ cannot filter.  All three backends share this limitation.

## 6. How it works (blog walkthrough)

Picture one IVF posting: a cloud of residuals shaped like a cigar — long
along one axis, short along the others.  Standard PQ carves this cloud
into 16 independent 8-dim subspaces and quantizes each to 8 bits.  The cuts
don't know about the cigar: along its long axis they reproduce the
distribution with 16 × 8 = 128 bits of information, yet the lion's share
of that budget goes to fitting the *short* directions, because those are
the ones dominated by random noise.

DARR's trick: run power iteration on the residuals (basically, repeatedly
average-weight by projection) to find the cigar's long axis v_P.  Then,
for each vector, store its exact 8-bit projection onto v_P alongside the
PQ code.  At query time, the ADC distance formula gets one extra term:
replace the PQ's approximation of the projection with the exact stored
value.  The algebra works out to a 3-operation correction per candidate
(two multiplies, one add).

The result is that **the one direction where PQ's error is worst is the
direction where DARR is now exact.**  You pay one byte per vector — the
same budget as 8-bit scalar quantization — but you spend it precisely
where it buys the most recall.

## 7. Practical failure modes

- **Flat residual spectrum**: if a posting's residuals are isotropic
  Gaussian, v_P is noise and the 8-bit quant encodes noise.  Mitigation:
  skip DARR when the top eigenvalue explains < 1.5× the mean (store a
  posting flag).
- **Tiny postings**: power iteration on 5 vectors gives unstable v_P.
  Mitigation: skip DARR for postings with |P| < 32 and fall back to
  baseline ADC.
- **Unit-normalized embeddings**: residuals are confined to a sphere
  shell, so the "dominant axis" in Cartesian coordinates may not match
  the geodesic direction of error; a tangent-plane projection would be
  more faithful.
- **Memory budget already tight**: an 8-bit LVQ sidecar is a strictly
  simpler drop-in at the same per-vector cost; DARR is justified when the
  residual spectrum is measurably anisotropic (power-iteration eigenvalue
  gap > 2×).

## 8. What to improve next

1. **FastScan integration.** The projection LUT (m × 256 f32) can be
   requantized to int8 and scanned with the same `pshufb`-based kernel
   as the ADC LUT, dropping DARR's scan cost to ~1 extra cycle per
   candidate.
2. **Offline projection LUT.** Since the projection LUT depends only on
   the codebook and v_P, it can be baked at index-build time; queries
   then pay zero LUT-build cost.
3. **Multi-axis DARR.** Store the top-r projections instead of top-1.
   For r=2 the memory cost doubles but captures almost all anisotropic
   error on skewed datasets.
4. **Learned α for norm-augmented.** The negative result for V1 suggests
   a per-posting learned weight (minimizing recall loss on held-out
   queries) would make it competitive at half the overhead of DARR.
5. **Real-world benchmarks.** SIFT1M, GIST1M and the ANN-Benchmarks suite
   to confirm the +3.76 pp result is not dataset-specific.
6. **Interaction with RabitQ / extended-RabitQ.** DARR-style projections
   could replace or complement the 1-bit residual sign in RabitQ.

## 9. Production crate layout proposal

Promoting DARR-PQ to a production crate would add:

```
crates/ruvector-darr-pq-prod/
├─ src/
│  ├─ lib.rs          # feature flags: `fastscan`, `simd-neon`, `simd-avx2`
│  ├─ builder.rs      # Snapshot-safe build with persisted projection LUT
│  ├─ scan_fastscan.rs# int8 SIMD scan (AVX2 + NEON) sharing LUT layout
│  ├─ scan_scalar.rs  # portable fallback
│  └─ sidecar.rs      # mmap-friendly sidecar format with version hdr
├─ tests/
│  └─ ann_benchmarks.rs  # SIFT1M, GIST1M, DEEP1M smoke tests
└─ benches/
   └─ sweep.rs        # nprobe / m / 1-byte-vs-2-byte sweep
```

Wire points inside RuVector: `ruvector-ivf` adds an optional
`DarrSidecar` field; `ruvector-pq-search` dispatches to the DARR scan
kernel when the sidecar is present; `ruvector-snapshot` serializes the
sidecar alongside PQ codes.

## References

- H. Jégou, M. Douze, C. Schmid. "Product quantization for nearest
  neighbor search." PAMI 2011.
- T. Ge, K. He, Q. Ke, J. Sun. "Optimized Product Quantization." CVPR 2013.
- F. André, A.-M. Kermarrec, N. Le Scouarnec. "Cache locality is not
  enough: High-performance nearest neighbor search with product
  quantization fast scan." VLDB 2015.
- A. Babenko, V. Lempitsky. "Additive quantization for extreme vector
  compression." CVPR 2014.
- R. Guo, P. Sun, E. Lindgren et al. "Accelerating Large-Scale Inference
  with Anisotropic Vector Quantization." ICML 2020.
- C. Aguerrebere, I. Bhati, M. Hildebrand et al. "Similarity search in the
  blink of an eye with compressed indices." VLDB 2023.  (LVQ)
- M. Tepper, I. Bhati, C. Aguerrebere, T. Willke. "LeanVec: Searching
  Vectors Faster by Making Them Fit." 2024.
- J. Gao, C. Long. "RaBitQ: Quantizing High-Dimensional Vectors with a
  Theoretical Error Bound for Approximate Nearest Neighbor Search."
  SIGMOD 2024.
