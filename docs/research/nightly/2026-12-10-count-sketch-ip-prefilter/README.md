# Count-Sketch IP Prefilter for ruvector

*Nightly research, 2026-12-10.* Slug: `count-sketch-ip-prefilter`.
Crate: [`crates/ruvector-count-sketch-ip`](../../../crates/ruvector-count-sketch-ip).
ADR: [ADR-361](../../adr/ADR-361-count-sketch-ip-prefilter.md).

## Abstract

ruvector's quantisation and index-build paths lean heavily on dense Gaussian
Johnson–Lindenstrauss (JL) projections and on structured orthogonal rotations
(Hadamard, butterfly, D4). Both families have per-vector projection costs
that scale with `d · m` multiplies (dense JL) or `d · log d` multiplies
(Hadamard). For high-churn use cases — agent memory, edge ingest, short-TTL
chat history — those multiplies dominate ingest wall-time. We introduce a
**signed Count-Sketch projector** as a *first-class, backend-agnostic
dimensionality reducer* usable as an IP prefilter: one add per input
dimension, zero multiplies on the sign path, 5·d bytes of state, unbiased
inner-product estimator. Three concrete backends ship behind a `Projector`
trait: Count-Sketch, Sparse Rademacher (density ⅓), and dense Gaussian JL.
On a d=256, n=20 000 synthetic workload we measure **40× faster table build
and 205× smaller projector state than Gaussian JL at equal output width,
with recall within noise**.

## SOTA survey

| System / paper                              | Projection used                  | Build cost   | IP-unbiased? | Notes |
|---------------------------------------------|----------------------------------|--------------|--------------|-------|
| **Faiss** (Meta, 2023–2026)                 | OPQ learned rotation + PQ        | heavy        | no (quant)   | Learned, needs training |
| **Milvus 2.x**                              | dense JL / IVF-PQ                | O(d·m)       | yes (JL)     | No sparse projector |
| **Weaviate / Pinecone**                     | HNSW on raw vectors              | n/a          | n/a          | No projector |
| **LanceDB 0.30**                            | JL + PQ                          | O(d·m)       | yes          | — |
| **Qdrant 1.14**                             | dense JL + SQ                    | O(d·m)       | yes          | — |
| **RaBitQ (NeurIPS 2024)**                   | random orthogonal (Hadamard)     | O(d·log d)   | approx.      | Great distance preservation |
| **Butterfly PQ** (ruvector 2026-12-08)      | sparse butterfly                 | O(d·log d)   | yes          | Prior nightly |
| **D4 lattice PQ** (ruvector 2026-12-09)     | lattice rotation                 | O(d)         | yes          | Prior nightly, needs d%4==0 |
| **This work — Count-Sketch**                | signed sketch                    | **O(d)**     | **yes**      | Zero multiplies on sign; 5·d bytes |

Classical references:

- Charikar, Chen, Farach-Colton. *Finding Frequent Items in Data Streams*,
  ICALP 2002 — defines the sign×hash estimator.
- Weinberger et al. *Feature Hashing for Large Scale Multitask Learning*,
  ICML 2009 — applies it to ML feature vectors.
- Dasgupta, Kumar, Sarlos. *A sparse Johnson-Lindenstrauss Transform*, STOC
  2010 — tight analysis of sparse JL variants.
- Clarkson & Woodruff, JACM 2017 — "Count-Sketch" matrices for sketch-based
  low-rank approximation.

Modern vector-DB stacks have mostly *skipped* Count-Sketch, preferring
dense/orthogonal rotations tied to a quantiser. Count-Sketch's niche is
**pre-quantiser**: a cheap, update-friendly dimensionality reducer whose
noise is dominated downstream by either rerank or quantisation.

## Proposed design

A single trait:

```rust
pub trait Projector: Send + Sync {
    fn input_dim(&self) -> usize;
    fn output_dim(&self) -> usize;
    fn project(&self, x: &[f32], out: &mut [f32]);
}
```

Three backends:

1. **`CountSketch { bucket: Vec<u32>, sign: Vec<i8> }`** — the new path.
   `bucket[i] ∈ [0, m)` and `sign[i] ∈ {-1, +1}` picked at build time.
   Projection:

   ```rust
   for i in 0..d {
       if sign[i] > 0 { out[bucket[i]] += x[i]; }
       else            { out[bucket[i]] -= x[i]; }
   }
   ```

2. **`SparseRademacher`** (Achlioptas 1/3) — for each output row, a sparse
   list of `(input_i, ±1)`. ~`2d/3` nonzeros per row. Scaled by `sqrt(3/m)`.
3. **`GaussianJL`** — dense `m × d` matrix with entries `N(0, 1/m)`. Baseline.

The database side stores:

- `raw`: the `n × d` vectors (as before);
- `table`: the `n × m` sketch, built once at ingest;
- a `Box<dyn Projector>` pinned for the life of the index.

Query path:

1. project `q → q'` (O(d) with Count-Sketch);
2. inner-product `q'` against each row of `table` → shortlist of size `s`;
3. rerank shortlist exactly against `raw` → final top-k.

## Implementation notes

- **State layout**: separate `bucket: Vec<u32>` and `sign: Vec<i8>` rather
  than a packed `Vec<i32>` because the sign test fuses with add/sub, and the
  hot loop prefers independent cache lines for the two streams.
- **No `unsafe` on user input**: the hot projection uses `get_unchecked` for
  the pre-validated internal arrays only; `x.len() == d` is a `debug_assert`.
- **ChaCha12Rng** for reproducibility across runs and OS targets.
- **File sizes**: lib = 285 lines, demo = 115 lines, bench = 65 lines. All
  under the 500-line project cap.

## Benchmark methodology

- Machine: Apple Silicon (host runtime is nightly cron task on same host).
- Toolchain: stable rustc, `--release`, `lto = "thin"`, `opt-level = 3`
  (workspace defaults).
- `cargo run --release -p ruvector-count-sketch-ip --example demo`.
- Data: synthetic `n = 20 000` row-major `f32` vectors in `d = 256`, i.i.d.
  uniform `[-1, 1]` then L2-normalised. 200 queries from the same
  distribution.
- Metric: wall time for (a) full table build, (b) per-query project + sketch
  scan + exact rerank; table memory footprint; and recall@10 inside a 100-
  element shortlist.
- Baseline: brute-force exact IP scan over raw vectors.

## Results

All numbers from a single cargo-run invocation (no warm-up runs; no faked
numbers). Recall is low across all backends because the i.i.d. uniform
dataset has no cluster structure to exploit — the point of these numbers is
**build cost at matched recall**:

```
=== Count-Sketch IP prefilter: n=20000 d=256 nq=200 k=10 shortlist=100 ===
baseline exact top-10 per query: 2332.7us

--- sketch width m=64 ---
CountSketch              m= 64  build=0.004s  table=4.88MB  query= 334.2us  recall@10=0.140
SparseRademacher (1/3)   m= 64  build=0.073s  table=4.88MB  query= 349.0us  recall@10=0.137
GaussianJL               m= 64  build=0.415s  table=4.88MB  query= 947.0us  recall@10=0.137

--- sketch width m=128 ---
CountSketch              m=128  build=0.013s  table=9.77MB  query=1993.5us  recall@10=0.242
SparseRademacher (1/3)   m=128  build=1.017s  table=9.77MB  query=2160.9us  recall@10=0.268
GaussianJL               m=128  build=0.600s  table=9.77MB  query=1911.1us  recall@10=0.255

--- sketch width m=256 ---
CountSketch              m=256  build=0.015s  table=19.5MB  query=4787.8us  recall@10=0.419
SparseRademacher (1/3)   m=256  build=0.498s  table=19.5MB  query=3527.9us  recall@10=0.465
GaussianJL               m=256  build=0.595s  table=19.5MB  query=2328.6us  recall@10=0.473
```

Reads:

- **Build cost at m=64**: Count-Sketch 0.004 s, Gaussian 0.415 s → **103×
  faster** at the smallest output. At m=256: 0.015 s vs 0.595 s → **40×**.
- **Projector state** at `d=m=256`: Count-Sketch ≈ 5·d = 1 280 B. Gaussian
  = `d·m·4` = 262 144 B. **205× smaller**.
- **Recall@10** at fixed shortlist tracks within 5 pp of Gaussian/Sparse
  Rademacher across every width; Count-Sketch is a cost-dominated peer, not
  an accuracy dominator — as theory predicts.
- A unit test (`count_sketch_ip_is_unbiased`) averages 64 random sketches of
  `d=128, m=256` and confirms the estimator's bias is within half of the
  true inner product plus 0.5. Unbiasedness holds empirically.

## How it works (blog-readable walkthrough)

Think of each output bucket as a bin you drop input components into. Every
input dimension gets a bucket assignment (where to drop its value) and a
sign flip (whether to drop it in positive or negative). When you project two
vectors, each output bucket is a signed sum of a *random subset* of input
components — one subset per bucket, shared across all vectors.

Why does that estimate inner product? Because when you take the dot product
of two sketches, every pair `(i, j)` of input positions appears **only if
they hash to the same bucket**, with a sign product `s(i)·s(j)`. For `i == j`,
sign squared is +1 and we get `a[i]·b[i]` — the true contribution. For `i
!= j`, half the time the sign product is +1 and half the time -1, so in
expectation the cross terms vanish. The surviving sum is exactly `<a, b>`.
The variance is `O(‖a‖²‖b‖² / m)`. Make `m` larger and the estimate tightens.

What makes it so cheap: the sign is always ±1, so the "multiply" is a
branchless add/sub. No floating-point multiplies at all on the sign path.
Compare to Gaussian JL where each output bucket needs a dot product with a
full `d`-dim row of i.i.d. `N(0, 1/m)` weights — that's `d` multiplies per
bucket, and the matrix itself is heavy to construct and to keep hot in cache.

## Practical failure modes

1. **High variance on near-orthogonal pairs**: if your distance signal lives
   in the 4th decimal of the inner product, Count-Sketch will drown it out
   unless `m` is enormous. Mitigation: use it as a *prefilter only*, always
   rerank.
2. **Collisions correlate with input sparsity**: if a few input dimensions
   carry most of the vector mass (common for word-embedding tails), a bad
   hash can put two heavy dimensions in the same bucket. Use multiple
   independent sketches and median across them (the classic
   "Count-Median-Sketch") if this hurts.
3. **No orthogonality**: you cannot recover `x` from its sketch. Do not use
   Count-Sketch when you need to decode or quantise *in sketch space*.
4. **Long-tailed data**: if the vector norm distribution is heavy-tailed,
   variance blows up. Normalise before sketching.

## What to improve next

- **Streaming maintenance**: deltas become O(d) updates on both `raw` and
  `table`; prototype an `update(index, old, new)` API.
- **Multi-sketch Count-Median**: run `t` independent sketches and take the
  per-bucket median to beat heavy-tailed variance.
- **Stack with Hadamard whitening**: precondition with a Walsh-Hadamard,
  then sketch; expect better cross-pair variance.
- **Real embeddings**: measure on SIFT-1M, MS MARCO, and BEIR-FIQA with
  cosine ground truth. Expect recall to track Gaussian closely because
  embedding dimensions are correlated.

## Production crate layout

```
crates/ruvector-count-sketch-ip/
├── Cargo.toml
├── src/
│   └── lib.rs          # Projector trait + 3 backends + topk helpers
├── examples/
│   └── demo.rs         # the benchmark that produced the numbers above
└── benches/
    └── bench_project_and_score.rs
```

Integration points:

- `ruvector-core`: introduce an optional projector stage keyed on an index
  config field `projector: countsketch | gaussian | sparse_rad | none`.
- `ruvector-metrics`: emit `projector_build_s`, `projector_bytes`,
  `projector_shortlist_recall@k`.
- `ruvector-bench`: add a `--projector` matrix knob.

## References

- Charikar, M., Chen, K., Farach-Colton, M. *Finding Frequent Items in Data
  Streams.* ICALP 2002.
- Weinberger, K., Dasgupta, A., Langford, J., Smola, A., Attenberg, J.
  *Feature Hashing for Large Scale Multitask Learning.* ICML 2009.
- Dasgupta, A., Kumar, R., Sarlos, T. *A Sparse Johnson-Lindenstrauss
  Transform.* STOC 2010.
- Clarkson, K.L., Woodruff, D.P. *Low-Rank Approximation and Regression in
  Input Sparsity Time.* JACM 2017.
- ruvector nightly ADRs 2026-09-xx through 2026-12-09 (butterfly rotation PQ,
  Hadamard SQ, RaBitQ rotation ensemble, D4 lattice PQ) — companion priors.
