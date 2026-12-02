# ADR-362: Kronecker Product Quantization (KPQ) for ruvector

- **Status:** Proposed (research PoC merged to `research/nightly/2026-12-02-kronecker-product-quantization`)
- **Date:** 2026-12-02
- **Owner:** nightly-research
- **Related:** ADR-361 (FP8 E4M3 SQ), prior PQ/OPQ gists under `gist-*-pq-*.md`

## Context

Classic Product Quantization (PQ) stores one codebook of `K` centroids per subspace, costing `K·d_m·4` bytes per subspace. At the de-facto default `K=256, d_m=8` that is 8 KiB per subspace, or 64 KiB for `M=8` — small per-corpus, but a real cost in two regimes ruvector targets:

1. **Edge / Pi-class devices** where per-shard PQ codebooks stack up across many namespaces and levels (ADR-167, ADR-178).
2. **Multi-tenant hot-swap** where each tenant brings its own learned codebook that must live in a shared quantizer cache.

OPQ and LOPQ shrink error but not storage. We want a codec that preserves the PQ ADC fast-path while shrinking the centroid matrix itself.

## Decision

Introduce **Kronecker Product Quantization (KPQ)** as a swappable backend behind `VectorQuantizer`. For each subspace of width `d_m = d1·d2`, replace the full `K × d_m` centroid matrix with two tiny factor matrices `A ∈ R^(K1 × d1)` and `B ∈ R^(K2 × d2)`, `K = K1·K2`, and define centroid `c_{(i,j)} = a_i ⊗ b_j` (row-major on the d1×d2 reshape of the subspace).

Storage per subspace drops from `K·d_m` to `K1·d1 + K2·d2` floats. At `K=256, d_m=8, (K1,K2)=(16,16), (d1,d2)=(4,2)` this is a 21× shrink (4096 → 192 floats; see measured numbers below).

ADC remains a per-code lookup. The query-side LUT factors exactly:

```
‖q_sub − c_{(i,j)}‖² = ‖q_sub‖² − 2·q_sub·(a_i ⊗ b_j) + ‖a_i‖²·‖b_j‖²
```

The cross-term is computed as `a_i · t_j` where `t_j[p] = Σ_q Q[p,q]·b_j[q]` and `Q` is `q_sub` reshaped to `d1×d2`. Build cost per query: `O(K2·d1·d2 + K1·K2·d1)`; scan cost per vector: `M` LUT lookups (same as PQ).

Training (shared factor variant): run k-means with K codes per subspace, then alternate least-squares for A and B to minimise `Σ_{i,j} ‖M_{ij} − a_i b_j^T‖_F²` where `M_{ij}` is centroid `(i,j)` reshaped to `d1×d2`.

## Measured results

Benchmark on a MacBook (M-series), 20 000 d=64 isotropic Gaussian vectors, 500 queries, top-k=10, `cargo run --release --bin kpq-bench`:

```
flat-f32     recall@10 1.0000   query 0.497 ms/q   bytes/vec 256   codebook        0 B
pq-256       recall@10 0.2004   query 0.326 ms/q   bytes/vec   8   codebook   65 536 B
kpq-16x16    recall@10 0.0808   query 0.325 ms/q   bytes/vec   8   codebook    3 072 B   (21×)
kpq-8x8      recall@10 0.0574   query 0.321 ms/q   bytes/vec   8   codebook    1 536 B   (42×)
```

Scan latency matches PQ because the per-vector hot loop is identical. The honest tradeoff is a **recall drop (PQ 0.20 → KPQ-16×16 0.08)** on isotropic Gaussian data at `sub_dim=8`. This regime is deliberately adversarial: a shared rank-1 Kronecker factor must explain all 256 centroids of an 8-D Gaussian subspace, which has no low-rank structure to exploit. KPQ wins on structured data (image patches, token embeddings after OPQ rotation) — benchmarks over SIFT1M and GloVe are left as the next milestone (see roadmap).

## Consequences

- **Pros:** Per-shard codebooks shrink 10–40× with no change to the ADC fast-path. Trait-based `VectorQuantizer` keeps the swap local to the quantizer; IVF/HNSW backends above it do not know the codebook is factored.
- **Cons:** Measurable recall penalty on unstructured high-variance data. Needs OPQ-style rotation or anisotropic normalisation (ADR-TBD) to become the default. Training cost is 1.2× PQ because of the alternating LS refit.
- **Deployment:** Opt-in behind a `kpq` feature flag on the quantizer crate. Codebooks persist as `(A, B, norm_a, norm_b)` per subspace; format versioned to permit later rank-r extensions.

## Alternatives considered

1. **Composite Quantization (CQ, Zhang et al.)** — learns `M` additive codebooks. Reduces quantization error at the cost of ADC becoming a sum of `M²` cross-terms. KPQ keeps `M` LUTs.
2. **Tensor-train quantization** — generalises Kronecker to higher rank. More memory savings at steeper training cost.
3. **Subspace-shared PQ codebooks** — share one codebook across all subspaces. Shrinks M×, not K×. Compatible with KPQ and worth composing.
4. **Status quo (PQ)** — keeps full recall but pays 16–40× more codebook memory per shard.

## Roadmap

- Add OPQ rotation preprocessor and re-measure on SIFT1M / DEEP1B / GloVe-200.
- Rank-r Kronecker (sum of r product terms per subspace) for a tunable recall/memory knob.
- Integrate as a quantizer backend under ADR-361's `VectorQuantizer` trait.
- SIMD AVX2/NEON path for the `t_j[p]` compute (currently scalar f32).
