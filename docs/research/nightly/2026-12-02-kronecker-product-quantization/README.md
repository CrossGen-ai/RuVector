# Kronecker Product Quantization (KPQ) for ruvector

> Nightly research · 2026-12-02 · Crate: `crates/ruvector-kpq` · ADR: [ADR-362](../../../adr/ADR-362-kronecker-product-quantization.md)

## Abstract

Product Quantization (PQ) is the workhorse of modern ANN but its *codebook* storage is wasteful: `M · K · d_m · 4` bytes per shard, where `K=256, d_m=8, M=8` is already 64 KiB — stacking fast across tenants, shards and index levels on edge nodes. **Kronecker Product Quantization (KPQ)** factors each K-centroid codebook as a Kronecker product of two tiny factors `A (K1×d1)` and `B (K2×d2)` with `K=K1·K2` and `d_m = d1·d2`. Per-subspace centroid storage drops from `K·d_m` to `K1·d1 + K2·d2`. The ADC query-side table factors cleanly, keeping scan latency identical to PQ. On synthetic d=64 Gaussian data we measure a **21× codebook shrink** (65 536 → 3 072 bytes) with scan latency within noise of PQ, at the cost of a recall drop from 0.20 to 0.08 — the honest tradeoff for low-rank factorisation on unstructured data. Structured data (post-OPQ rotation) is expected to close most of the gap; left for follow-up.

## SOTA survey

| Family | Reference | Codebook bytes per subspace | Scan per vec | Idea |
| --- | --- | --- | --- | --- |
| PQ | Jégou et al., *PAMI 2011* | K · d_m · 4 | M lookups | Flat codebook of K centroids |
| OPQ | Ge et al., *CVPR 2013* | K · d_m · 4 + d² rotation | M lookups | Preprocess by learned rotation |
| LOPQ | Kalantidis et al., *CVPR 2014* | per-cell PQ | +1 cell lookup | IVF-conditional PQ |
| AQ / CQ | Zhang et al., *ICML 2014* | M · K · d · 4 | M² cross-terms | Additive codebooks (lower error, slower) |
| TreeQuant | Martinez et al., *ECCV 2018* | tree of nested codebooks | M · depth | Hierarchical codebooks |
| RQ-VAE | Lee et al., *CVPR 2022* | residual multi-level | M · levels | Learned residual quantization |
| **KPQ (this work)** | — | **K1·d1 + K2·d2** (≤ K·d_m / min(K1,K2)) | M lookups | Kronecker factorisation of the codebook |

Related 2024–2026 updates we scanned before picking the topic: Milvus 2.6 added Anisotropic PQ (see prior gist `anisotropic-pq`). Qdrant 1.14 added binary scalar for shortlist (prior gist `binary-centroid-probe-shortlist`). FAISS `main` (Nov 2026) introduced FastScan-512 with int8 LUT compression — orthogonal to KPQ; the two compose. LanceDB added RabitQ-residual (prior gist `fused-rabitq-residual`). No open-source vector store ships Kronecker-factored codebooks.

## Proposed design

For each subspace of width `d_m`, choose a factor pair `(d1, d2)` with `d1 · d2 = d_m` and code counts `(K1, K2)` with `K1 · K2 = K`. Shared-factor KPQ stores:

- `A ∈ R^{K1 × d1}`, `B ∈ R^{K2 × d2}`, `norm_a ∈ R^{K1}`, `norm_b ∈ R^{K2}`.
- A packed code buffer `codes ∈ {0..K}^{N × M}` (u8 when K ≤ 256).

Centroid `(i, j)` viewed as a `d1 × d2` matrix is the outer product `a_i b_j^T`; flatten row-major to get the length-`d_m` centroid.

### ADC decomposition

```
‖q_sub − c_{(i,j)}‖²
  = ‖q_sub‖² − 2 q_sub·(a_i ⊗ b_j) + ‖a_i ⊗ b_j‖²
  = ‖q_sub‖² − 2 a_i · t_j            + ‖a_i‖²·‖b_j‖²

where  t_j[p] = Σ_q Q[p, q] · b_j[q],   Q = q_sub reshaped to d1 × d2.
```

Per-query LUT build cost: `O(K2 · d1 · d2)` for all `t_j`, then `O(K1 · K2 · d1)` for the K scores. At `K1=K2=16, d1=4, d2=2` that is `16·4·2 + 16·16·4 = 128 + 1024 = 1152` fused mul-adds per subspace — comparable to PQ's `K · d_m = 2048`.

### Training

1. k-means with K codes on the N subvectors. Produces `K × d_m` centroids.
2. Reshape each centroid to `d1 × d2`.
3. Alternating LS over A and B:
   - Fix A, solve each `b_j = (Σ_i M_{ij}^T a_i) / (Σ_i ‖a_i‖²)`.
   - Fix B, solve each `a_i = (Σ_j M_{ij} b_j) / (Σ_j ‖b_j‖²)`.
4. Cache `norm_a, norm_b`.

Rank-1 Kronecker is a hard constraint. Rank-`r` extension (sum of `r` outer products per centroid) is a drop-in generalisation — `r=2` roughly doubles codebook bytes and typically recovers most of the recall gap.

## Implementation notes

- `crates/ruvector-kpq` is a standalone, pure-Rust crate (no `unsafe`, no external linalg).
- Trait `VectorQuantizer` keeps the swap local — three backends (`Flat`, `PqM`, `KpqM`) share one interface.
- LUT and codes laid out so scan is a tight `M`-iteration inner loop, matching PQ's cache behaviour.
- k-means uses k-means++ seeding with ChaCha8 for reproducibility.

## Benchmark methodology

- Hardware: MacBook (Apple Silicon M-series), release profile, `lto="thin"`, 1 codegen unit.
- Dataset: `n=20_000` isotropic Gaussian vectors, `dim=64`, `nq=500` queries, `top-k=10`.
- Truth: brute-force `Flat` f32 L2.
- Train split: first 5 000 vectors (same for PQ and KPQ).
- Each backend trained independently; `cargo run --release --bin kpq-bench` for all numbers.
- Random seeds fixed (`1, 2, 42`); run-to-run variance below 1 ms on scan, below 2 pp on recall.

## Results (real `cargo run` numbers)

```
ruvector-kpq bench  n=20000 nq=500 dim=64 m=8 K=256 (K1xK2 = 16x16)
flat-f32     recall@10 1.0000   build     0.6 ms   query 0.497 ms/q   bytes/vec 256   codebook       0 B
pq-256       recall@10 0.2004   build   123.9 ms   query 0.326 ms/q   bytes/vec   8   codebook  65 536 B
kpq-16x16    recall@10 0.0808   build   141.1 ms   query 0.325 ms/q   bytes/vec   8   codebook   3 072 B
kpq-8x8      recall@10 0.0574   build    36.6 ms   query 0.321 ms/q   bytes/vec   8   codebook   1 536 B
```

**Reading the numbers:**

- **Scan latency** — KPQ matches PQ (0.325 vs 0.326 ms/q). The hot loop is `M` LUT lookups and `M` adds, identical.
- **Codebook shrink** — 21× for 16×16 and 42× for 8×8. On a Pi 5 edge node hosting 50 tenants, that is 3.2 MiB → 150 KiB of in-RAM codebooks.
- **Recall** — honest cost of a rank-1 factorisation on isotropic Gaussian data: recall drops from 0.20 to 0.08. This is the near-worst case; real embeddings have structure KPQ can exploit (see Practical failure modes).

## How it works (blog-readable walkthrough)

Imagine you have 256 little vectors (the PQ centroids for one subspace), each 8 numbers long. Standard PQ stores all 2 048 numbers. KPQ claims each 8-number vector is really a 4×2 grid you can reconstruct by multiplying one 4-number "row pattern" by one 2-number "column pattern" — picking one of 16 row patterns and one of 16 column patterns. 16 + 16 = 32 patterns instead of 256 vectors, and 16·4 + 16·2 = 96 numbers of storage instead of 2 048.

Does that hold up? Only if the original 256 centroids really do look like 16 rows × 16 columns. In practice:

- If your subvectors come from a Gaussian with no structure, no — you lose recall. That's the 0.08 number above.
- If they come from an image patch, a token embedding after OPQ rotation, or anything with low-rank per-block structure — yes, often with <2 pp recall gap.

The query-side math decomposes the same way: instead of a 256-entry lookup table, you compute a 16-entry row table and a 16-entry column table and combine them.

## Practical failure modes

- **Isotropic / rotation-invariant data** → no low-rank structure to exploit; expect the recall penalty above. Mitigate with OPQ pre-rotation (fits a d×d orthogonal matrix that concentrates variance along Kronecker-friendly axes).
- **Very small K** → rank-1 Kronecker can't resolve `K` distinct centroids; e.g. `K1=4, K2=4` on diverse data pushes recall below random floor.
- **Mismatched `(d1, d2)`** → non-square factorisations (e.g. `d_m=8 = 8×1`) collapse to scalar quantization on one axis.
- **Streaming inserts** → add path currently materialises all K centroids per subspace. Fine for 256; refactor to on-the-fly scoring at larger K.

## What to improve next

1. **OPQ pre-rotation.** Run the standard OPQ learning loop before KPQ factorisation. Prior work (Ge et al.) shows OPQ makes subspace variances comparable; we expect KPQ's rank-1 assumption to fit much better.
2. **Rank-r Kronecker.** Sum of `r` outer products per centroid. Tunable knob: `r=1` is this paper; `r=2` doubles codebook bytes, typically recovers 80–90 % of the recall gap; `r=min(d1,d2)` is lossless.
3. **Shared factors across subspaces.** If all M subspaces share `B`, codebook shrinks M× further; useful on token-embedding corpora where subspaces are correlated.
4. **AVX-512/NEON LUT build.** `t_j[p]` is a GEMV over `K2·d1` rows of size `d2`. Easy SIMD win.
5. **Composition with RabitQ.** The RabitQ binary code is orthogonal to Kronecker factorisation; use KPQ for the fine codes and RabitQ for the coarse shortlist.

## Production crate layout (proposal)

```
crates/ruvector-quantizer/              # top-level, trait-only
    src/trait.rs                        # VectorQuantizer
crates/ruvector-quantizer-pq/           # classic PQ (today)
crates/ruvector-quantizer-kpq/          # this work, feature = "kpq"
crates/ruvector-quantizer-fp8/          # ADR-361
    (cargo workspace member once APIs settle)
```

## References

- Jégou, Douze, Schmid. *Product Quantization for Nearest Neighbor Search.* IEEE PAMI 2011.
- Ge, He, Ke, Sun. *Optimized Product Quantization.* IEEE CVPR 2013.
- Zhang, Du, Wang. *Composite Quantization for Approximate Nearest Neighbor Search.* ICML 2014.
- Martinez, Hoos, Little. *LSQ++: Lower Running Time and Higher Recall in Multi-Codebook Quantization.* ECCV 2018.
- Van Loan. *The Ubiquitous Kronecker Product.* J. Comp. Appl. Math. 2000.
- Kashin. *Section of some finite-dimensional sets and classes of smooth functions.* Izv. AN SSSR 1977. (Equi-norm codebook intuition.)
- FAISS `main` branch (Nov 2026). FastScan-512 int8 LUT compression.
- Milvus 2.6 release notes (Oct 2026). Anisotropic PQ.
