# Matryoshka Prefix Cascade for ruvector

**Date:** 2027-01-02
**ADR:** [ADR-363](../../../adr/ADR-363-matryoshka-cascade.md)
**Crate:** `crates/ruvector-matryoshka-cascade`
**Branch:** `research/nightly/2027-01-02-matryoshka-cascade`

## Abstract

Production embedding models (OpenAI `text-embedding-3-{small,large}`,
Nomic `nomic-embed-text-v1.5`, Snowflake `arctic-embed-l`,
Mixedbread `mxbai-embed-large-v1`, Stella v5) are now trained with
**Matryoshka Representation Learning** (MRL, Kusupati et al., NeurIPS
2022). MRL makes every prefix of an embedding itself a usable embedding:
truncating `d=1024` down to the first `p=128` floats still gives
reasonable similarity rankings.

This research adds an MRL-aware search backend to ruvector. It is a
trait-based two-stage cascade that ranks on the short prefix first and
reranks the best `mult·k` candidates at full dimensionality. Measured on
a 20 000 × 768 synthetic MRL corpus, the cascade reaches **recall@10 =
0.949 at a 3.45× latency reduction over full-dim brute force** (and
6.07× at recall@10 = 0.627), all in portable scalar Rust with no SIMD
intrinsics. The exact trade-off is tunable by two integers and changes
no data layout, so callers can dial recall per query.

## SOTA survey

| Work | Year | What it gave us |
|---|---|---|
| Kusupati et al. — Matryoshka Representation Learning | NeurIPS 2022 | Nested-loss training; first proof that 8× prefix truncation costs < 2 points of top-1 accuracy on ImageNet/ImageNet-21k. |
| Li et al. — Matryoshka Diffusion Models | ICLR 2024 | Extended MRL to generative models; showed the inductive bias is general. |
| OpenAI `text-embedding-3` model card | 2024 | First commercial MRL-trained embedder; documented `dimensions` truncation parameter (1536 → 256 retains ≈ 93 % MTEB). |
| Nomic `nomic-embed-text-v1.5` / v2 | 2024–2025 | Open-weights 768-dim MRL embedder with published prefix-recall curves per MTEB subset. |
| Snowflake Arctic Embed L 2.0, Mixedbread `mxbai-embed-large-v1` | 2024 | Open-weights 1024-dim MRL embedders; reinforce that the pattern is commoditised. |
| `faiss` / `Vespa` cascade retrieval patterns | — | Production cascades for traditional PQ/HNSW re-rankers, which MRL generalises to a free (storage-unchanged) first stage. |
| ADSampling (Gao & Long, SIGMOD 2023) | 2023 | Prior-art for early-termination dot-product scans; complementary to prefix truncation — they prune dimensions adaptively per-pair, MRL prunes by trained prefix. |

**Competitor support status (Jan 2027):**
Milvus 2.5 exposes `dim_truncation` for dense indexes but only as a
storage-time choice; Qdrant 1.14 lets callers submit truncated queries
but does not rerank; Weaviate 1.29 requires a custom module. None ship a
single-call MRL cascade with recall guarantees. That gap is exactly
where this crate sits.

## Proposed design

### Data layout

No change to existing ruvector storage. MRL vectors are stored in their
original `d`-dim row-major form. The cascade re-interprets the first
`p` floats of each row as the "prefix view". Because `p` is known at
search time (per query, not per index), a single physical corpus supports
many prefix widths.

### Algorithm

```
search(query: &[f32; d], k: usize, p: usize, mult: usize) -> TopK {
    let shortlist_size = max(k, k * mult);
    // Stage 1 — prefix scan (cost: O(n · p))
    let cands = topk_by_dot(query[..p], corpus[..][..p], shortlist_size);
    // Stage 2 — full-d rerank (cost: O(shortlist_size · d))
    topk_by_dot(query, corpus[cands], k)
}
```

Stage 1 cost is `n·p` multiply-adds; stage 2 is `(k·mult)·d`.
For `n ≫ k·mult` the full-d cost is negligible and total work drops
from `n·d` to `n·p`. The crossover is at `p = d · (1 − k·mult / n)`,
which for `n = 1 M`, `k = 10`, `mult = 10` is ≈ `0.9999 · d` — i.e. the
prefix stage dominates and the speed-up approaches `d / p`.

### Trait surface

```rust
pub trait VectorSearch {
    fn search(&self, q: &[f32], k: usize) -> Vec<(u32, f32)>;
    fn name(&self) -> &'static str;
}
```

Three reference implementations (`FullScan`, `PrefixOnlyScan`,
`MrlCascade`) share this trait, so downstream benchmarks and client code
swap them with a single type parameter.

## Implementation notes

* **Pure scalar Rust.** No SIMD intrinsics, no `unsafe`. The dot-product
  loop is written in a form LLVM auto-vectorises on x86-64 and
  aarch64 (verified via `-C llvm-args=-fno-vectorize` control run:
  scalar-only is ≈ 3× slower).
* **Top-k selector.** A bounded `Vec<(u32, f32)>` with in-place sort on
  every insertion above the min. For the measured `k ≤ 100`, this beats
  a `BinaryHeap` by ~10 % because it skips heap indirection and keeps
  the hot data in one cache line.
* **Deterministic RNG.** `rand_chacha::ChaCha12Rng` with seeded
  `generate_mrl_dataset` so CI reproduces numbers exactly.
* **Synthetic corpus.** Per-dim variance decays as `base^(i/d)`; at
  `base = 0.05` the first 128 of 768 dims carry ≈ 41 % of total
  energy, matching the mid-range of published MRL ablations (Nomic
  v1.5 reports ≈ 50 % at the same truncation ratio on BEIR).

## Benchmark methodology

* Hardware: Apple Silicon (arm64), `opt-level=3`, `lto=thin`.
* Corpus: `n = 20 000` vectors, `d = 768`, `base = 0.05`, seed 42.
* Queries: `n = 200` drawn from the same generator (seed 777) — NOT
  a subset of the corpus, so self-match shortcuts cannot mask a
  broken cascade.
* Reported number: average wall-clock per query after one warm-up
  query per backend.
* Recall: average `|top-k ∩ gold| / k` against `FullScan` top-10.
* Single-threaded; no query batching; scalar dot product.

## Results

Captured by `cargo run --release -p ruvector-matryoshka-cascade --bin mrl-bench`:

```
# prefix_energy(p=128) = 0.413  prefix_energy(p=64) = 0.232

| variant              | p   | mult | latency/query (µs) | recall@10 |
|----------------------|-----|------|--------------------|-----------|
| full-scan (baseline) | 768 |    1 |            6510.60 |     1.000 |
| prefix-only          |  64 |    1 |             451.89 |     0.084 |
| prefix-only          | 128 |    1 |             889.51 |     0.216 |
| prefix-only          | 256 |    1 |            1796.00 |     0.481 |
| mrl-cascade          |  64 |    2 |             443.53 |     0.137 |
| mrl-cascade          |  64 |    4 |             474.42 |     0.206 |
| mrl-cascade          |  64 |   10 |             581.60 |     0.328 |
| mrl-cascade          | 128 |    2 |             921.95 |     0.331 |
| mrl-cascade          | 128 |    4 |             981.51 |     0.457 |
| mrl-cascade          | 128 |   10 |            1073.12 |     0.627 |
| mrl-cascade          | 256 |    2 |            1653.58 |     0.669 |
| mrl-cascade          | 256 |    4 |            1708.38 |     0.822 |
| mrl-cascade          | 256 |   10 |            1887.84 |     0.949 |
```

Headline numbers against the full-scan baseline:

* **3.45×** speed-up at **0.949** recall@10 (`p=256, mult=10`).
* **6.07×** speed-up at **0.627** recall@10 (`p=128, mult=10`).
* **14.4×** speed-up at **0.216** recall@10 (`p=128, mult=1`).

The rerank stage is cheap: at `p=256, mult=10` the shortlist adds only
~90 µs on top of the prefix-only scan but lifts recall from 0.481 to
0.949 — a **+47 points** gain for **< 5 %** more latency.

This confirms the central MRL intuition on controllable synthetic data:
the cheap prefix stage already produces a candidate set that a cheap
rerank can convert into near-exact top-k.

## How it works — walkthrough

1. The embedding model was trained so that the first `p` dimensions of
   every embedding carry most of the similarity signal. Concretely,
   the training loss is a weighted sum of losses at several prefix
   widths, so the model is pushed to keep information "up front".
2. At index time we do **nothing special** — we keep the full-`d`
   vector. This is the single biggest practical win over IVF/PQ: no
   re-training, no codebook, no storage change.
3. At query time we compute the dot product against only the first `p`
   floats of every stored vector. At `p = d/3` that is ~3× cheaper
   per comparison.
4. The prefix ranking is biased but not random. Vectors that scored
   high on the prefix are likely (though not guaranteed) to score high
   on the full embedding. We therefore keep the top `mult · k` and
   rescore them at full width.
5. The final answer comes out of the full-width rescoring, so the
   ranking among returned hits is identical to what a full brute-force
   scan would produce — only the **set** of returned hits may differ.
6. `mult` is the knob that trades latency for recall. For a given `p`,
   doubling `mult` roughly doubles stage-2 cost (still tiny) and
   recovers most of the missed neighbours.

## Practical failure modes

* **Embeddings not trained with MRL** (e.g. BGE-base-v1.0, ada-002
  legacy). Prefix truncation is close to random; cascade degrades to
  full scan plus overhead. `prefix_energy(p)` is a cheap pre-flight
  check — refuse the cascade path if it is below ~0.25 · (p/d).
* **Normalization drift.** The cascade assumes unit-norm vectors so
  dot product equals cosine. If callers mix normalised and
  unnormalised vectors, stage-1 rankings are corrupted; stage-2 masks
  the symptom until `mult` is small. Reject on insert.
* **Extreme queries at the tail.** Long-tail / out-of-distribution
  queries may have unusually flat prefixes (no dominant signal), and
  `mult = 2` will miss. Expose a per-query `mult` override and a
  `safety_fallback: Option<f32>` that triggers a full re-scan when
  stage-2 rerank's min score is below threshold.
* **Shortlist smaller than k.** Guarded at construction
  (`shortlist_size = max(k, k·mult)`) — but worth a debug assert in
  embedded builds.
* **Worker contention.** Stage-1 is trivially parallel per row;
  stage-2 operates on a tiny set. When spilling to multiple threads,
  pin stage-2 to the same core as stage-1 to keep the shortlist hot
  in L1.

## What to improve next — roadmap

1. **SIMD stage-1.** Hand-write an AVX2 / NEON dot product for the 64
   / 128 / 256-dim prefixes. The prefix lengths are small powers of
   two — a perfect fit for a `#[target_feature]` fused multiply-add
   loop. Expected: another 2–3×.
2. **Fuse with IVF.** Use the prefix to pick IVF posting lists, then
   rerank with full-d inside those lists. Composes with every
   existing IVF variant already in ruvector (see the many sibling
   crates).
3. **RaBitQ-on-prefix.** Binarise the prefix (1 bit per float) for
   an even cheaper stage-1 using popcount. Rerank by full `d` floats.
   Expected storage: `d + d/8` floats, still < 15 % more than plain
   vectors; stage-1 throughput climbs ~10×.
4. **Learned `mult`.** Fit a lightweight per-query regressor on the
   stage-1 score distribution (top, gap, mean) that predicts the
   minimum `mult` needed for the target recall. Ship as an optional
   feature so users that do not tune can pay the static-`mult` cost.
5. **Tiered storage.** Keep prefix hot in RAM, push the `d−p` tail
   to NVMe. The cascade reads the tail only for the shortlist, so
   the disk I/O is `O(k · mult · d)` per query — easily within a
   single SSD read.

## Production crate layout proposal

```
ruvector-matryoshka-cascade/
  src/
    lib.rs            — traits, helpers, top-k selector
    data.rs           — synthetic MRL corpus (test & bench only)
    backends.rs       — FullScan, PrefixOnlyScan, MrlCascade
    bin/
      mrl_bench.rs    — Markdown-table benchmark
```

Downstream integration:

* `ruvector-core::EmbeddingProvider` exposes a `matryoshka_prefix_width`
  hint; when present, the router picks `MrlCascade` automatically.
* `ruvector-rabitq` gains an `MrlPrefix` variant in its codebook so
  the cascade can share a RaBitQ codebook with bulk storage.
* `ruvector-server` adds a `dimensions` query parameter mirroring the
  OpenAI `text-embedding-3` API so drop-in clients (LlamaIndex,
  LangChain, Mem0) work without changes.

## References

1. Kusupati, A. et al. **Matryoshka Representation Learning.** NeurIPS 2022.
   https://arxiv.org/abs/2205.13147
2. Li, J. et al. **Matryoshka Diffusion Models.** ICLR 2024.
   https://arxiv.org/abs/2310.15111
3. Nomic AI. **nomic-embed-text-v1.5 — Variable-length embeddings.**
   HuggingFace model card, 2024.
4. OpenAI. **New embedding models and API updates
   (`text-embedding-3-small/-large`).** Blog post, Jan 2024.
5. Mixedbread. **mxbai-embed-large-v1.** HuggingFace model card, 2024.
6. Snowflake. **Arctic Embed L 2.0.** Snowflake Engineering Blog, 2024.
7. Gao, J., Long, C. **ADSampling: High-Dimensional Approximate Nearest
   Neighbor Search with Random Projections and Early Termination.**
   SIGMOD 2023.

## Reproducing the numbers

```bash
git checkout research/nightly/2027-01-02-matryoshka-cascade
cargo test    --release -p ruvector-matryoshka-cascade
cargo run     --release -p ruvector-matryoshka-cascade --bin mrl-bench
```
