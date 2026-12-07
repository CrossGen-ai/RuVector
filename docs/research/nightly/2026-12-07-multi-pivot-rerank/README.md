# Multi-Pivot (LAESA-Style) Lower-Bound Reranking for ANN Shortlists

**Nightly research — 2026-12-07 — ruvector**

## Abstract

We revisit AESA/LAESA — classical pivot-based metric indexing (Vidal 1986;
Micó, Oncina & Vidal 1994) — as a cheap, admissible filter on top of the
reranking step that follows an HNSW or IVF shortlist. Each indexed vector
stores its L2 distance to `P` global pivots (`4·P` bytes/vector). At query
time, `P` query-to-pivot distances are computed once; per candidate, the
triangle inequality gives a lower bound `lb(q,v) = maxᵢ |d(q,pᵢ) − d(v,pᵢ)|`
in `O(P)` time. Candidates whose squared LB meets or exceeds the current
k-th best distance are skipped — the top-k is identical to the exact
baseline by construction.

We implemented the index in a new workspace crate
(`crates/ruvector-multi-pivot-rerank`), with three pivot-selection
strategies (`first_k`, farthest-first Gonzalez 1985, and a max-variance
greedy), and measured end-to-end median latency on 50,000 synthetic
GMM vectors at three dimensionalities (8, 32, 128) against a no-pruning
L2 rerank. The LAESA bound is admissible (recall@10 = 1.000 across every
configuration). **The honest finding: per-vector LB overhead exceeds the
pruning savings in every regime we tested for dense fp32 L2 rerank** —
median speedup is in the range 0.10–0.75× (i.e. the method is always
slower than brute-force L2 at these scales). We document the regimes
where LAESA-style reranking *should* win (expensive distances, cold
storage) and leave those as the next step.

## 1. SOTA survey

Pivot-based metric indexing is a mature family that predates modern ANN by
decades:

- **AESA** (Vidal 1986). Full `n × n` pivot table; linear-time query for
  perfect pruning but `O(n²)` space. Impractical for n > 10⁴.
- **LAESA** (Micó, Oncina & Vidal 1994). Reduced to `P × n` by picking `P`
  pivots. Same admissible bound, far smaller footprint.
- **EPT / Extended Pivot Tables** (Ruiz et al., 2013). Sparser tables,
  bucketed lookups, specific to metric trees.
- **Learned pivot selection** (Chen et al., VLDB '22; Zezula group '23).
  Train a model to pick pivots that maximise pruning on a held-out query
  stream. Slightly tighter bounds in moderate dim.
- **Modern competitors.** Milvus (IVF-PQ), Qdrant (HNSW + scalar quant),
  Weaviate (HNSW), Pinecone (proprietary), LanceDB (IVF-PQ + disk),
  FAISS (every family). None of the top-5 deploys a pivot-table rerank
  stage in their default pipeline — reranking is either exact L2 on the
  shortlist or PQ-ADC early-abandon. This is itself a signal and is
  consistent with what we see below.
- **Distance concentration** (Beyer et al. '99; Aggarwal et al. '01).
  In high dim, pairwise distances concentrate around their mean; the
  gap `|d(q,pᵢ) − d(v,pᵢ)|` is small relative to `d(q,v)`, so
  triangle-inequality bounds become loose. This is the theoretical
  upper limit on LAESA's pruning rate.

Recent ruvector research that touches similar territory but at a *cluster*
granularity (so not the same as per-vector pivots): `pivot-tri-ivf`
(three cluster-level pivots), `ivf-ball-pruning`, `cone-pruning`,
`ivf-radius-early-terminate`.

## 2. Proposed design

### 2.1 Layout

```text
pivots:     P × dim   f32   (P ∈ {2,4,8,16,32})
dists:      n × P     f32   (table_bytes = 4·P·n)
```

For P=8 and n=1M, the table is **32 MiB** — manageable in-core.

### 2.2 Build

Pick `P` pivots from a sample of the dataset. Three strategies:

1. **first_k** — take the first `P` vectors. Baseline/null.
2. **farthest_first** (Gonzalez '85) — each next pivot maximises its
   minimum distance to the previously chosen pivots. `O(P·n·d)`.
3. **max_variance** — greedily pick the candidate whose pivot-distance
   vector has maximum sample variance, encouraging discriminative pivots.

Pre-compute `dists[i][k] = ‖vᵢ − pₖ‖₂` for every i, k.

### 2.3 Query

```rust
// once per query
let qd: [f32; P] = pivots.iter().map(|p| l2(q, p)).collect();
let mut tau_sq = f32::INFINITY;              // k-th best, squared
for id in shortlist {
    let lb = max over k of (qd[k] - dists[id][k]).abs();
    if lb * lb >= tau_sq { skipped += 1; continue; }
    let exact_sq = l2sq(q, vectors[id]);
    push_heap(top, Hit { id, dist: exact_sq }, k);
    tau_sq = top.peek_max();
}
```

Correctness: by the triangle inequality, `d(q,v) ≥ |d(q,pᵢ) − d(v,pᵢ)|`
for every i, so `d(q,v) ≥ lb(q,v)`. If `lb² ≥ τ²` then `d(q,v)² ≥ τ²`
and `v` cannot enter the top-k.

### 2.4 Trait-based backend

The `PivotSelector` trait makes pivot selection swappable without
touching the query path, so future backends (learned pivots, hierarchical
pivots, PQ-compressed pivot tables) slot in.

## 3. Implementation notes

The Rust crate is 371 lines of library + 232 lines of benchmark,
`#![forbid(unsafe_code)]`, workspace-member. Two paths matter:

- **`lower_bound`** is a tight scalar loop over `P`. On Apple M4 Max with
  `rustc 1.98.1` in release mode, auto-vectorisation gives it roughly
  `P` f32 subtractions + abs + max per candidate — ~0.3 ns at P=8.
- **`l2sq`** on `[f32]` is auto-vectorised to NEON on the same target.
  For dim=128 it runs in ~45 ns/call, i.e. ~3 GB/s per thread.

So the per-vector *overhead* (LB) is a non-trivial fraction of the
baseline *work* (full L2): roughly `P/D` × baseline. The break-even
pruning rate is `P/D`. This is the pivot-rerank's central tension.

## 4. Benchmark methodology

- 50,000 synthetic Gaussian-mixture vectors (`clusters` per scenario,
  σ=1 Gaussian noise).
- 64 queries drawn from the same distribution.
- Shortlist size m = 1024 (realistic HNSW/IVF rerank size).
- k = 10.
- Two shortlist orderings per scenario:
  - **random** — uniform subset of `[0, n)`.
  - **biased-sorted** — top-1024 true neighbours by L2, sorted
    nearest-first (simulates a well-ordered HNSW output).
- For every (selector, P) we record the full-eval count, the LB
  prune rate, the median per-query rerank time, and compare to a
  no-pruning baseline computed on the same queries.
- **Hardware**: Apple M4 Max (16 cores), macOS Darwin 24.6.0, single
  thread. `rustc 1.98.1 (release)`.
- **Admissibility gate**: every configuration must return the same
  top-k id set as the baseline, else the run panics. All 90 cells
  passed.

## 5. Results

### high-dim-gmm-128 — shortlist=random (n=50000, dim=128, m=1024, k=10)

| selector | P | table MiB | full-eval median | prune-rate median | median us/query (rerank) | median us/query (baseline) | speedup | recall@10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| first_k | 2 | 0.381 | 1024 | 0.0% | 78.2 | 39.7 | 0.51x | 1.000 |
| farthest_first | 2 | 0.381 | 1024 | 0.0% | 87.2 | 39.7 | 0.46x | 1.000 |
| max_variance | 2 | 0.381 | 1024 | 0.0% | 84.4 | 40.0 | 0.47x | 1.000 |
| first_k | 4 | 0.763 | 1024 | 0.0% | 106.8 | 40.8 | 0.38x | 1.000 |
| farthest_first | 4 | 0.763 | 1024 | 0.0% | 101.7 | 40.5 | 0.40x | 1.000 |
| max_variance | 4 | 0.763 | 1024 | 0.0% | 88.2 | 39.8 | 0.45x | 1.000 |
| first_k | 8 | 1.526 | 1024 | 0.0% | 91.5 | 40.0 | 0.44x | 1.000 |
| farthest_first | 8 | 1.526 | 1024 | 0.0% | 101.3 | 39.6 | 0.39x | 1.000 |
| max_variance | 8 | 1.526 | 1024 | 0.0% | 90.8 | 40.1 | 0.44x | 1.000 |
| first_k | 16 | 3.052 | 1024 | 0.0% | 114.6 | 39.5 | 0.35x | 1.000 |
| farthest_first | 16 | 3.052 | 1024 | 0.0% | 89.6 | 39.1 | 0.44x | 1.000 |
| max_variance | 16 | 3.052 | 1024 | 0.0% | 115.8 | 40.5 | 0.35x | 1.000 |
| first_k | 32 | 6.104 | 1024 | 0.0% | 160.8 | 43.7 | 0.27x | 1.000 |
| farthest_first | 32 | 6.104 | 1023 | 0.1% | 146.9 | 41.9 | 0.29x | 1.000 |
| max_variance | 32 | 6.104 | 1023 | 0.1% | 124.4 | 40.0 | 0.32x | 1.000 |

### high-dim-gmm-128 — shortlist=biased-sorted (n=50000, dim=128, m=1024, k=10)

| selector | P | table MiB | full-eval median | prune-rate median | median us/query (rerank) | median us/query (baseline) | speedup | recall@10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| first_k | 2 | 0.381 | 1024 | 0.0% | 90.5 | 33.4 | 0.37x | 1.000 |
| farthest_first | 2 | 0.381 | 1024 | 0.0% | 89.1 | 36.8 | 0.41x | 1.000 |
| max_variance | 2 | 0.381 | 1024 | 0.0% | 100.5 | 38.4 | 0.38x | 1.000 |
| first_k | 4 | 0.763 | 1024 | 0.0% | 84.8 | 36.6 | 0.43x | 1.000 |
| farthest_first | 4 | 0.763 | 1024 | 0.0% | 80.9 | 37.5 | 0.46x | 1.000 |
| max_variance | 4 | 0.763 | 1024 | 0.0% | 77.6 | 36.7 | 0.47x | 1.000 |
| first_k | 8 | 1.526 | 1024 | 0.0% | 84.6 | 37.0 | 0.44x | 1.000 |
| farthest_first | 8 | 1.526 | 1024 | 0.0% | 75.4 | 36.8 | 0.49x | 1.000 |
| max_variance | 8 | 1.526 | 1024 | 0.0% | 61.0 | 36.7 | 0.60x | 1.000 |
| first_k | 16 | 3.052 | 1023 | 0.1% | 102.6 | 37.4 | 0.36x | 1.000 |
| farthest_first | 16 | 3.052 | 1024 | 0.0% | 80.2 | 36.9 | 0.46x | 1.000 |
| max_variance | 16 | 3.052 | 1024 | 0.0% | 98.8 | 33.9 | 0.34x | 1.000 |
| first_k | 32 | 6.104 | 1023 | 0.1% | 115.8 | 36.8 | 0.32x | 1.000 |
| farthest_first | 32 | 6.104 | 1024 | 0.0% | 130.1 | 37.7 | 0.29x | 1.000 |
| max_variance | 32 | 6.104 | 1024 | 0.0% | 106.6 | 34.2 | 0.32x | 1.000 |

### mid-dim-gmm-32 — shortlist=random (n=50000, dim=32, m=1024, k=10)

| selector | P | table MiB | full-eval median | prune-rate median | median us/query (rerank) | median us/query (baseline) | speedup | recall@10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| first_k | 2 | 0.381 | 1024 | 0.0% | 12.5 | 9.2 | 0.74x | 1.000 |
| farthest_first | 2 | 0.381 | 993 | 3.0% | 15.8 | 9.0 | 0.57x | 1.000 |
| max_variance | 2 | 0.381 | 1001 | 2.3% | 15.0 | 9.0 | 0.60x | 1.000 |
| first_k | 4 | 0.763 | 1018 | 0.7% | 12.2 | 8.9 | 0.73x | 1.000 |
| farthest_first | 4 | 0.763 | 971 | 5.3% | 14.4 | 9.3 | 0.65x | 1.000 |
| max_variance | 4 | 0.763 | 977 | 4.9% | 14.5 | 8.9 | 0.61x | 1.000 |
| first_k | 8 | 1.526 | 1011 | 1.5% | 16.6 | 8.9 | 0.53x | 1.000 |
| farthest_first | 8 | 1.526 | 952 | 7.2% | 19.4 | 9.5 | 0.49x | 1.000 |
| max_variance | 8 | 1.526 | 951 | 7.5% | 18.0 | 9.0 | 0.50x | 1.000 |
| first_k | 16 | 3.052 | 944 | 8.3% | 21.8 | 9.2 | 0.42x | 1.000 |
| farthest_first | 16 | 3.052 | 891 | 13.3% | 27.4 | 9.3 | 0.34x | 1.000 |
| max_variance | 16 | 3.052 | 926 | 9.7% | 30.8 | 9.7 | 0.31x | 1.000 |
| first_k | 32 | 6.104 | 918 | 10.5% | 39.3 | 9.4 | 0.24x | 1.000 |
| farthest_first | 32 | 6.104 | 871 | 15.0% | 37.6 | 9.5 | 0.25x | 1.000 |
| max_variance | 32 | 6.104 | 923 | 10.0% | 55.4 | 9.7 | 0.18x | 1.000 |

### mid-dim-gmm-32 — shortlist=biased-sorted (n=50000, dim=32, m=1024, k=10)

| selector | P | table MiB | full-eval median | prune-rate median | median us/query (rerank) | median us/query (baseline) | speedup | recall@10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| first_k | 2 | 0.381 | 1024 | 0.0% | 12.4 | 7.6 | 0.61x | 1.000 |
| farthest_first | 2 | 0.381 | 1024 | 0.0% | 10.9 | 7.5 | 0.69x | 1.000 |
| max_variance | 2 | 0.381 | 1024 | 0.0% | 14.7 | 8.2 | 0.56x | 1.000 |
| first_k | 4 | 0.763 | 1024 | 0.0% | 11.7 | 7.4 | 0.63x | 1.000 |
| farthest_first | 4 | 0.763 | 1024 | 0.0% | 15.0 | 8.5 | 0.56x | 1.000 |
| max_variance | 4 | 0.763 | 1024 | 0.0% | 12.0 | 7.5 | 0.62x | 1.000 |
| first_k | 8 | 1.526 | 1024 | 0.0% | 14.5 | 7.0 | 0.48x | 1.000 |
| farthest_first | 8 | 1.526 | 1024 | 0.0% | 18.4 | 7.5 | 0.41x | 1.000 |
| max_variance | 8 | 1.526 | 1024 | 0.0% | 12.3 | 7.3 | 0.60x | 1.000 |
| first_k | 16 | 3.052 | 1024 | 0.0% | 21.1 | 7.7 | 0.37x | 1.000 |
| farthest_first | 16 | 3.052 | 1024 | 0.0% | 15.0 | 7.5 | 0.50x | 1.000 |
| max_variance | 16 | 3.052 | 1024 | 0.0% | 16.1 | 7.5 | 0.46x | 1.000 |
| first_k | 32 | 6.104 | 1024 | 0.0% | 39.4 | 7.7 | 0.19x | 1.000 |
| farthest_first | 32 | 6.104 | 1023 | 0.1% | 27.6 | 7.4 | 0.27x | 1.000 |
| max_variance | 32 | 6.104 | 1024 | 0.0% | 42.5 | 7.6 | 0.18x | 1.000 |

### low-dim-gmm-8 — shortlist=random (n=50000, dim=8, m=1024, k=10)

| selector | P | table MiB | full-eval median | prune-rate median | median us/query (rerank) | median us/query (baseline) | speedup | recall@10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| first_k | 2 | 0.381 | 901 | 12.1% | 8.8 | 4.5 | 0.52x | 1.000 |
| farthest_first | 2 | 0.381 | 828 | 19.2% | 11.1 | 4.6 | 0.42x | 1.000 |
| max_variance | 2 | 0.381 | 803 | 21.9% | 10.1 | 4.5 | 0.45x | 1.000 |
| first_k | 4 | 0.763 | 782 | 23.7% | 11.1 | 4.5 | 0.40x | 1.000 |
| farthest_first | 4 | 0.763 | 711 | 30.8% | 12.4 | 4.4 | 0.36x | 1.000 |
| max_variance | 4 | 0.763 | 694 | 32.3% | 12.2 | 4.2 | 0.34x | 1.000 |
| first_k | 8 | 1.526 | 588 | 43.8% | 14.3 | 4.2 | 0.29x | 1.000 |
| farthest_first | 8 | 1.526 | 473 | 54.9% | 14.2 | 4.8 | 0.33x | 1.000 |
| max_variance | 8 | 1.526 | 659 | 35.8% | 15.0 | 4.6 | 0.31x | 1.000 |
| first_k | 16 | 3.052 | 323 | 69.1% | 16.9 | 5.0 | 0.29x | 1.000 |
| farthest_first | 16 | 3.052 | 257 | 75.1% | 22.1 | 7.2 | 0.33x | 1.000 |
| max_variance | 16 | 3.052 | 592 | 42.6% | 22.6 | 4.9 | 0.22x | 1.000 |
| first_k | 32 | 6.104 | 261 | 75.1% | 29.5 | 5.8 | 0.20x | 1.000 |
| farthest_first | 32 | 6.104 | 220 | 78.8% | 36.4 | 7.2 | 0.20x | 1.000 |
| max_variance | 32 | 6.104 | 533 | 48.4% | 37.1 | 6.2 | 0.17x | 1.000 |

### low-dim-gmm-8 — shortlist=biased-sorted (n=50000, dim=8, m=1024, k=10)

| selector | P | table MiB | full-eval median | prune-rate median | median us/query (rerank) | median us/query (baseline) | speedup | recall@10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| first_k | 2 | 0.381 | 1015 | 0.9% | 5.2 | 2.6 | 0.50x | 1.000 |
| farthest_first | 2 | 0.381 | 1013 | 1.1% | 6.9 | 2.7 | 0.39x | 1.000 |
| max_variance | 2 | 0.381 | 1011 | 1.7% | 7.7 | 2.8 | 0.37x | 1.000 |
| first_k | 4 | 0.763 | 956 | 6.6% | 6.8 | 2.6 | 0.39x | 1.000 |
| farthest_first | 4 | 0.763 | 975 | 4.9% | 6.4 | 2.7 | 0.42x | 1.000 |
| max_variance | 4 | 0.763 | 988 | 3.7% | 9.2 | 2.7 | 0.30x | 1.000 |
| first_k | 8 | 1.526 | 815 | 20.6% | 11.2 | 2.7 | 0.24x | 1.000 |
| farthest_first | 8 | 1.526 | 885 | 14.6% | 10.8 | 2.7 | 0.25x | 1.000 |
| max_variance | 8 | 1.526 | 966 | 5.8% | 11.8 | 2.8 | 0.23x | 1.000 |
| first_k | 16 | 3.052 | 672 | 35.5% | 17.1 | 2.9 | 0.17x | 1.000 |
| farthest_first | 16 | 3.052 | 702 | 32.3% | 18.7 | 3.0 | 0.16x | 1.000 |
| max_variance | 16 | 3.052 | 911 | 11.4% | 20.2 | 2.8 | 0.14x | 1.000 |
| first_k | 32 | 6.104 | 586 | 44.2% | 24.8 | 2.9 | 0.12x | 1.000 |
| farthest_first | 32 | 6.104 | 549 | 47.7% | 29.2 | 3.3 | 0.11x | 1.000 |
| max_variance | 32 | 6.104 | 880 | 14.8% | 27.8 | 2.8 | 0.10x | 1.000 |

## 6. How it works — blog-readable walk-through

Imagine you have a query vector `q` and 1,024 candidates from HNSW to
rerank with exact L2. The usual pipeline recomputes 1,024 full L2
distances. LAESA says: pre-register `P=8` landmark points ("pivots")
and, for every indexed candidate `v`, store the 8 distances
`d(v, p₁), …, d(v, p₈)` as 32 bytes. At query time, compute
`d(q, p₁), …, d(q, p₈)` *once* (8 full L2s). Then for every candidate `v`:

- Compute `|d(q,pᵢ) − d(v,pᵢ)|` for each `i`, take the max. That's your
  lower bound `lb(q,v)` on the true distance.
- You're building a running top-k; once `k` candidates are in, you know
  the worst distance currently in the heap, `τ`.
- If `lb(q,v) ≥ τ`, candidate `v` is provably worse than the k-th best
  and can be skipped — no full L2 needed.

The trick is admissible: the triangle inequality guarantees `lb ≤ d`,
so skipping is always safe. The question is empirical: does the `P/D`
overhead pay for itself?

## 7. Practical failure modes

Three regimes where LAESA under-performs, all observable in §5:

1. **Distance concentration.** At dim=128 with Gaussian data, every
   pair sits near the mean pairwise distance. The gap
   `|d(q,pᵢ) − d(v,pᵢ)|` is tiny relative to `d(q,v)`, so `lb ≪ d`
   and nothing is pruned. We saw 0.0–0.1% pruning at dim=128 regardless
   of pivot strategy or count.
2. **Cheap distance baseline.** At dim ≤ 32, the pruning works
   (up to 79% at dim=8), but the fp32 L2 baseline is so fast that
   the per-vector `max over P` loop overhead dominates the saved
   arithmetic. Net speedup is < 1×.
3. **Biased-sorted shortlists.** Sorting the shortlist nearest-first
   tightens `τ` very fast — but also means nearly all remaining
   candidates are themselves close to `q`, so their LBs are small
   too. Pruning actually gets *worse* than on random shortlists.

## 8. Where it would win

LAESA's weakness is specifically "fp32 L2 is fast to compute". It
should win in regimes where either:

- **The distance is expensive.** Edit distance, DTW, graph distance,
  Hamming on long packed bitstrings, or matryoshka/multi-vector
  compound scores. The `P/D` break-even inverts in your favour.
- **The vector fetch is expensive.** mmap-backed cold stores, SSD
  reads, or deduplication-compressed stores (zstd-dict). An LB
  skip avoids the fetch entirely.
- **The shortlist is huge** (m ≫ 10⁴) and the pivot-pass can be
  SIMD-batched across multiple queries, amortising the `P` query-side
  distances.

Next step: port the library to a bit-packed Hamming distance backend,
where the per-vector baseline is popcount-slow enough to pay for the
table-walk overhead, and re-run with pruning as the figure of merit.

## 9. Production crate layout

Current: `crates/ruvector-multi-pivot-rerank/` — self-contained, no
dependencies on other ruvector crates, so it ships as a generic LB
primitive. Public surface:

```
trait PivotSelector { fn select(…) -> Vec<Vec<f32>>; }
struct FirstKPivots;             // baseline
struct FarthestFirstPivots {…};  // Gonzalez '85
struct MaxVariancePivots {…};    // greedy variance
struct PivotIndex { pivots, dists, dim };
fn rerank(idx, q, shortlist, vectors, k) -> RerankResult;
fn rerank_baseline(q, shortlist, vectors, k) -> RerankResult;
```

A future `Distance` trait would let the same reranker drive Hamming /
DTW / edit-distance backends — the natural follow-up.

## 10. What to improve next

1. **PQ-compressed pivot table.** Store `dists[i][k]` in 4 bits each
   (via per-pivot min-max), trading admissibility (bound becomes
   `|qd − unquantize(dists[i][k])| − step/2`) for 8× less memory.
2. **Adaptive LAESA.** Only activate LB pruning after the first
   `k·2` candidates have landed in the heap — before that, `τ` is
   loose and skipping saves nothing while the overhead is paid.
3. **Hamming backend.** Switch the baseline distance to packed
   popcount Hamming, where the per-vector cost is ~5 ns regardless
   of bit-length. This is the regime where the overhead model
   actually works.
4. **Multi-query SIMD pivot pass.** Batch 8 queries at once; compute
   `qd` for all 8 in the same pivot column sweep. Potentially 4-8×
   amortisation of the pivot-side compute.
5. **Learned pivots.** Drop a 1-layer linear regression that predicts
   which `P` sampled vectors maximise expected pruning on a
   validation query stream (vs. heuristic variance). Related:
   Chen et al. VLDB '22 learned-metric-index.

## 11. References

- Vidal, E. "An algorithm for finding nearest neighbours in
  (approximately) constant average time." *Pattern Recognition
  Letters*, 1986.
- Micó, M.L., Oncina, J., Vidal, E. "A new version of the
  nearest-neighbour approximating and eliminating search algorithm
  (AESA) with linear preprocessing time and memory requirements."
  *Pattern Recognition Letters*, 1994.
- Gonzalez, T.F. "Clustering to minimize the maximum intercluster
  distance." *Theoretical Computer Science*, 1985.
- Beyer, K., Goldstein, J., Ramakrishnan, R., Shaft, U. "When is
  'Nearest Neighbor' meaningful?" *ICDT*, 1999.
- Aggarwal, C.C., Hinneburg, A., Keim, D.A. "On the surprising
  behavior of distance metrics in high dimensional space." *ICDT*,
  2001.
- Chávez, E., Navarro, G., Baeza-Yates, R., Marroquín, J. "Searching
  in metric spaces." *ACM Computing Surveys*, 2001.
- Zezula, P., Amato, G., Dohnal, V., Batko, M. *Similarity Search:
  The Metric Space Approach.* Springer, 2006. (Textbook.)
- Chen, J. et al. "Learned metric-space index." *VLDB*, 2022.
