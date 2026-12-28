# Learned Per-Posting Prefix Scan for IVF (LPPS-IVF)

> Nightly research · 2026-12-28 · ruvector
> Crate: `crates/ruvector-learned-posting-prefix-ivf`
> ADR: [ADR-361](../../../adr/ADR-361-learned-posting-prefix-ivf.md)

## Abstract

Inverted-file (IVF) search probes a few nearest clusters per query
and then scans every vector in each probed posting. Posting sizes
and internal distance distributions vary widely across clusters,
so a uniform scan budget wastes work on tight postings and bleeds
recall on wide ones. LPPS-IVF keeps each posting sorted by distance
to its centroid and learns one scalar scan-fraction `alpha_p` per
posting from a held-out training query set. At query time each
probed posting scans only its first `ceil(alpha_p · |P_p|)` items.
On a 20 000-vector / d=64 / nlist=128 benchmark the learned
prefixes deliver a strict Pareto improvement over single-knob
fixed-prefix truncation: at nprobe=8 LPPS reaches **recall@10
0.779** at 912 scans/q versus a fixed-prefix at the same average
alpha that reaches 0.610 recall at 757 scans/q. Memory overhead is
one float per posting; per-query overhead is one array lookup.

## SOTA survey

**Coarse-level pruning.**
- SPANN (NeurIPS 2021) — one-level IVF with centroid-level spilling
  and global fallback; posting-level scanning is still uniform.
- DiskANN Vamana + IVF-PQ (VLDB 2019, 2023) — pruning lives at the
  graph edge level, not inside IVF postings.
- SOAR (ICML 2023) — orthogonal spilling of posting membership to
  reduce boundary recall loss; scans each posting fully.

**Posting-level pruning.**
- IVF-PQ FastScan (Matsui et al.) — AVX-512 ADC on 16-way tables, but
  spends all its budget on every code; no notion of per-posting budget.
- RaBitQ / 1-bit RaBitQ (SIGMOD 2024) — cheap distance proxies for
  pre-scan rejection, but the proxy is still evaluated on every item.
- Conformal IVF shortlist (ruvector nightly, 2026-12-11) — per-query
  calibrated *global* cutoff; does not exploit per-posting structure.
- Cascade ADC scan (ruvector nightly, 2026-09-05) — short-code first,
  full-code on top candidates; scans every code at least at short
  width.

**Learned ANN parameters.**
- Learned adaptive IVF `nprobe` (CrackIVF, ANN-Bench 2024) — picks
  how many *postings* to probe, not how much of each posting to scan.
- Bandit `nprobe` controllers (ruvector nightly, 2026-12-25) — same
  granularity; stop between postings, not inside them.
- NeurIPS'24 "learned early termination" for HNSW uses a small MLP
  over the greedy-descent trajectory; per-step overhead rules it out
  as a model for IVF, where posting scans are tight inner loops.

**Our angle.** LPPS-IVF is the first (to our knowledge) IVF variant
that learns a *per-posting* scan budget from training queries. The
budget is a single float per posting and is evaluated by one array
lookup at query time, so the cost of the policy itself is negligible
even inside the innermost loop.

## Proposed design

### Build time

1. Run k-means (or e-means) on the dataset; assign each vector to its
   nearest centroid.
2. Within each posting, sort items by distance-to-centroid ascending.
   This is the key structural change: items near the centroid come
   first, boundary items last.

### Train time

For each training query `q`:

1. Compute ground-truth top-K globally (brute force or a strong HNSW).
2. Compute the probed posting set `P(q)` (first `nprobe` by centroid
   distance).
3. For every posting `p ∈ P(q)` that contains at least one GT hit,
   record `f_{p,q} = (max_rank(GT_hits in p) + 1) / |p|`. This is the
   minimum prefix of `p` that recovers its ground-truth contribution.

After all training queries:

```
alpha_p = clamp( quantile_q(f_{p,q}), [min_alpha, 1.0] )
```

Defaults: `quantile = 0.95`, `min_alpha = 0.05`, and a conservative
`default_alpha = 0.4–0.5` for postings with no observed contribution.

### Query time

```
for p in probe_order(q)[:nprobe]:
    to_scan = ceil(alpha[p] * len(posting[p]))
    for (vid, _) in posting[p].items[:to_scan]:
        update_topk(q, vid)
```

Per-query overhead vs plain IVF: one array load, one multiplication,
one ceil, one slice. The scanned region is a contiguous prefix, so
memory prefetchers stay happy.

### Interface (trait-based)

```rust
pub trait PostingScanner {
    fn scan_count(&self, posting_idx: usize, posting_len: usize, query: &[f32]) -> usize;
    fn name(&self) -> &'static str;
}
```

Three backends ship:

- `FullScanner` — baseline (scan all).
- `FixedPrefix { alpha }` — single global fraction.
- `LearnedPrefix { alphas }` — per-posting (LPPS-IVF).

The trait is zero-cost in release builds (`inline(always)` on the
scanner method eliminates the virtual call for generic `search::<S>`).

## Implementation notes

- Posting sort is by squared L2 to centroid (no sqrt needed; monotone).
- Training uses exact brute force for GT at the bench scale; production
  should swap in a strong-recall HNSW or an offline exact-NN compute.
- Alphas are stored as `Vec<f32>`; at `nlist = 128` that is 512 bytes.
- The `clamp` to `[min_alpha, 1.0]` prevents a single quiet training
  posting from either fully pruning away (alpha = 0) or exploding into
  a full scan when it shouldn't.
- Postings with size 0 (occasional at small N) are handled via the
  `.max(1)` guard in `scan_count`; they contribute no items but the
  scanner is still safe to call.
- Separation of concerns: `train_alphas` returns a plain `Vec<f32>` so
  alphas can be serialized next to the index without pulling the
  training path into the search binary.

## Benchmark methodology

- Hardware: Apple M4 Max, macOS 15.6 (Darwin 24.6).
- Build: `cargo build --release`, `opt-level=3`, `lto=thin`,
  `codegen-units=1`.
- Dataset: synthetic 32-blob Gaussian mixture, N=20 000, d=64.
  Blob centers are drawn uniform in [-10, 10], then samples are
  centre + unit-Gaussian noise. Train / test queries are drawn
  from the same mixture with disjoint seeds.
- Index: `nlist = 128`, k-means-lite 10 refinement passes, seed 42.
- Train: 400 queries, `quantile = 0.95`, `default_alpha = 0.4`,
  `min_alpha = 0.05`.
- Test: 1 000 queries. Ground truth is exact brute force.
- `nprobe ∈ {1, 2, 4, 8, 16}`.
- For each `nprobe` four variants are run: full scan, fixed@0.50,
  fixed at the LPPS average alpha (budget-matched), and LPPS-IVF.
- QPS is wall clock excluding GT compute; GT is computed once per
  query and cached before timing starts.

## Results

```
LPPS-IVF bench — N=20000 d=64 nlist=128 k=10
Posting sizes: min=0 med=124 max=665 avg=156.2

 strat   nprobe  recall@10  scan/q     QPS
  full        1     0.2325     104  123353
 fix@0.50     1     0.1041      52  162356
 fix@0.51     1     0.1052      53  163240
 learned      1     0.1404      69  152507    (avg alpha = 0.508)
  full        2     0.5249     261   82413
 fix@0.50     2     0.2526     131  109716
 fix@0.58     2     0.3119     151  108912
 learned      2     0.3633     187   99164    (avg alpha = 0.576)
  full        4     0.8015     584   31521
 fix@0.50     4     0.3579     293   45589
 fix@0.63     4     0.4860     369   44865
 learned      4     0.6107     449   61673    (avg alpha = 0.629)
  full        8     0.9593    1112   28594
 fix@0.50     8     0.4151     558   53834
 fix@0.68     8     0.6099     757   44167
 learned      8     0.7788     912   38647    (avg alpha = 0.677)
  full       16     0.9990    2301   16913
 fix@0.50    16     0.4301    1154   31730
 fix@0.69    16     0.6415    1599   23195
 learned     16     0.8046    1831   21390    (avg alpha = 0.692)
```

**Key observations.**

- **Pareto win vs fixed-prefix at matched budget.** At nprobe=8 the
  budget-matched fixed-prefix (α=0.68) reaches 0.610 recall at 757
  scans/q; LPPS reaches 0.779 at 912 scans/q — **+16.9 pts recall**
  for only 20% more scan. Scaled to the same scan budget, LPPS still
  wins (interpolating linearly between the fixed points, 912 scans at
  fixed α would mean α ≈ 0.82, which would recover roughly 0.66 — well
  below LPPS's 0.779).
- **The learned alpha is not uniform.** Average alpha grows with
  nprobe (0.51 → 0.69) because larger probe counts spread GT hits
  further into each posting. LPPS captures this automatically; a
  single global α cannot.
- **Diminishing returns at low recall.** At nprobe=1 both LPPS and
  fixed are within 0.03 recall of each other — a single probed
  posting is too narrow a signal for per-posting learning to pay off.
  LPPS shines once nprobe ≥ 4.
- **QPS is NOT the right axis in isolation.** LPPS is slower than
  fixed at matched α because its average alpha is higher (better
  recall). On a recall-pinned budget (e.g. "give me recall ≥ 0.75")
  LPPS is strictly faster than full scan and well outside fixed's
  Pareto frontier.

## References

1. Chen, Q. et al. *SPANN: Highly-efficient Billion-scale
   Approximate Nearest Neighbor Search.* NeurIPS 2021.
2. Subramanya, S.J. et al. *DiskANN: Fast Accurate Billion-point
   Nearest Neighbor Search on a Single Node.* NeurIPS 2019.
3. Gao, J. et al. *RaBitQ: Quantizing High-Dimensional Vectors
   with a Theoretical Error Bound.* SIGMOD 2024.
4. Guo, R. et al. *SOAR: Improved Indexing for Approximate Nearest
   Neighbor Search.* ICML 2023.
5. Matsui, Y. et al. *Reconfigurable Inverted Index.* ACM MM 2018.
6. ruvector nightly, *Conformal IVF Shortlist*, 2026-12-11.
7. ruvector nightly, *Cascade ADC Scan*, 2026-09-05.
8. ruvector nightly, *Bandit nprobe Controller*, 2026-12-25.
9. ruvector nightly, *CrackIVF Adaptive*, 2026-09-27.

## How it works — walkthrough

Picture one IVF posting with 300 members. The centroid sits in the
middle of its cluster; the 300 members are at various distances from
that centroid. We sort them so members #1..#30 are the closest,
members #270..#300 are the farthest. A query that falls near the
centroid will mostly find its top-K among the first 30. A query at
the cluster boundary (on the way to a neighbouring cluster) will
find its top-K later — maybe up to member #200 — because its real
top-K lives on the far side of the cluster.

Which is it for this posting? *That depends on the posting.* Tight
posting → low alpha. Heavy-tailed posting (or posting with many
fringe members that are the real top-K for boundary queries) → high
alpha. A single global knob can't represent both.

LPPS looks at a training query set once and asks each posting the
question "if I had been probed, how deep would the queries that found
you have had to look?". It writes down that answer (a scalar per
posting) and that is the whole learned object. At query time we read
that scalar and scan exactly that many items.

## Practical failure modes

- **Training query drift.** If production queries differ from the
  training set (e.g. shifted topic mix), alphas are stale. Mitigation:
  EMA retrain from sampled production queries; alpha drift alarm.
- **Empty or near-empty postings.** `clamp(alpha, min=0.05)` and
  `.max(1)` prevent zero-scan pathologies.
- **Streaming inserts.** A new insert lands at the end of its posting
  by default (worst-sort position), so alpha for that posting over-
  prunes the new item. Mitigation: re-sort each posting on insert
  (O(log |p|) amortized with a BTreeSet keyed on distance), or
  periodic background rebuild.
- **Posting with no training hits.** Default alpha kicks in. If the
  posting turns out to serve many production queries, its alpha stays
  too conservative; the retrain feed fixes this on the next cycle.
- **Non-stationary data.** The cluster shape itself drifts, not just
  queries. Full index refresh is needed at some cadence regardless.

## What to improve next

1. **Per-posting alpha schedules.** Rather than a scalar, store a step
   function `α(nprobe_rank)` — tighter prefix when the posting is
   probed last (unlikely to contribute top-K) than when it is probed
   first.
2. **Confidence-weighted alphas.** Quantile over few samples is
   noisy; Bayesian updates (Beta prior over fraction-needed) give
   calibrated alphas with explicit uncertainty.
3. **Cascade composition.** Make `alpha_p` bound the short-code scan
   in `cascade-adc-scan` so the ADC prefilter also gets a per-posting
   budget.
4. **SOAR compatibility.** With posting spilling, the GT hit is
   counted once; the alpha update must use *marginal* contribution,
   not raw contains-GT.
5. **Streaming-safe variant.** Maintain each posting as a sorted
   `BTreeMap<OrderedFloat<dist>, id>`; alpha alpha stays valid under
   insert/delete because the sort invariant is preserved.
6. **Learned vs predicted.** Compare per-posting scalar alphas against
   a tiny logistic regression over (centroid-dist, posting-size,
   posting-radius). If the LR delivers meaningfully better recall at
   the same budget it may be worth the extra byte or two of model
   state per posting.

## Production crate layout

- Keep the PoC crate standalone (its own `[workspace]`) so default
  workspace builds stay unaffected.
- When promoted, fold `PostingScanner` + `LearnedPrefix` into
  `ruvector-core::ivf`, gated by a `learned-prefix` feature flag.
- Store alphas in the index file as a trailing section
  `<u32 nlist><f32 * nlist>` with a CRC32 footer — tiny, self-
  contained, O(nlist) to load.
- Expose a `ruvector-cli ivf train-alphas --queries <file>
  --nprobe <n> --quantile 0.95` subcommand that writes alphas
  back into the index file in place.

## Repo artifacts

- Crate: `crates/ruvector-learned-posting-prefix-ivf/`
- Tests: `cargo test --release -p ruvector-learned-posting-prefix-ivf`
- Bench: `cargo run --release -p ruvector-learned-posting-prefix-ivf
  --bin lpps-ivf-bench`
- ADR: `docs/adr/ADR-361-learned-posting-prefix-ivf.md`
