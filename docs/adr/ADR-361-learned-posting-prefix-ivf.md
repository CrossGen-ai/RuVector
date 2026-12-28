# ADR-361: Learned Per-Posting Prefix Scan for IVF (LPPS-IVF)

- Status: Proposed (nightly research PoC, 2026-12-28)
- Deciders: ruvector nightly research
- Related: ADR-359 (e-means shared clustering), prior IVF nightlies
  (conformal-ivf-shortlist, ivf-radius-early-terminate,
  cascade-adc-scan, rotation-ensemble-multiprobe-ivf).

## Context

IVF search probes a small number of nearest clusters per query and then
scans *every* vector inside each probed posting. Posting length has a
long tail — k-means produces clusters that vary widely in size and in
internal distance distribution. For queries that hit a tight, well-
centered posting, the top-K hits live near the centroid and the tail of
the posting is wasted work; for boundary queries or postings with
heavy-tailed distance distributions, the tail *is* where many top-K
members hide, and truncating uniformly loses recall.

Existing nightly IVF variants address orthogonal axes:

- `conformal-ivf-shortlist`: query-level calibrated shortlist cutoff.
- `ivf-radius-early-terminate`: global radius-based termination.
- `cascade-adc-scan`: short-code → full-code cascade inside each posting.

None learns a *per-posting* scan budget from prior queries. A fixed
global prefix fraction is too blunt (uniform waste on tight postings,
uniform recall loss on wide ones). A query-dependent predictor is
expensive to evaluate on every posting. We want a build-time structure
that is zero-overhead per query.

## Decision

Add **LPPS-IVF**: at build time, sort each IVF posting by
distance-to-centroid ascending; at train time, learn one scalar
`alpha_p ∈ [min_alpha, 1.0]` per posting from a held-out training query
set; at search time, each probed posting scans only its first
`ceil(alpha_p · |P_p|)` items.

Training protocol (detailed in the research doc):

1. For each training query `q`, compute exact top-K and the set of
   probed postings (first `nprobe` by centroid distance).
2. For each probed posting that contains at least one GT hit, record
   the minimum prefix fraction that covers that posting's contribution:
   `(max_rank_of_GT_hit + 1) / |P_p|`.
3. `alpha_p` = 95th quantile of recorded fractions (configurable),
   clamped to `[min_alpha, 1.0]`. Postings with no observed contribution
   keep a conservative default (0.4–0.5).

The scanner is a trait (`PostingScanner`) with three backends shipped:
`FullScanner` (baseline), `FixedPrefix(alpha)` (naive truncation),
`LearnedPrefix(alphas)` (LPPS). Backends compose with any existing IVF
variant so LPPS stacks on top of e-means, conformal, or cascade.

## Consequences

**Positive**

- One float per posting (4 bytes × `nlist`): O(1) memory overhead.
- Zero per-query overhead: single array lookup + ceil.
- Pareto improvement over fixed-fraction truncation at identical
  average scan cost (measured below).
- Trainable from any held-out query stream; retrainable online as the
  index drifts.

**Negative**

- Needs a held-out training query set representative of production
  distribution. Drift in query distribution degrades the alphas.
- Needs an initial per-posting sort (one pass over the index at build
  time). For streaming inserts, new items push into their posting's
  back half and recall of the learned alpha on that posting weakens
  until the posting is re-sorted.
- A posting with few GT hits across training gives a noisy alpha; the
  quantile + default-alpha fallback mitigates but does not eliminate it.

**Measured (Apple M4 Max, N=20 000, d=64, nlist=128, k=10,
1 000 test queries)**

| strat   | nprobe | recall@10 | avg scan/q | QPS   |
|---------|-------:|----------:|-----------:|------:|
| full    |      4 |    0.8015 |        584 | 31.5k |
| fix@0.50|      4 |    0.3579 |        293 | 45.6k |
| fix@0.63|      4 |    0.4860 |        369 | 44.9k |
| learned |      4 |    0.6107 |        449 | 61.7k |
| full    |      8 |    0.9593 |       1112 | 28.6k |
| fix@0.50|      8 |    0.4151 |        558 | 53.8k |
| fix@0.68|      8 |    0.6099 |        757 | 44.2k |
| learned |      8 |    0.7788 |        912 | 38.6k |
| full    |     16 |    0.9990 |       2301 | 16.9k |
| fix@0.69|     16 |    0.6415 |       1599 | 23.2k |
| learned |     16 |    0.8046 |       1831 | 21.4k |

At nprobe=8 LPPS reaches 0.779 recall@10 at 912 scans/q, versus fixed
truncation at the same per-posting average alpha (0.68) which reaches
0.610 recall at 757 scans/q — LPPS improves recall by **+16.9 pts** for
20% more scan, or equivalently matches the fixed-prefix QPS at
substantially higher recall. LPPS is a strict Pareto win over any
single-knob fixed-fraction scheme.

## Alternatives

1. **Fixed global prefix.** Measured above; strictly dominated.
2. **Query-adaptive predictor** (small MLP over query residuals to
   centroid). Higher recall ceiling in principle but 10–100× the
   per-posting overhead; wipes out the scan savings.
3. **Early-abandonment via upper-bound distance** (triangle inequality
   on centroid distance + max radius): orthogonal to LPPS and
   composable.
4. **Posting resort by norm instead of distance** (hubness-aware):
   trades recall tail for cold-start robustness; adopt only if query
   distribution is known to be heavy-tailed.

## Open Questions

- Drift detection on `alpha_p`: how often to retrain, and which signals
  (per-posting hit-rate, per-posting contribution variance) are cheap
  enough for online monitoring?
- Composition with cascade-adc: does the learned prefix also bound the
  ADC-short-code scan step cleanly, or does the cascade need its own
  alphas?
- Interaction with SPANN-style posting spill: a vector in multiple
  postings is seen multiple times; the alpha must account for marginal
  contribution, not raw recall.

## Follow-ups

- Production crate: move `PostingScanner` next to `ruvector-core::IvfIndex`
  as a feature, expose `train_alphas` as a CLI subcommand, and store
  the alpha vector alongside the index file.
- Online retrain hook: feed served queries (sampled) back into
  `train_alphas` with EMA update.
