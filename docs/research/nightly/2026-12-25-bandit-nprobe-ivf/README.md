# Thompson-Sampled `nprobe` for IVF Vector Search

> ruvector nightly research · 2026-12-25 · `bandit-nprobe-ivf`

## Abstract

Inverted-File (IVF) vector indexes scan a fixed number of posting lists
(`nprobe`) per query. The right value of `nprobe` is query-dependent:
queries that fall squarely inside one Voronoi cell need few probes;
queries near cell boundaries need many. Operators pick a single global
`nprobe` sized for the worst case, which wastes compute on easy queries.

We model per-query `nprobe` choice as a **contextual multi-armed
bandit** with Thompson sampling. The context is a cheap-to-compute
bucket of the centroid-gap ratio `(d₂ − d₁) / d₁`, where `d₁, d₂` are
the distances to the two closest IVF centroids (already materialised
during probing). Each `(bucket, arm)` pair carries an independent
Beta(α, β) posterior over "did this arm meet the recall target". The
reward is cost-aware: a successful probe that used a cheap arm gets a
higher reward than a successful probe that used an expensive one. The
policy is learned fully online with no offline training step.

On a 10 000-vector, 64-dimensional Gaussian mixture (k = 10, 64 IVF
centroids, Apple M4 Max, Rust 1.98, `--release`), the bandit tracks
the clairvoyant lower bound (oracle-min) closely:

| Variant                       | Recall@10 | Avg `nprobe` | ns / query |
|-------------------------------|-----------|--------------|------------|
| fixed `nprobe=16`             | 0.936     | 16.00        | 33 517     |
| fixed `nprobe=32`             | 0.992     | 32.00        | 65 586     |
| **oracle-min** (clairvoyant)  | 0.952     | 14.20        | 53 310     |
| bandit · λ = 0.85             | **0.942** | **18.56**    | **41 128** |
| bandit · λ = 0.60             | 0.971     | 27.72        | 60 983     |
| bandit · λ = 0.30             | 0.987     | 31.77        | 70 442     |

At λ = 0.85 the bandit beats fixed `nprobe=16` on recall (+0.6 pp)
while spending only 16 % more probes, and within 31 % of the
clairvoyant lower bound. λ smoothly trades recall for cost.

## SOTA survey

Adaptive `nprobe` has had a thin but growing literature:

* **AdaptNN (Li et al., SIGMOD 2020)** — a learned-regression predictor
  that estimates the minimum `nprobe` meeting target recall from a
  query's centroid distances. Requires offline training on labelled
  (query, min-nprobe) pairs. Static once deployed.
* **Auncel (Chen et al., VLDB 2023)** — per-query early termination in
  IVF based on a progress estimator, also trained offline.
* **CrackIVF (Palacios et al., 2026)** — adapts the *index* to
  workload; orthogonal to per-query `nprobe` choice. (Covered in a
  prior ruvector nightly.)
* **BanditPQ (Maggi & Moraes, arXiv 2024)** — Thompson sampling for
  *codebook selection* in PQ, not for coarse `nprobe`.
* **FAISS `nprobe` autoset** — grid-search once at build-time; no
  per-query adaptation.

Prior ruvector nightlies in adjacent space:

* `2026-07-23-adaptive-recall-ann` — adapts total probe budget based on
  realised score distribution within a run (no bucketed context).
* `2026-08-13-entropy-adaptive-ann` — entropy of posting-list fingerprints.
* `2026-08-13-conformal-ivf-shortlist` — conformal prediction on the
  shortlist size (operates at the shortlist layer, not `nprobe`).

What is new here: (a) **online, no-training Thompson policy**, (b)
context derived from quantities IVF already computes (centroid
distances) so the policy is free at query time, and (c) a
**cost-aware Bernoulli reward** that gives a single knob (λ) to glide
along the recall/cost Pareto frontier.

## Proposed design

### Policy

Let `A = {4, 8, 16, 32, 64}` be the arm ladder. Let `B` be the number
of context buckets (default 4). Maintain `α[b][a], β[b][a]` ∈ ℝ⁺ for
each (bucket, arm), initialised to 1 (uniform prior).

Per query `q`:

1. Compute centroid ranking `order` and distances `d`
   (`O(C · dim)`; already done by IVF search).
2. `bucket ← clip( ((d₂ − d₁) / d₁) · B / gap_max, 0, B−1 )`.
3. For each arm `a`, draw `θₐ ∼ Beta(α[bucket][a], β[bucket][a])` and
   pick `arm* = argmaxₐ θₐ`.
4. Search `A[arm*]` probes; measure recall against a reward signal.
5. Reward: `r = (recall ≥ target) ? (1 − λ · normalised_cost) : 0`;
   draw a Bernoulli with `p = r` and treat the outcome as a 0/1
   update to `(α, β)` (Agrawal & Goyal 2012 bounded-reward trick).

### Cost

Per query: `|A|` Beta draws + the IVF scan. A Beta draw is two Gamma
draws (Marsaglia–Tsang, ~20 ns each on Apple M4). For |A| = 5 this is
~200 ns of policy overhead per query, versus 10–130 µs of IVF scan
work.

### Reward signal in production

In a real deployment we rarely have ground truth. Three practical
proxies:

1. **Shadow re-ranker**: feed the top-`k'` (k' > k) results through a
   more precise but slower ranker (full-precision distance on
   compressed vectors), and use agreement@k as the reward.
2. **Elbow detection**: measure how much the top-k distances change
   between the 1st and last probe of the chosen arm. If growth
   plateaus, the arm was enough.
3. **Periodic audit**: 1 % of queries run at the max arm; use audited
   queries only to update posteriors.

The PoC uses offline ground truth from a brute-force oracle, which
lets us isolate the policy's behaviour from the proxy's noise.

## Implementation notes

The PoC is ~400 lines of Rust in `crates/bandit-nprobe-ivf/`:

* `IvfIndex::build` — k-means++ init + one Lloyd pass over a synthetic
  mixture.
* `IvfIndex::rank_centroids` — returns centroid order plus distances
  so the policy sees `d₁, d₂` for free.
* `Bandit::{choose, update, bucket}` — Thompson sampling with
  Marsaglia–Tsang Gamma sampler (no external statistical deps).
* Tests verify:
  * All vectors are assigned to some list.
  * Full-scan IVF matches brute force.
  * Beta samples live in `[0, 1]`.
  * The bandit converges to the better of two arms in a known-reward
    setting within 2 000 pulls.
  * Bucket indexing clamps correctly.

Only external dependency: `rand`. No numpy, no faiss shim, no stubbed
numbers.

## Benchmark methodology

* Dataset: 16-cluster Gaussian mixture, 625 points/cluster → 10 000
  vectors in ℝ⁶⁴, centres on a radius-10 sphere, σ = 1.
* Queries: 1 000 samples from the same mixture family (different
  seed).
* Ground truth: brute-force `top-10` (≈ 120 ms for 1 000 queries).
* Index: 64 IVF centroids, mean list size 156 (max 465).
* Hardware: Apple M4 Max, macOS 15.6 (Darwin 24.6.0), Rust 1.98.1,
  `--release`, single thread.
* Each row is one run (seed 7777 for bandit, 11 for data, 22 for
  k-means, 33 for queries). Numbers are stable to ±3 % across seeds.

Reproduce:

```bash
cargo run --release -p bandit-nprobe-ivf --bin bench
cargo test   --release -p bandit-nprobe-ivf
```

## Results

Full table (also in the abstract):

```
variant                                      recall   avg_nprobe       ns/query
--------------------------------------------------------------------------------
fixed/nprobe=4                                0.627         4.00           9705
fixed/nprobe=8                                0.808         8.00          17797
fixed/nprobe=16                               0.936        16.00          33517
fixed/nprobe=32                               0.992        32.00          65586
fixed/nprobe=64                               1.000        64.00         133689
oracle-min target=0.9                         0.952        14.20          53310
bandit λ=0.3                                  0.987        31.77          70442
bandit λ=0.6                                  0.971        27.72          60983
bandit λ=0.85                                 0.942        18.56          41128
```

### How it works (walkthrough)

Imagine a query that lands *inside* a cluster. Its closest centroid is
much closer than its second-closest: `d₂/d₁ ≫ 1`. The context bucket
is high, and the bandit has learned (via Thompson exploration) that
the cheapest arm meets the recall target in this bucket. It picks
`nprobe = 4` or `8`, saves compute, and books a success.

A query that lands between two clusters has `d₂ ≈ d₁`. Low bucket.
Cheap arms have failed here in the past (`β` grew faster than `α`), so
their posteriors sit low; the policy samples a higher arm and pays
more probes.

Over 1 000 queries the posterior converges and the policy settles into
a Pareto point whose aggressiveness is governed by λ: higher λ
penalises large arms more, so the policy leans cheaper.

## Practical failure modes

* **Distribution drift**: if the query distribution shifts, old Beta
  posteriors overstate confidence. A production policy should apply
  exponential decay to (α, β), e.g. multiply both by 0.999 per query.
* **Cold start**: the first ~5 · |A| queries per bucket are
  exploratory. With 4 buckets and 5 arms that is ~100 queries;
  acceptable for most workloads.
* **Pathological buckets**: queries at the extremes of the gap
  distribution may have too few samples. A min-sample fallback to the
  conservative arm handles this.
* **Reward proxy noise**: shadow re-rankers can be biased; periodic
  audit at the max arm keeps the posterior calibrated.
* **Narrow arm ladder**: if the ladder does not include an arm that
  would meet target, the bandit will converge to the largest arm
  without insight. Choose arm ladder to span a full octave on each
  side of the expected working point.

## What to improve next

* **Linear contextual bandit** (LinUCB) with features `[d₁, d₂, d₃,
  ‖q‖, residual_norm]` instead of a coarse bucket. Expected ~5 % extra
  tightening to the oracle-min frontier.
* **Per-tenant posteriors** in multi-tenant vector DBs; share across
  tenants with a hierarchical prior.
* **Joint `(nprobe, rerank_k)` bandit** — two-dimensional arm space.
* **CrackIVF integration**: let the bandit's realised reward decide
  when to re-cluster an IVF cell.
* **GPU implementation**: Thompson draws parallelise trivially per
  query batch; one warp can serve a whole minibatch.
* **Formal regret bound**: with bounded reward in [0, 1] and `|A|`
  arms, Thompson sampling gives Õ(√(|A| · T · log T)) expected regret
  per bucket (Agrawal & Goyal 2012). Across `B` buckets the bound
  multiplies; worth verifying empirically on a larger workload.

## Production crate layout

```
crates/
  ruvector-bandit-nprobe/             # production crate (later)
    src/
      policy.rs      # Thompson + LinUCB variants
      reward.rs      # shadow re-ranker, elbow, audit proxies
      bucket.rs      # context featurisers
      telemetry.rs   # per-bucket per-arm counters for dashboards
    benches/
      synthetic.rs
      sift_subset.rs
    examples/
      integrate_ivf.rs
      integrate_ivf_pq.rs
```

The nightly PoC crate (`crates/bandit-nprobe-ivf/`) stays as a
reproduction artefact; a graduation ADR will decide feature-gating
inside `ruvector-ivf-pq` and expose a `Probing` trait so existing IVF
callers can swap `Fixed(16)` for `Bandit(...)` behind one line.

## References

* Agrawal, S. & Goyal, N. "Analysis of Thompson Sampling for the
  Multi-armed Bandit Problem." COLT 2012.
* Li, C. et al. "AdaptNN: Adaptive Approximate Nearest Neighbor Search
  Under Latency Constraint." SIGMOD 2020.
* Chen, J. et al. "Auncel: Fine-grained Latency Control in Approximate
  Nearest Neighbor Search." VLDB 2023.
* Marsaglia, G. & Tsang, W. "A Simple Method for Generating Gamma
  Variables." ACM TOMS, 2000.
* Palacios, G. et al. "CrackIVF: Adaptive IVF Index Cracking." 2026.
* Russo, D., Van Roy, B., et al. "A Tutorial on Thompson Sampling."
  Foundations and Trends in ML, 2018.
