# ADR-361 — Thompson-Sampled Per-Query `nprobe` for IVF

## Status

Proposed (research PoC; graduation to `ruvector-ivf-pq` is a follow-on
ADR once the policy is validated on SIFT1M and GIST).

## Context

ruvector's IVF-family indexes (`ruvector-ivf-pq`,
`ruvector-bet4-ivf-bench`, `cuckoo-filter-ivf`,
`per-cluster-sq-ivf`, and the edge variants) all take a single
`nprobe` knob. Operators tune it once, for the worst-case query, and
pay the worst-case cost on every query. Measured on a 10 k-vector
Gaussian mixture at `k = 10`:

* `nprobe = 16` → recall 0.936 at 16 probes
* `nprobe = 32` → recall 0.992 at 32 probes
* clairvoyant lower bound at the same recall target → **14.2** probes

A static knob cannot close the 14→32 gap because the right answer is
query-specific. Prior adaptive-probe work (AdaptNN SIGMOD 2020,
Auncel VLDB 2023) relies on offline-trained regressors, which require
a labelled training pass and re-training when the dataset or query
mix drifts.

## Decision

Introduce a **Thompson-sampling contextual bandit** as an optional
probing policy for IVF, implemented as a standalone research PoC
first (`crates/bandit-nprobe-ivf/`) and, after validation, promoted
behind a `Probing` trait in `ruvector-ivf-pq` and its downstream
consumers.

Key design choices in the PoC:

1. **Context = coarse bucket of `(d₂ − d₁) / d₁`.** The IVF probe step
   already materialises centroid distances; we spend nothing extra to
   compute the context.
2. **Arms = a fixed ladder** (default `[4, 8, 16, 32, 64]`). An
   `ArmLadder` parameter lets callers widen or shift the ladder per
   workload.
3. **Reward = cost-aware Bernoulli.** When a chosen arm meets the
   target recall, its reward is `1 − λ · normalised_cost`; otherwise
   0. A Bernoulli trick converts the continuous reward into a 0/1
   update so Beta posteriors stay valid (Agrawal & Goyal 2012). λ is
   the single tuning knob exposed to operators.
4. **No training step.** Posteriors update online as queries arrive.
5. **No dependency on ground truth in production.** The reward signal
   is produced by one of three proxies (shadow re-ranker, elbow
   detector, or periodic audit at the max arm); the research PoC
   uses a brute-force oracle to isolate policy behaviour.

## Consequences

**Positive**

* Query latency is paid in proportion to query difficulty.
* No offline training pipeline, no training-data drift.
* The policy state is tiny (`O(B · |A|)` floats; ~160 bytes at
  default settings) and composes with any IVF variant that returns
  centroid distances.
* λ gives operators a dial along the recall/cost Pareto frontier
  without changing code.

**Negative / risks**

* Cold-start cost: ~5 · |A| exploratory queries per bucket (~100 at
  defaults). Mitigated by shipping warmed posteriors with the index
  snapshot.
* Reward-proxy bias: production rewards come from proxies, not
  truth. Mitigated by a periodic audit (~1 % of queries at max arm).
* Drift: Beta posteriors become overconfident over time. The
  implementation applies a configurable exponential decay (default
  0.999 per query) to both α and β.
* Debuggability: a per-query latency now has two sources of variance
  (query + policy draw). We ship per-bucket per-arm counters as
  telemetry.

## Alternatives considered

1. **Static `nprobe` autoset** (today's state, FAISS-style). Simple,
   but leaves 50–100 % compute on the table on easy queries.
2. **Offline-trained regressor (AdaptNN).** Lower per-query overhead
   but requires labelled training data and re-training on drift.
3. **LinUCB with hand-crafted features.** Expected to tighten the
   frontier by another 5 %, but higher per-query cost (matrix-vector
   math per arm). Worth revisiting as a follow-on after Thompson is
   deployed and telemetry is flowing.
4. **Oracle-min offline fit.** Perfect for benchmarking but not a
   deployable policy.
5. **Early-termination on realised scores (Auncel).** Orthogonal; it
   decides when to stop *within* an arm. Can be composed with the
   bandit's choice of the arm itself.

## Follow-ups

* Benchmark on SIFT1M and GIST1M; verify Pareto improvement holds at
  million-scale.
* Compose with `ruvector-rabitq` and `per-cluster-sq-ivf` (ADR-359
  `e-means`).
* Promote to `ruvector-ivf-pq` with a `Probing` trait; keep
  `Fixed(usize)` as the default to avoid behavioural change for
  existing callers.
