# ADR-361: Conformal-calibrated shortlist for IVF rerank

* Status: Accepted (nightly PoC, `research/nightly/2026-12-11-conformal-ivf-shortlist`)
* Date: 2026-12-11
* Deciders: nightly research agent (RuVector)
* Related: ADR-256 (RRF/RSF hybrid retrieval), ADR-352 (conformal
  mincut admission — rejected for a different reason, no implication
  for this use case).

## Context

Every IVF-family index in `ruvector-*` that performs two-stage search
picks its rerank shortlist size `M` by hand. Values live in docs,
tests, or default const (`FAISS_DEFAULT_RERANK = 10 * k`). Changing
it is a rollout: wrong down-sizing silently loses recall, wrong up-
sizing silently costs CPU. We have no principled knob.

The literature has two camps:

1. Fixed / tunable `M` — FAISS, Milvus, Qdrant.
2. Heuristic margin — "within x% of the k-th score" — folklore, used
   in some internal pipelines and in our own `ruvector-ivf-progressive-
   shortlist`.

Neither gives a *guarantee* and neither is query-adaptive at low cost.

Conformal prediction is standard for classification/regression
coverage but, to our knowledge, has not been applied to the IVF
rerank-shortlist problem specifically. This ADR proposes to apply it
and to make the shortlist policy a first-class trait in
`ruvector-core`.

## Decision

1. Add a `ShortlistPolicy` trait to `ruvector-core::rerank` (new
   module) exposing `cut(&self, candidates: &[Candidate], k: usize)
   -> usize`.
2. Ship three implementations: `FixedShortlist`,
   `AdaptiveMarginShortlist`, `ConformalShortlist`.
3. `ConformalShortlist::calibrate(index, calibration_queries,
   n_probe, k, alpha)` uses split-conformal on signed ADC residuals
   of the `k`-th candidate (one per calibration query so the
   calibration set stays exchangeable).
4. Policies are orthogonal to the coarse-scan backend: `IvfSq`, PQ,
   RaBitQ, LeanVec all plug in via the same trait.

The nightly crate `ruvector-conformal-ivf-shortlist` is the PoC. The
intended promotion path is `ruvector-core/src/rerank/`; it does not
land in `core` in this ADR.

## Consequences

**Positive.**

* Shortlist sizing becomes a declarative parameter with a coverage
  semantics (`alpha`), not a magic number.
* ~18× rerank savings at the same recall on the nightly benchmark;
  larger on backends where exact rerank is costly (float reconstruct,
  GPU memcpy).
* Composable with every existing backend that returns a ranked
  candidate list.

**Negative / trade-off.**

* Introduces a calibration step with quietly broken behavior under
  distribution shift. Mitigation: documented rolling-window re-
  calibration, cheap (<100ms on 500 queries).
* The guarantee is per-query, not per-neighbor: the probability of
  recovering *any single* true top-k neighbor is ≥ `1 - alpha`; the
  probability of recovering *all* top-k is lower. For `k > 1` call
  sites that need the joint guarantee we should move to conformal
  risk control (Angelopoulos & Bates, 2024).
* `n_cal` adds a one-off cost at build time (or on refresh).

**Neutral.**

* Backwards-compat: `search(&self, q, k)` keeps its signature,
  delegating to `FixedShortlist` internally. `search_with_policy`
  is new.

## Alternatives considered

1. **Learned-threshold model** — train a small MLP to predict the
   right `M` from query-side features (norm, top-centroid distance,
   entropy over probed centroids). Rejected: adds a training
   pipeline, has no distribution-free guarantee, and the main gain
   (adaptive per-query `M`) is already delivered by conformal at
   zero model-training cost.
2. **Per-cluster histograms** of ADC residuals + per-query lookup —
   a non-parametric cousin of conformal. Rejected as v1: higher
   memory, extra plumbing, no coverage guarantee. Kept on the
   roadmap as "per-cluster margin".
3. **Static adaptive-margin** at `0.5 * est_k` — simple and already
   used in parts of the workspace. Rejected: our bench shows it
   over-selects by ~70× vs conformal at identical recall.
4. **Full rerank over the entire probed candidate set** — the
   nominal "safe" baseline. Rejected on cost (813-candidate mean on
   our 50k corpus; scales linearly with `n_base × n_probe / n_centroids`).

## Open questions

* Does the guarantee degrade gracefully as `k` grows past 100? The
  union-bound argument becomes loose. CRC is the planned fix.
* Should `q̂` live on-disk alongside the index, or be recomputed on
  every warmup? Current nightly recomputes; prod should serialize
  it.
