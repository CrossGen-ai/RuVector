# ADR-361: Multi-pivot (LAESA-style) lower-bound reranking as a ruvector primitive

- **Status:** Proposed (research spike)
- **Date:** 2026-12-07
- **Companion research:** [docs/research/nightly/2026-12-07-multi-pivot-rerank/README.md](../research/nightly/2026-12-07-multi-pivot-rerank/README.md)
- **Crate:** `crates/ruvector-multi-pivot-rerank`

## Context

The reranking stage that follows an HNSW or IVF shortlist dominates the
tail latency of ANN queries on ruvector for moderate-to-large shortlist
sizes. Every candidate currently costs one full fp32 L2 distance against
the stored vector. We need a way to *skip* some of those computations
without touching recall.

AESA/LAESA (Vidal 1986, Micó/Oncina/Vidal 1994) offers a well-studied,
*admissible* lower bound based on the triangle inequality:
`d(q,v) ≥ maxᵢ |d(q,pᵢ) − d(v,pᵢ)|`. Pre-store `P` pivot distances per
vector (4·P bytes); compute `P` query-to-pivot distances once; skip
candidates whose bound exceeds the current top-k threshold.

Prior ruvector work in the neighbourhood: `pivot-tri-ivf` (three
*cluster-level* pivots), `ivf-ball-pruning`, `cone-pruning`,
`ivf-radius-early-terminate`. None of them is a *per-vector* pivot table.

## Decision

Ship `ruvector-multi-pivot-rerank` as a **research-spike crate** — part
of the workspace, documented, benchmarked, but not wired into the
default rerank pipeline.

Rationale: in the benchmark suite shipped with the crate
(50k GMM vectors, shortlist=1024, k=10, three dimensionalities, three
pivot selectors), the LAESA bound is admissible (recall@10 = 1.000)
across 90 configurations, but **every single cell is slower than the
no-pruning fp32 L2 baseline** (speedups 0.10–0.75×). The per-vector
`max over P` overhead is a fixed cost that the auto-vectorised fp32 L2
baseline is too fast to make worthwhile, and distance concentration
(Beyer '99) crushes the pruning rate at `dim ≥ 32`.

## Consequences

### Positive

- The primitive is ready to use the moment ruvector's rerank stage
  swaps in an expensive distance (Hamming on long packed bitstrings,
  DTW, edit distance, mmap-backed cold-store fetch). LAESA's break-even
  threshold is `P/D` × (LB cost / baseline cost), and it inverts
  cleanly when the baseline is expensive.
- The crate is trait-based (`PivotSelector`) so farthest-first,
  max-variance, and future learned selectors slot in without changing
  the query path.
- Admissibility is an acceptance test in the crate's unit tests —
  regressions in the LB code are caught immediately.
- 371-line library, 232-line benchmark, `#![forbid(unsafe_code)]`,
  zero runtime dependencies. Low maintenance.

### Negative

- Carries dead weight in the workspace build graph until a consumer
  adopts it. Mitigation: no other crate depends on it, so its build
  cost is `cargo build -p ruvector-multi-pivot-rerank` only when
  explicitly selected.
- Risk that the next engineer sees "LAESA" and expects speedup on
  default reranking. Mitigation: the README's §7 "Practical failure
  modes" and this ADR state the regime plainly.

### Neutral

- Memory overhead if adopted: `4·P·n` bytes. For n=1M, P=8: 32 MiB.
  Not a deployment blocker.

## Alternatives considered

1. **Skip the primitive entirely.** Tempting given the current speedup
   profile, but we give up a cheap, admissible LB for the day ruvector
   adds a non-L2 distance. Deemed shortsighted.
2. **Adaptive LAESA (activate only after τ tightens).** Would recover
   the dim=8 regime's cycles but not change the ordering versus the
   baseline — the overhead model is dominated by SIMD ratio, not by
   τ's trajectory. Captured in the research doc §10 as future work.
3. **PQ-compressed pivot tables.** Trades admissibility for 8× memory
   shrink. Interesting for mmap-backed stores, but it sacrifices the
   primary property we wanted (exact top-k). Captured as future work.
4. **Per-cluster pivots (as in `pivot-tri-ivf`).** Already exists in
   the repo; complements rather than competes with per-vector LAESA.

## Acceptance criteria

- [x] `cargo build --release -p ruvector-multi-pivot-rerank` succeeds.
- [x] `cargo test --release -p ruvector-multi-pivot-rerank` passes
      (5 tests, including admissibility of the LB).
- [x] `cargo bench -p ruvector-multi-pivot-rerank` prints a 90-cell
      Markdown table with recall@10 = 1.000 everywhere and real
      median latencies.
- [x] Research document under `docs/research/nightly/` lists SOTA,
      design, honest failure modes, and a concrete next step.

## Follow-ups

Tracked as future work, not required to close this ADR:

1. Hamming-distance backend (crate feature + `Distance` trait).
2. Adaptive activation after τ stabilises.
3. PQ-compressed pivot table (relaxes admissibility but 8× memory).
4. Multi-query SIMD pivot pass.
5. Learned pivot selection.
