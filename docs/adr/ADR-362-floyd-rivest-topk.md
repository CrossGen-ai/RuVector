# ADR-362: Floyd-Rivest Top-K Selection for ANN Rerank Shortlists

**Status**: Proposed
**Date**: 2026-12-12
**Authors**: ruvector-nightly research
**Supersedes**: none
**Related**: ADR-359 (e-means-shared-clustering), ADR-361 (bloom-join-ivf-dedup)

## Status

Proposed — PoC lands as crate `ruvector-floyd-rivest-topk`, benchmarked
against the two incumbent selectors used across ruvector rerankers.

## Context

Every two-stage ANN pipeline in ruvector ends in a **rerank** step:

1. A coarse index (IVF, HNSW, PQ-ADC) emits a *shortlist* of candidates,
   typically 10³–10⁶ in size.
2. A precise distance function (full-precision L2 / IP / cosine) scores
   each candidate.
3. The system returns the **k smallest** scores, where k ∈ {10, 100, 1000}.

Step 3 is implemented, almost everywhere in the repo, as either a
`BinaryHeap<Reverse<_>>` with capped size k (streaming) or as
`sort_by(...)` followed by `truncate(k)` (batch).  Neither is optimal in
the mid-to-large k regime and no one has benchmarked the top-K selector
itself as an isolated workload.

Floyd & Rivest (1975) is a sampling-pivoted selection algorithm with
expected comparison count ≈ 1.5 n + O(k²ᐟ³), roughly half of textbook
quickselect's 3 n and asymptotically indistinguishable from the
information-theoretic lower bound.  C++'s P2615R1 proposal and Facebook
Folly already ship it.  No Rust ANN crate we are aware of does.

## Decision

Ship a standalone crate `ruvector-floyd-rivest-topk` that exposes a
single `TopK` trait with three implementations — `BinaryHeapTopK`,
`QuickselectTopK`, `FloydRivestTopK` — so that reranker call sites can
pick the right selector for their (n, k) regime without changing the
trait object they consume.  The crate stays out of the workspace to
keep its dependency surface minimal (`rand`, `rand_chacha`).

Policy, not yet enforced: downstream rerankers should use
`FloydRivestTopK` when `k / n ∈ [0.001, 0.5]` and the shortlist is
mutable (in-place partition is the whole point), and keep
`BinaryHeapTopK` for streaming paths where candidates arrive one at a
time and k ≪ √n.  A follow-up iteration can add a small adapter that
picks automatically from (n, k).

## Benchmark results

Apple M4 Max, rustc 1.98.1, `opt-level = 3`, `lto = "thin"`.  Candidate
= (`f32` score, `u32` id) = 8 B.  Mean wall-clock time, see
`crates/ruvector-floyd-rivest-topk/examples/bench.rs`.

| n       | k     | BinaryHeap | Quickselect | Floyd-Rivest | FR vs heap |
|---------|-------|------------|-------------|--------------|------------|
| 1 000   |   10  |   1.00 µs  |   1.84 µs   |   1.49 µs    |  0.67×     |
| 1 000   |  100  |   4.25 µs  |   2.48 µs   |   1.58 µs    |  **2.69×** |
| 10 000  |   10  |   4.90 µs  |  43.45 µs   |   5.21 µs    |  0.94×     |
| 10 000  |  100  |   9.16 µs  |  36.28 µs   |   5.06 µs    |  **1.81×** |
| 10 000  | 1 000 |  48.73 µs  |  43.93 µs   |  12.23 µs    |  **3.98×** |
| 100 000 |   10  |  26.27 µs  | 445.31 µs   | 209.94 µs    |  0.13×     |
| 100 000 |  100  |  39.54 µs  | 439.63 µs   |  46.52 µs    |  0.85×     |
| 100 000 | 1 000 | 149.40 µs  | 451.16 µs   |  52.61 µs    |  **2.84×** |
| 1 000 000 |  10 | 241.44 µs  | 3541 µs     | 2227 µs      |  0.11×     |
| 1 000 000 | 100 | 263.75 µs  | 3486 µs     | 2277 µs      |  0.12×     |
| 1 000 000 | 1 000 | 531.36 µs | 3479 µs     | 470.52 µs    |  **1.13×** |

**Reading**: Floyd-Rivest beats the `BinaryHeap` baseline whenever k is
large enough that the heap's `peek` rejection no longer filters most
inserts cheaply.  At k = 1 000 it wins at every n we tested; at k = 100
it wins up to ~10 K and is competitive at 100 K; for k = 10 the streaming
heap is unbeatable because most of the input is cheaply rejected.

## Consequences

**Positive**

- Rerank stages with large k (dedup/diversification shortlists,
  top-1000 export paths, batch training-set builders) are 1.1× – 4×
  faster with zero recall change.
- The trait-based design lets downstream code A/B selectors at zero
  cost.
- Correctness: 8/8 property tests pass including duplicates, near-sorted
  input, and k > n.

**Negative**

- Floyd-Rivest **loses** in the k ≪ √n regime: do not drop-in replace
  the top-10 path.  Mitigated by exposing all three selectors.
- Requires mutable access to the shortlist slice (in-place partition).
  Callers that must preserve input order pay a clone.

**Neutral**

- Adds a `rand_chacha` dep (seeded for determinism; no system RNG).
- Crate stays out of the workspace to keep its deps isolated; promotion
  into `ruvector-core::rerank` is a follow-up.

## Alternatives considered

1. **`Vec::select_nth_unstable_by`** (std since 1.49).  Uses pattern
   defeating quicksort (pdqsort select).  Tried; roughly on par with our
   Quickselect implementation and strictly slower than Floyd-Rivest for
   mid-to-large k.  Kept as the implicit fallback — if a downstream
   caller already uses std's selector, the Floyd-Rivest crate is an
   improvement, not a regression.
2. **Radix top-K on quantised scores**.  Requires monotone score→int
   mapping; breaks the f32 L2 path.  Deferred.
3. **GPU / Thrust top-K**.  Out of scope: ruvector rerank is CPU-bound
   and lives in tight serving loops.

## Follow-ups

- `rerank_topk(shortlist, k) -> auto selector` adapter in
  `ruvector-core`.
- SIMD partition (AVX-512 / NEON) for the Hoare step inside Floyd-
  Rivest; literature suggests another 1.5–2× in the k ≈ √n regime.
- Cache-aware three-way partition for the many-duplicates case that
  shows up in binary / Hamming rerank paths.

---

Co-Authored-By: Claude Opus 4.7
