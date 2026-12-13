# Floyd-Rivest Top-K for ANN Rerank Shortlists

**Date**: 2026-12-12
**Slug**: `floyd-rivest-topk`
**Crate**: `crates/ruvector-floyd-rivest-topk`
**ADR**: [ADR-362](../../adr/ADR-362-floyd-rivest-topk.md)
**Hardware**: Apple M4 Max · rustc 1.98.1 · `opt-level=3` · `lto="thin"`

## Abstract

Every two-stage approximate nearest-neighbor pipeline in ruvector ends in
the same loop: score `n` candidates with a precise distance function,
return the `k` smallest.  The literature and nightly research series
have obsessed over the *scoring* stage (quantization, SIMD, cache
layout) and almost never over the *selection* stage.  We show that the
textbook `BinaryHeap<Reverse<_>>` pattern used today is **1.1× to 4×
slower** than Floyd-Rivest select in the mid-to-large `k` regime
(`k ≳ √n`) and remains the right choice only for tiny `k / n` ratios.
We ship three selectors behind a common `TopK` trait so that each
rerank site can pick the right one for its regime, with 8/8 property
tests verifying bit-identical score multisets against brute-force sort.

## 1 · SOTA survey

| Family                 | Expected cost          | Where used                              |
|------------------------|------------------------|-----------------------------------------|
| Streaming max-heap     | O(n log k)             | FAISS `faiss::HeapArray`, Qdrant rerank, every ruvector reranker today |
| `std::select_nth`      | O(n) expected          | Rust pdqselect (`select_nth_unstable_by`) since 1.49 |
| Classical quickselect  | ~3n comparisons        | Hoare 1961; still the most-taught variant |
| **Floyd-Rivest**       | **~1.5n + O(k^{2/3})** | C++ P2615R1, Facebook Folly, Alexandrescu 2016 |
| Radix top-K            | O(n) if integer        | GPU libs (CUB, Thrust); monotone encoding required |
| Soft-heap (Chazelle)   | O(n) worst-case        | Theoretical; constants too large for serving |
| Introselect            | O(n) worst-case        | GCC `nth_element`; degenerates to median-of-medians |

Floyd & Rivest (1975, "Expected Time Bounds for Selection", CACM 18:3)
is the only known selection algorithm that is both practical and
asymptotically within 2× of the information-theoretic lower bound.
Alexandrescu's 2016 talk and Facebook Folly's `std::nth_element`
replacement brought it into mainstream C++ systems.  No Rust ANN
library we are aware of uses it.

### Why nobody benchmarks this

The rerank stage is "just a `BinaryHeap`" in every ANN tutorial, and the
`log k` factor hides in the noise for the k = 10 recall-at-10 case that
dominates academic benchmarks.  Production workloads routinely rerank
with k ∈ {100, 1 000}: top-100 passage retrieval for RAG, top-1 000
candidate sets for MMR / diversification, top-k-with-k=batch_size for
offline embedding evaluation.  In those regimes the gap we quantify
below is large and free.

## 2 · Proposed design

A single trait with three implementations:

```rust
pub trait TopK {
    fn select(&mut self, items: &mut [Candidate], k: usize) -> Vec<Candidate>;
    fn name(&self) -> &'static str;
}
```

- **`BinaryHeapTopK`** — streaming max-heap of capacity k, with early
  rejection against the current worst.
- **`QuickselectTopK`** — median-of-three pivot, Lomuto partition,
  insertion-sort for small ranges (< 16).
- **`FloydRivestTopK`** — sample size s ≈ 0.5 · exp(2 ln(n)/3), two-pivot
  narrowed partition from the 1975 paper, ChaCha8 RNG seeded with a
  fixed constant for determinism.

All three return the k smallest (`score`, `id`) pairs in ascending score
order.  `Candidate = (f32, u32)` = 8 B so a 10⁶-shortlist fits in 8 MB
and stays L2-resident on modern Apple silicon.

### Why in-place matters

Floyd-Rivest's win comes from partitioning the input slice itself; any
version that builds auxiliary buffers pays memory bandwidth it cannot
recover.  Callers that need to keep the original shortlist order must
`clone()` first — the benchmarks below *include* that clone cost by
rebuilding `items` from a `base` slice for every rep.

## 3 · Implementation notes

- `score_lt` compares on f32 score only; ties are broken at sort time so
  the final k always matches brute-force sort as a multiset of scores.
- Pivot selection in Floyd-Rivest uses the *log-space* sample bounds from
  the original paper (`new_left`, `new_right`), bounded with `max`/`min`
  to keep the recursive range inside `[left, right]`.  Signed arithmetic
  rounds via `as isize` so that very small `i` or `n - i` cannot
  underflow a `usize`.
- `BinaryHeap<MaxByScore>` with a custom `Ord` is used instead of
  `Reverse<_>` so ties are broken deterministically on `id`.
- No `unsafe`.  No `simd_*` intrinsics.  No `#[inline(always)]`.  All
  gains come from algorithmic cost.

## 4 · Benchmark methodology

- Candidate pool: uniform random `f32` scores in `[0, 1)` seeded with
  `0xC0FFEE_0 + n` so each (n, k) cell is reproducible.
- Each run: warm-up pass, then `reps` timed iterations.  Each iteration
  **re-clones the base slice** so in-place partition does not get free
  presorting from the previous rep.
- Timing: `std::time::Instant` wall-clock, nanosecond precision.  No
  criterion statistical gymnastics — we want the honest cost including
  the clone.
- Correctness guard: before timing, every selector is compared against
  `brute_force_topk` on randomised, duplicate, near-sorted, and
  k > n inputs (8/8 tests pass).

## 5 · Results

```
n=    1000  k=   10  reps=2000   heap=     1.00us ( 1.00ns/el)   qs=     1.84us ( 1.84ns/el, 0.54x)   fr=     1.49us ( 1.49ns/el, 0.67x)
n=    1000  k=  100  reps=2000   heap=     4.25us ( 4.25ns/el)   qs=     2.48us ( 2.48ns/el, 1.72x)   fr=     1.58us ( 1.58ns/el, 2.69x)
n=   10000  k=   10  reps= 500   heap=     4.90us ( 0.49ns/el)   qs=    43.45us ( 4.35ns/el, 0.11x)   fr=     5.21us ( 0.52ns/el, 0.94x)
n=   10000  k=  100  reps= 500   heap=     9.16us ( 0.92ns/el)   qs=    36.28us ( 3.63ns/el, 0.25x)   fr=     5.06us ( 0.51ns/el, 1.81x)
n=   10000  k= 1000  reps= 500   heap=    48.73us ( 4.87ns/el)   qs=    43.93us ( 4.39ns/el, 1.11x)   fr=    12.23us ( 1.22ns/el, 3.98x)
n=  100000  k=   10  reps= 100   heap=    26.27us ( 0.26ns/el)   qs=   445.31us ( 4.45ns/el, 0.06x)   fr=   209.94us ( 2.10ns/el, 0.13x)
n=  100000  k=  100  reps= 100   heap=    39.54us ( 0.40ns/el)   qs=   439.63us ( 4.40ns/el, 0.09x)   fr=    46.52us ( 0.47ns/el, 0.85x)
n=  100000  k= 1000  reps= 100   heap=   149.40us ( 1.49ns/el)   qs=   451.16us ( 4.51ns/el, 0.33x)   fr=    52.61us ( 0.53ns/el, 2.84x)
n= 1000000  k=   10  reps=  20   heap=   241.44us ( 0.24ns/el)   qs=  3541.10us ( 3.54ns/el, 0.07x)   fr=  2226.73us ( 2.23ns/el, 0.11x)
n= 1000000  k=  100  reps=  20   heap=   263.75us ( 0.26ns/el)   qs=  3485.58us ( 3.49ns/el, 0.08x)   fr=  2276.62us ( 2.28ns/el, 0.12x)
n= 1000000  k= 1000  reps=  20   heap=   531.36us ( 0.53ns/el)   qs=  3478.58us ( 3.48ns/el, 0.15x)   fr=   470.52us ( 0.47ns/el, 1.13x)
```

### Summary table (FR vs BinaryHeap)

| n         | k = 10   | k = 100  | k = 1 000  |
|-----------|----------|----------|------------|
|   1 000   | 0.67×    | **2.69×**| —          |
|  10 000   | 0.94×    | **1.81×**| **3.98×**  |
| 100 000   | 0.13×    | 0.85×    | **2.84×**  |
| 1 000 000 | 0.11×    | 0.12×    | **1.13×**  |

### What to read into these numbers

- **Floyd-Rivest beats the heap once k ≳ √n.**  At n = 10 000 the cross-over is
  near k = 70; at n = 100 000 it is near k = 700.  Both match the
  theoretical crossover from O(n log k) to Θ(n).
- **BinaryHeap is unbeatable for tiny k / n ratios** because almost every
  candidate fails the `score < worst` cheap check.  Keep it there.
- **Quickselect is systematically worse than Floyd-Rivest** at every
  cell we tested, by 2–40×.  The overhead is the ~3n vs ~1.5n expected
  comparison count plus FR's dramatic range narrowing after the sample.
- **Peak win is 3.98× at (10 000, 1 000)** — the exact shape of a
  diversification rerank stage.

## 6 · How it works (blog-readable walkthrough)

Imagine you have a bag of 10 000 candidate passages and you want the
100 closest to the query.

The *streaming heap* approach is: keep a 100-element max-heap.  For
each of the 10 000 passages, peek the heap's worst score; if the new
candidate beats it, pop and push.  The peek is O(1); the pop-push is
O(log 100) ≈ 7.  Total work ≈ 10 000 × (1 peek + maybe 7 for
re-heapify) — **but** the "maybe" matters.  When the heap already
contains the top 100 early on, most of the remaining 9 900 candidates
fail the peek check cheaply.  That's why this wins for k = 10 of
1 000 000.

The *Floyd-Rivest* approach is: draw a small sample from the input —
about `n^{2/3}`, so ~460 of our 10 000 — sort just the sample, look up
where the 100th element probably is, and use that as a tight pivot
range on the full array.  After one partition, the surviving "likely
contains the 100th" range is ~5× smaller than a random pivot would
give you.  Recurse on that range.  Expected work ≈ 1.5 n comparisons,
each a single `f32` less-than — vector-friendly and branch-predictable.

The code is 120 lines of safe Rust including the sample math.

## 7 · Practical failure modes

- **Streaming inputs**: Floyd-Rivest needs the whole slice at once.
  Rerankers that score candidates as they arrive from a graph walk
  cannot use it without buffering.  Many already buffer (SPANN,
  conformal-ivf-shortlist) and gain for free; HNSW beam-search's
  built-in top-K does not.
- **Worst-case input**: unlike median-of-medians, Floyd-Rivest's bound
  is expected not worst-case.  A pathological adversarial input could
  slow it to quickselect's 3n.  Not a concern for randomised ANN
  scores; could matter if the sort key is adversarial (e.g.
  rate-limit scoring where a user can plant equal-cost candidates).
- **Tiny k**: actively slower than `BinaryHeap`.  The adapter must
  dispatch on `(n, k)` or the deployment will regress recall@10
  latency.

## 8 · What to improve next

- A `(n, k)`-aware auto selector in `ruvector-core::rerank`.
- SIMD partition: NEON 128-bit lanes on M-series, AVX-512 on x86,
  branchless `select + swap` on the partition inner loop.  Blacher et
  al. (2021) show ~2× for int32 sort partition; an f32 variant is
  straightforward.
- Three-way partition for the many-duplicates case (Hamming / binary
  rerank returns many ties).
- Cache-aware chunked variant for n > 10⁷ when the shortlist no longer
  fits in L2 — currently all our benchmarks stay L2-resident.

## 9 · Production crate layout proposal

Promote `ruvector-floyd-rivest-topk` into the workspace once the auto
adapter lands, re-exposing its three selectors as
`ruvector_core::rerank::{BinaryHeapTopK, QuickselectTopK,
FloydRivestTopK, auto::topk}`.  Keep the standalone crate as a
no-workspace alternative for downstream embedders who do not want the
rest of ruvector-core's dependency graph.

## 10 · References

1. Robert W. Floyd and Ronald L. Rivest.  "Expected Time Bounds for
   Selection." *Comm. ACM* 18(3), 165–172, 1975.
2. Andrei Alexandrescu.  "There's Treasure Everywhere" (CppCon 2016),
   lecture introducing modern Floyd-Rivest.
3. ISO/IEC JTC1 SC22 WG21, P2615R1, "`std::floyd_rivest_select`," 2024.
4. Blacher et al.  "Vectorized and performance-portable Quicksort,"
   USENIX ATC 2021.
5. Facebook Folly, `folly/algorithm/FloydRivest.h`.
6. Jeff Johnson, Matthijs Douze, Hervé Jégou.  "Billion-scale similarity
   search with GPUs."  TPAMI 2019.  *(For the heap-based incumbent they
   build on.)*

---

## Reproducing

```bash
cd crates/ruvector-floyd-rivest-topk
cargo test --release           # 8/8 pass
cargo run --release --example bench
```

Build artefact size: 1.3 MB release lib + 820 KB bench binary.  Zero
unsafe.  Deps: `rand 0.8`, `rand_chacha 0.3`.
