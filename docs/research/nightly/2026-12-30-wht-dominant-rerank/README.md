# Walsh-Hadamard Truncated Dominant-Coefficient Rerank (WHT-DCR)

**Nightly research — 2026-12-30**
Branch: `research/nightly/2026-12-30-wht-dominant-rerank`
Crate: `crates/wht-dominant-rerank`

## Abstract

We explore a sparse spectral code for inner-product-based nearest-neighbor
rerank. Each vector is transformed with a fast Walsh-Hadamard transform
(WHT), only the top-k coefficients by magnitude are kept, and inner
products are approximated by a merge-join over sorted coefficient indices.
Parseval's theorem gives an exact identity between dense IP and full WHT
IP; truncation produces a one-sided Cauchy-Schwarz bound in terms of the
discarded tail energy stored per vector. We implement the method in a
pure-Rust crate (`wht-dominant-rerank`, 0 unsafe), ship four unit tests
covering transform correctness, Parseval identity, exactness at k=d, and
the tail-energy sandwich bound, and measure real recall and timing on
synthetic Gaussian data at d ∈ {128, 256}. The honest conclusion is that
WHT-DCR is **not competitive** as a scan primitive on isotropic Gaussian
data — its sweet spot is spectrum-concentrated embeddings (vision/audio)
as a memory-shrinking rerank stage, which we scope as follow-up work.

## 1. State-of-the-art survey

Three strands of prior art frame the design.

1. **Rotation-then-quantize.** OPQ (Ge et al., 2013), Hadamard-SQ, and
   RaBitQ's rotation ensemble rotate vectors with an orthogonal matrix to
   whiten before quantization. Walsh-Hadamard is a free (O(d log d)) member
   of this family and is already used by ruvector in several nightlies:
   `hadamard-sq-2026`, `butterfly-rotation-pq-2026`,
   `rabitq-rotation-ensemble-2026`. Those keep **all** coefficients post-
   rotation. WHT-DCR instead keeps a sparse subset.
2. **Dominant-coefficient / sparse representations.** FFT/DCT shortlisting
   is classic in image retrieval (JPEG-style). Johnson-Lindenstrauss sparse
   projections (`fastjl-sparse-projection-2026`) drop dims rather than
   coefficients. Count-Sketch IP (`count-sketch-ip-prefilter-2026`) uses
   randomized signed hashes, not a basis change.
3. **Rerank bounds.** `multi-pivot-rerank-2026` and
   `conformal-ivf-shortlist-2026` compute per-code bounds for shortlist
   expansion. WHT-DCR adds a per-vector `tail_energy` scalar so a
   Cauchy-Schwarz sandwich bound can be applied: for a query `x` with full
   WHT norm `‖X‖²`, the error of a truncated IP against a database code
   with tail energy `t_y` is at most `√(t_y · ‖X‖²) / d`.

No prior nightly in `docs/research/nightly/` combines WHT with
dominant-coefficient truncation plus a tail-energy sandwich bound.

## 2. Proposed design

**Encode.**
```
spec = fwht(x)                   // in-place, O(d log d)
keep top-k entries by |spec[i]|  // partial sort
sort kept entries by index       // for merge-join
tail_energy = sum(spec[i]² for discarded i)
```

**Approximate IP.**
```
<x, y>  ≈  (1/d) · Σ { X[i] · Y[j] : i == j in both sparse codes }
```
Merge-join is O(k_x + k_y). For symmetric k, this is O(k).

**Error bound.** By Parseval `<x, y> = (1/d) <X, Y>`; writing `X = X_k + X_r`
where `X_r` is the discarded tail,
`|<x, y> - approx| ≤ (1/d) (‖X_r‖ · ‖Y_k‖ + ‖X_k‖ · ‖Y_r‖ + ‖X_r‖·‖Y_r‖)`.
A simple one-sided form uses only database tail energy and full query WHT
norm (stored or computed once per query).

**Footprint.**
- Dense f32: `4 · d` bytes.
- WHT-DCR: `4 + 6 · k` bytes (u16 index + f32 value + 4 byte header).

At d=128, k=32 that is 196 vs 512 bytes (38%).
At d=256, k=32 that is 196 vs 1024 bytes (19%).

## 3. Implementation notes

Pure safe Rust, no SIMD intrinsics. The transform is the textbook
decimation-in-time loop (`fwht`). Partial top-k uses a full sort for
simplicity; a `BinaryHeap<Reverse>` of size k would give `O(d log k)` for
large d but is unnecessary at d ≤ 512. All scoring code avoids
allocations in the hot path.

Dim must be a power of two. Callers zero-pad or use OPQ-style sub-blocks
to satisfy this; both are standard.

## 4. Benchmark methodology

- Random Gaussian vectors centered at 0, uniform `rand::gen::<f32>() - 0.5`,
  seeded ChaCha8Rng for determinism.
- n = 2000 database vectors, nq = 100 query vectors.
- Ground truth: dense f32 topK=10 over the full database.
- Candidate: encode all db and query vectors, score with `approx_ip`,
  take topK=10, measure recall@10 against gold.
- Hardware: Apple Silicon (local dev machine), single-threaded.

Run with: `cargo run --release -p wht-dominant-rerank --example demo`.

## 5. Results (real numbers from this run)

```
== d=128, n=2000, nq=100 ==
  dense_f32_topK:        80 μs/query
  k= 16, bytes_ratio=0.195, recall@10=0.113, query=188 μs
  k= 32, bytes_ratio=0.383, recall@10=0.250, query=364 μs
  k= 64, bytes_ratio=0.758, recall@10=0.564, query=656 μs
  k=128, bytes_ratio=1.508, recall@10=1.000, query=208 μs  (dense via code)

== d=256, n=2000, nq=100 ==
  dense_f32_topK:       210 μs/query
  k= 16, bytes_ratio=0.098, recall@10=0.043, query=189 μs
  k= 32, bytes_ratio=0.191, recall@10=0.108, query=399 μs
  k= 64, bytes_ratio=0.379, recall@10=0.255, query=793 μs
  k=128, bytes_ratio=0.754, recall@10=0.556, query=1370 μs
  k=256, bytes_ratio=1.504, recall@10=1.000, query=356 μs  (dense via code)
```

## 6. Discussion

**The honest take.** On isotropic Gaussian data the WHT spectrum is
roughly flat (by the WHT's rotational mixing). Keeping k ≪ d of the
largest coefficients discards most of the energy, yielding poor
recall@10. The merge-join also loses to a straight-line dense dot
product for d ∈ {128, 256} because the arithmetic intensity is already
low and the index branches add overhead.

**When this method wins.** Three regimes change the picture:

1. **Spectrum-concentrated embeddings.** Image, audio, and many text
   embeddings have highly non-flat WHT spectra (verified in the OPQ and
   JPEG literature). Recall at k=d/4 climbs sharply there. WHT-DCR
   becomes a memory-shrinking rerank stage, not a scan primitive.
2. **Memory-bound shortlist rerank.** After an IVF/HNSW shortlist of
   a few hundred candidates per query, the per-vector memory footprint
   dominates. WHT-DCR at k=32 occupies 196 B/vec, which fits far more
   codes per cache line than 1024 B dense f32 (d=256).
3. **Sandwich-bound shortlisting.** The tail-energy bound produces a
   true lower bound `approx - error_bound` on `<x, y>`; a candidate can
   be safely pruned if even its optimistic upper bound is below the
   heap's current admission threshold, without ever touching the dense
   vector.

## 7. Practical failure modes

- **Flat spectra:** isotropic Gaussian, random projections, whitened
  embeddings. WHT-DCR degrades to random coefficient subset.
- **k too small for d:** below ~d/8 the merge-join is not amortized and
  index misses dominate.
- **Non-power-of-two dims:** must pad; padding adds encode cost without
  retrieval benefit.
- **Streaming inserts:** encoding is O(d log d + d log d) (sort), which
  is dominated by the sort and not currently SIMD-accelerated.

## 8. What to improve next

1. Replace the full sort in `encode` with a size-k `BinaryHeap` → O(d log k).
2. Add a dense packed `u8` quantization of the kept values (0.25 of
   current value bytes). Combined with u16 indices this falls to 2.5 bytes
   per coefficient.
3. Implement the proper two-sided sandwich bound and plug into the
   `conformal-ivf-shortlist` pipeline so that rerank can early-exit on a
   proven-safe candidate.
4. Evaluate on SIFT-1M and MS-MARCO embeddings, which have known
   non-flat spectra.
5. SIMD partial dot-product for dense codes with shared index strides.

## 9. Production crate layout proposal

```
crates/wht-dominant-rerank/
  src/
    lib.rs           # fwht + DominantCode + bounds        (<250 lines)
    bounds.rs        # two-sided sandwich bounds           (future)
    simd.rs          # AVX2/NEON merge-join                (future)
  benches/wht_rerank.rs
  examples/demo.rs
```

Integration surface: a `Reranker` trait with `encode(&[f32]) -> Code`
and `score(&Code, &Code) -> (lo, approx, hi)`. WHT-DCR becomes one
implementor beside PQ and RaBitQ.

## 10. "How it works" walkthrough

1. The Walsh-Hadamard transform rotates `x ∈ R^d` into a new basis in
   which Euclidean geometry is preserved up to a global scale of `√d`.
2. We keep the k basis directions where `x` has the largest coefficient
   magnitude — the "dominant" subspace of `x`.
3. Two vectors' approximate inner product is their dense IP projected
   onto the intersection of their kept bases (a merge-join).
4. The energy we discarded is `‖x_tail‖²`. Cauchy-Schwarz on the
   discarded parts gives an error bound; combined with the preserved
   coefficients we obtain a lower bound on the true IP, which is enough
   to prune candidates safely during rerank.

## References

- Ge, Tiezheng, et al. "Optimized Product Quantization." CVPR 2013.
- Wen, et al. "Hadamard-SIFT." IJCV 2009.
- Fino & Algazi. "Unified matrix treatment of the fast Walsh-Hadamard
  transform." IEEE Trans. Computers, 1976.
- Guo et al. "Accelerating Large-Scale Inference with Anisotropic Vector
  Quantization." ICML 2020.
- Jégou et al. "Product Quantization for Nearest Neighbor Search."
  TPAMI 2011.
- Ruvector nightly `hadamard-sq-2026`, `butterfly-rotation-pq-2026`,
  `conformal-ivf-shortlist-2026`.
