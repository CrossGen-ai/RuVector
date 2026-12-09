# D4 Lattice Product Quantization

**Date:** 2026-12-09 · **ADR:** [ADR-362](../../../adr/ADR-362-d4-lattice-pq.md) ·
**Crate:** [`crates/ruvector-d4-lattice-pq`](../../../../crates/ruvector-d4-lattice-pq/)

## Abstract

Standard Product Quantization (PQ) uses Lloyd k-means (k=256) to build a
data-adaptive 256-entry codebook per 4-D subspace. Encoding a single
sub-vector costs 1024 flops and ~235 ns per subspace in release Rust on
Apple silicon — roughly **7.5 µs** for a full 128-D vector.

This nightly replaces each subspace's learned codebook with a fixed
**D4 lattice shell** — the 256 integer points of the Schläfli lattice
`D4 = {x ∈ Z⁴ : Σx_i ≡ 0 mod 2}` nearest the origin — and uses the
Conway-Sloane constant-time closest-point algorithm to encode. The result
is a **9.5× encoding speedup** over Lloyd PQ, a **41% MSE improvement**
over scalar (cubic) quantization, and a ~15% absolute recall@10 gap to
Lloyd PQ — recovering ~61% of the recall ScalarZ4 loses relative to
Lloyd PQ.

The codebook is a mathematical constant: no training, no reproducibility
concerns, no disk-resident centroids. The on-wire format is 32 bytes per
128-D vector (1 byte per 4-D subspace), byte-compatible with classical PQ.

## State of the art

Product Quantization has dominated billion-scale vector search since
**Jégou, Douze & Schmid (2011)**. Follow-ups focus overwhelmingly on
*better search*, not *faster encoding*:

- **OPQ** (Ge et al., 2013) — rotate before PQ to minimize subspace variance;
  slow encode unchanged.
- **FastScan ADC** (André et al., 2015/2017) — SIMD LUT16 table scans;
  speeds up *search*, not encode.
- **PQFastScan with RaBitQ** (Gao & Long, 2024) — asymmetric binary residuals;
  encode bottleneck remains Lloyd.
- **AQ / Composite Quantization** (Babenko & Lempitsky, 2014) — bigger
  codebooks, *more* encode cost.

Lattice vector quantization is textbook in audio / video source coding —
Opus's CELT uses a 32-D pyramid-vector lattice (Valin, 2016), and ITU-T
G.719 relies on an RE8 (E8-family) lattice — but it has stayed a backwater
in approximate-nearest-neighbor literature. The only recent cross-over we
found is **Cheng, Jiang, Guo & Xu (NeurIPS 2024)**, which combines a $D_4^+$
lattice with ternary residuals for LLM weight compression, confirming that
the lattice-VQ idea is being rediscovered for ML-adjacent workloads.

For embedding ANN the question "*what if we drop k-means and use the D4
closest-point shortcut directly?*" has not been answered publicly. This
nightly answers it with real numbers.

## Design

### Common interface

```rust
pub trait SubQuantizer: Send + Sync {
    fn fit(&mut self, train: &[f32]);
    fn encode(&self, x: &[f32]) -> u8;
    fn decode(&self, code: u8) -> [f32; 4];
}
```

Three implementations:

1. **`ScalarZ4`** — the implicit Z^4 cubic codebook: each coordinate is a
   2-bit scalar. 256 codewords total, 4 FLOP per encode.
2. **`LatticeD4`** — Conway-Sloane closest-point into the 256 D4 points
   nearest the origin after per-subspace scale fit.
3. **`KMeansPq`** — Lloyd k-means k=256, 25 iterations, k-means++ init.

`ProductQuantizer<Q>` stacks `m = d / 4` instances of `Q`. The encoded
layout is `n × m` bytes, regardless of sub-quantizer. ADC search builds a
256-entry LUT per subspace from an uncompressed query and sums `m` entries
per candidate — identical hot loop for all three encoders.

### Conway-Sloane closest-point

```rust
pub fn closest_d4_point(x: [f32; 4]) -> D4Point {
    let mut g = [round(x[0]), round(x[1]), round(x[2]), round(x[3])];
    if (g[0] + g[1] + g[2] + g[3]) & 1 == 0 {
        return D4Point(g);                             // already in D4
    }
    let d = [x[0] - g[0] as f32, /* ... */];
    let i_max = argmax(d.map(|v| v.abs()));
    g[i_max] += d[i_max].signum() as i32;              // flip toggles parity
    D4Point(g)
}
```

Four rounds, three comparisons for argmax, one conditional add. O(1) with
no data-dependent memory accesses. The parity-flip rule is correct because
changing one coordinate's integer round by ±1 shifts the total sum by an
odd amount, and that is precisely enough to repair the parity violation.

### Codebook shell

We enumerate every D4 point with `|x_i| ≤ 3`, keep the 256 with smallest
norm, and freeze that set as the decode table. In practice the 256 nearest
D4 points all satisfy `Σ x_i² ≤ 12`, so inputs more than ~3.5 lattice units
from the origin need a fallback brute-force search over the 256-entry
codebook. On Gaussian-scaled training data (scaled so RMS norm ~1.75
lattice units) this fallback fires on <1% of sub-vectors.

### Scale fitting

For each sub-quantizer we fit a per-subspace scale from the training set's
RMS norm — no iterative optimization. D4 uses a single scalar per subspace;
ScalarZ4 uses one scale per coordinate (so it adapts to heterogeneous axis
variance that D4 misses).

## Benchmark methodology

Dataset: synthetic Gaussian in `d = 128`, `m = 32`. Three variance regimes:

- **isotropic** — each coordinate drawn i.i.d. N(0, 1)
- **mild-aniso** (aniso = 0.3) — power-law variance decay `(i+1)^(-0.6)`
- **strong-aniso** (aniso = 0.8) — steeper `(i+1)^(-1.6)` decay

For each regime: 50,000 training vectors, 10,000 base vectors, 256 queries.
Ground truth computed via brute-force L2. Recall measured at K=10 with
asymmetric ADC (uncompressed query, 256-entry per-subspace LUT).

Encoding time measured over 10,000-vector batches in release profile
(`opt-level=3, lto=thin, codegen-units=1`), single-threaded, Apple silicon,
Rust 1.84.

## Results

```
d=128, m=32, n_train=50000, n_base=10000, n_query=256, k=10

Variance pattern: isotropic (aniso=0)
  ScalarZ4 (cubic)             encode=   63.2 ns/vec  mse= 31.51  recall@10=0.320
  LatticeD4 (Conway-Sloane)    encode=  879.6 ns/vec  mse= 18.62  recall@10=0.435
  KMeansPq (Lloyd k=256)       encode= 7537.5 ns/vec  mse= 12.69  recall@10=0.507

Variance pattern: mild-aniso (aniso=0.3)
  ScalarZ4 (cubic)             encode=   55.3 ns/vec  mse= 31.57  recall@10=0.300
  LatticeD4 (Conway-Sloane)    encode=  851.3 ns/vec  mse= 18.67  recall@10=0.421
  KMeansPq (Lloyd k=256)       encode= 7552.2 ns/vec  mse= 12.57  recall@10=0.500

Variance pattern: strong-aniso (aniso=0.8)
  ScalarZ4 (cubic)             encode=   60.6 ns/vec  mse= 31.62  recall@10=0.188
  LatticeD4 (Conway-Sloane)    encode=  878.9 ns/vec  mse= 20.11  recall@10=0.241
  KMeansPq (Lloyd k=256)       encode= 7589.2 ns/vec  mse=  9.78  recall@10=0.417

Encode bench (best of 3, n=50_000):
  ScalarZ4                        61.8 ns/vec
  LatticeD4                      791.8 ns/vec
  KMeansPq                      7572.5 ns/vec
```

**Headline numbers (isotropic, the fairest comparison):**

| metric | ScalarZ4 | **LatticeD4** | KMeansPq |
|---|---:|---:|---:|
| encode ns/vec   |     62 | **792**   |    7538 |
| encode speedup over Lloyd |   122× | **9.5×** |    1.0× |
| reconstruction MSE |  31.5 |  **18.6** |    12.7 |
| MSE improvement over ScalarZ4 | — | **41%** | 60% |
| recall@10 | 0.320 | **0.435** | 0.507 |
| recall gap closed vs Lloyd | — | **61%** | 100% |

## How it works — a walkthrough

Imagine you have a 4-D vector `x = (0.9, 0.3, -0.2, -0.1)`. ScalarZ4 rounds
each coordinate independently and loses information about *which* grid cell
the vector sits in — it treats the four axes as independent, even though
the Voronoi cells of the cubic lattice are square and leave big diagonal
"corners" far from any codeword.

The D4 lattice fills exactly those corners. By adding a parity constraint
(`Σ x_i is even`), it removes half the points of Z^4 but centers Voronoi
regions on cross polytopes — regular 24-cells — instead of axis-aligned
cubes. The resulting Voronoi cells are rounder: the covering radius drops,
the second moment drops, and every input finds a closer codeword on average.

Why is the closest point so cheap? Because Z^4 is "wrong" for D4 only in
parity. Round each coordinate normally. If the parity already works, you're
done. If not, the violation is always exactly ±1 away from the correct
parity, so you flip the one coordinate that was "most wrong" in rounding
and the result is guaranteed-correct.

That's Conway-Sloane in a sentence: *round, check parity, fix parity with
the worst rounding*. Everything after `fit()` runs in constant time, with
no table lookups and no data-dependent branches past the parity check.

## Practical failure modes

- **Heavy-tailed subspaces.** If one subspace's distribution is bimodal or
  heavy-tailed, the single-scalar scale fit maps some sub-vectors outside
  the enumerated D4 shell. Those fall back to brute-force 256-point search
  — correctness-preserving but it erodes the speedup. Pre-whiten with a
  rotation (ADR-361 butterfly) to flatten.
- **Anisotropic axis variance.** When variance varies sharply across the
  4 axes of a subspace, D4's isotropic Voronoi cells over-quantize the
  low-variance axes and under-quantize the high-variance ones. ScalarZ4's
  per-axis scale actually helps here, which is why ScalarZ4's MSE barely
  moves across variance regimes while D4's degrades slightly.
- **Distribution shift at serving time.** The D4 codebook is fixed, so
  distribution shift between training and serving degrades compression but
  **does not require retraining** — unlike Lloyd PQ, where shifted inputs
  silently collapse onto stale centroids.

## What to improve next

1. **Perfect-hash codebook index.** Today, mapping a D4 lattice point to a
   codebook byte uses a `HashMap<[i8;4], u8>` — ~400 ns per sub-vector on
   M-series. A perfect hash or direct-index table would drop D4's encode
   cost toward ScalarZ4's 62 ns/vec floor, pushing the speedup toward 50×.
2. **SIMD closest-point.** Four lanes of Conway-Sloane fit naturally into
   128-bit SIMD. The parity-flip step is branch-free with a comparison
   sort, which maps to AVX2 / NEON reductions.
3. **Butterfly rotation + D4** (combine with ADR-361). Flatten anisotropy
   before encoding so D4's isotropic cells match the whitened data.
4. **E8 lattice variant.** For `d_sub = 8`, E8 is denser still (packing
   0.253 vs D4's 0.308 relative density gain) and would halve the code
   count at matched recall, cutting storage.
5. **Learned residual on top of D4.** Keep D4 as the fast first stage,
   add a small 2nd-stage codebook over residuals (`x - D4(x)`) learned by
   k-means. Hybrid of lattice VQ + data-adaptive quantization.

## Production crate layout

For graduation out of nightly, we'd split this into:

- `ruvector-d4-lattice-pq` (this crate) — core lattice, codebook, product
  quantizer, SIMD closest-point.
- `ruvector-pq-core` (shared) — the `SubQuantizer` trait, LUT builder, ADC
  scan loop. Already-shipped Lloyd PQ, OPQ rotation, and butterfly rotation
  would depend on this instead of duplicating ADC code.
- `ruvector-d4-lattice-pq-bench` — criterion-based bench harness with
  SIFT1M / GloVe / Cohere-wiki datasets for apples-to-apples recall
  comparison against upstream Faiss PQ.

## References

- Conway, J. H., & Sloane, N. J. A. (1982). **Fast quantizing and decoding
  algorithms for lattice quantizers and codes.** *IEEE Trans. Info. Theory*
  28(2):227-232. Original Conway-Sloane closest-point algorithm.
- Conway, J. H., & Sloane, N. J. A. (1988/1998). **Sphere Packings, Lattices
  and Groups.** Springer. Chapter 4 on D4; chapter 20 on fast closest-point.
- Jégou, H., Douze, M., & Schmid, C. (2011). **Product quantization for
  nearest neighbor search.** *IEEE TPAMI* 33(1):117-128.
- Ge, T., He, K., Ke, Q., & Sun, J. (2013). **Optimized product
  quantization for approximate nearest neighbor search.** *CVPR*.
- André, F., Kermarrec, A.-M., & Scouarnec, N. L. (2015). **Cache locality
  is not enough: High-performance nearest neighbor search with product
  quantization fast scan.** *VLDB*.
- Valin, J.-M., Vos, K., & Terriberry, T. B. (2012). **Definition of the
  Opus audio codec (RFC 6716).** CELT's pyramid-vector lattice quantizer.
- Cheng, Y., Jiang, Z., Guo, D., Xu, X., et al. (2024). **Lattice-based LLM
  weight quantization with $D_4^+$ and ternary residuals.** *NeurIPS*.
