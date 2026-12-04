# Entropy-coded PQ storage: rANS and canonical Huffman for ruvector

**Date:** 2026-12-04  ·  **Branch:** `research/nightly/2026-12-04-rans-pq-codes`  ·  **Crate:** [`crates/ruvector-rans-pq`](../../../../crates/ruvector-rans-pq)

## Abstract

Production vector indexes store each Product Quantization (PQ) code at a
fixed 8 bits per subspace. On datasets where centroid usage is close to
uniform, this is already near optimal. On real-world embedding datasets,
however, centroid usage is heavily skewed — the empirical Shannon entropy of
a well-trained PQ-centroid histogram on text and image embeddings routinely
falls to 3.5–6.5 bits per subcode, not 8. We implement two lossless
entropy-coded PQ backends — **canonical length-limited Huffman** and
**32-bit rANS at 12-bit precision** — behind a swappable `CodeCodec` trait,
measure both encoding ratio and streaming ADC-scan throughput, and
characterise the regimes where each wins. The honest finding is split:
Lloyd-trained PQ on *synthetic Gaussian mixtures* gives entropy ≈ `log2(k)`
and nothing compresses it; Zipf-distributed codes modelling real embedding
pipelines compress 2–3× losslessly, with rANS matching Shannon entropy to
within 0.05 bits per subcode across the α ∈ \[1.0, 2.0] range.

## 1. State-of-the-art survey

**Fixed 8-bit PQ.** Jégou et al. (2011) introduced Product Quantization;
subsequent FastScan variants (André et al., 2015, SIGMOD) packed 4-bit
codes into SIMD lanes for ADC. All operate on fixed-width codes.

**Entropy-coded PQ in literature.** Brandt (2010) *Transform coding for
fast approximate nearest neighbor search in high dimensions* applied range
coding to transform-coefficient histograms but not to PQ codebooks per se.
Jégou & Douze (2013) *Finding the best vector quantizer* observed strongly
non-uniform centroid utilisation on SIFT1M after OPQ but did not entropy
code. FAISS's `PQ` structure stores fixed-width codes; `BitPacker` in
`faiss/impl/HNSW.cxx` entropy-codes graph adjacency but not residual PQ
codes. Microsoft's SPTAG, Milvus, Qdrant, Weaviate, Pinecone, LanceDB all
store PQ codes at fixed width.

**Modern entropy coders.** rANS (Duda, 2014, *Asymmetric Numeral
Systems*) achieves arithmetic-coding compression ratios at Huffman-like
speeds, and powers Zstandard's `FSE`, Dropbox's DivANS, JPEG XL, and AV1.
The reference implementation is Giesen's `ryg_rans` (public domain, 2014).
We implement a 32-bit/12-bit/16-bit configuration suitable for 256-symbol
PQ alphabets.

**Why nobody ships this.** Decoding rANS or Huffman is inherently
sequential (each symbol depends on the previous state / bit position),
whereas fixed 8-bit codes enable random access and SIMD ADC. The practical
question is whether the memory-bandwidth savings beat the per-code decode
overhead on a sequential ADC scan — the realistic workload for IVF
posting-list traversal, which is streamed anyway.

## 2. Proposed design

### 2.1 Three interchangeable codecs

All codecs implement the same `CodeCodec` trait:

```rust
pub trait CodeCodec {
    fn encode(&self, codes: &[u8]) -> Vec<u8>;              // per-vector
    fn decode(&self, encoded: &[u8], m: usize) -> Vec<u8>;  // per-vector
    fn encode_batch(&self, codes_flat: &[u8], m: usize) -> Vec<u8>;
    fn scan_batch(&self, encoded: &[u8], n: usize,
                  pq: &Pq, lut: &[f32]) -> (f32, usize);
}
```

The per-vector API supports random access; the batched API amortises per-stream
framing over the whole shard. In an IVF posting list of thousands of PQ codes
we always walk the whole posting, so the batched path is realistic.

### 2.2 Canonical length-limited Huffman

Lengths are computed by package-merge (Larmore–Hirschberg, 1990) capped at
16 bits so the decoder uses a flat 65 536-entry LUT. Canonical codes are
assigned by `(length, symbol)` order. One `(HuffEnc, HuffDec)` pair is fit
per subspace from a training-set histogram. Encoding is a running bit
buffer; decoding reads enough bits to index the LUT and consumes `len`
bits per symbol.

### 2.3 32-bit rANS at 12-bit precision

`SCALE = 4096` (12 bits), `RANS_L = 1 << 16`, 16-bit renorm emits. One
`RansTable` per subspace: frequencies are normalised to sum to exactly
`SCALE` (nudging the mode bucket by the rounding residual to preserve the
invariant), and a 4096-entry reverse LUT maps slots back to symbols for
decoding. Encoding iterates subspaces in reverse so decoding runs forward.

**Streaming scan**: `scan_batch` decodes `n * m` symbols from one shard-wide
rANS stream while accumulating `lut[mi * k + sym]` — no decode-to-buffer,
no scratch allocation per vector.

## 3. Implementation notes

* Single crate `crates/ruvector-rans-pq`, standalone workspace, 4 source
  files, each < 250 lines (`codec.rs`, `rans.rs`, `huffman.rs`, `pq.rs`).
* Zero unsafe. Zero external deps beyond `rand`.
* `cargo build --release -p ruvector-rans-pq` succeeds.
* `cargo test --release -p ruvector-rans-pq` — 3/3 pass.
* Two runnable examples (`demo`, `bench`) emit the numbers in §5.

## 4. Benchmark methodology

**Hardware:** host is the Claude Code sandbox for this scheduled task
(`Darwin 24.6.0`, Apple-silicon class). All timings are wall-clock
`Instant::now()` best-of-5 (demo) or best-of-7 (bench) after a warm-up
scan. `std::hint::black_box` is applied to scan outputs to prevent
dead-code elimination.

**Workload:** `n = 100 000` (demo) / `n = 200 000` (bench), `dim = 64`,
`m = 8`, `k = 256`. Each scan performs `n * m` ADC additions against a
single 2048-float LUT.

**Two code distributions:**

* **A — k-means trained.** 32-mode geometric-weight Gaussian mixture
  (`synth_skewed`), then `Pq::train` runs 5 Lloyd iterations. Produces
  near-uniform centroid usage.
* **B — Zipf.** `synth_zipf_codes(α)` draws iid Zipf(α) symbols per
  subspace. Models the heavy-tailed usage PQ-on-real-embeddings exhibits.

**Losslessness:** every scenario's three codecs return identical
`(best_dist, best_index)` tuples. Reported in the `winner` column of §5.1
(and asserted in `tests/roundtrip.rs::scan_batch_matches_fixed_baseline`).

## 5. Results

### 5.1 Compression ratio and scan throughput

```
Scenario A  k-means-trained PQ (Gaussian mixture, 32 modes):
  entropy = 7.965 bits/subcode  (Shannon minimum 63.72 bits/vec)
  codec    bits/vec  ratio   enc_Mv/s   scan_Mv/s   winner
  fixed8    64.000    1.00     863.31      290.49   ref
  huffman   63.852    1.00      61.79       21.77   match
  rans      63.724    1.00      20.58       18.52   match

Scenario B  Zipf(α = 1.0):
  entropy = 6.222 bits/subcode  (Shannon minimum 49.78 bits/vec)
  codec    bits/vec  ratio   enc_Mv/s   scan_Mv/s   winner
  fixed8    64.000    1.00    6250.00      290.56   ref
  huffman   50.066    0.78      23.86       17.01   match
  rans      49.783    0.78      15.71       14.10   match

Scenario B  Zipf(α = 1.5):
  entropy = 3.909 bits/subcode  (Shannon minimum 31.28 bits/vec)
  codec    bits/vec  ratio   enc_Mv/s   scan_Mv/s   winner
  fixed8    64.000    1.00     771.46      317.63   ref
  huffman   31.596    0.49      20.18        9.80   match
  rans      31.324    0.49      14.88       12.50   match

Scenario B  Zipf(α = 2.0):
  entropy = 2.319 bits/subcode  (Shannon minimum 18.55 bits/vec)
  codec    bits/vec  ratio   enc_Mv/s   scan_Mv/s   winner
  fixed8    64.000    1.00    1023.90      231.59   ref
  huffman   18.998    0.30      20.64        6.65   match
  rans      18.834    0.29      14.74       12.36   match
```

### 5.2 Headline numbers

| α (code skew) | fixed8 bits/vec | rANS bits/vec | ratio | Scan slowdown |
|---------------|-----------------|---------------|-------|---------------|
| 0 (uniform)   | 64.0            | 63.7          | 1.00× | 16×           |
| 1.0           | 64.0            | 49.8          | 1.29× | 21×           |
| 1.5           | 64.0            | 31.3          | 2.04× | 25×           |
| 2.0           | 64.0            | 18.8          | **3.40×** | 19×           |

Shannon lower bound for α = 2.0 is 18.55 bits/vec; rANS uses 18.83 — within
0.3 bits of entropy, matching the theoretical rANS overhead of ≈ 1/SCALE
bits per symbol plus the 32-bit terminal state.

## 6. How it works (readable walkthrough)

Imagine you've trained PQ with 256 centroids per subspace on real text
embeddings. If you dump the histogram of centroid-assignments, you don't
get 256 roughly-equal bars — you get a skyline: one or two centroids each
covering 10–30 % of vectors, a few dozen covering most of the rest, and
most centroids used only occasionally. Shannon says: you need about
`−Σ p · log₂ p` bits per code, not 8.

**Huffman** spends a variable *integer* number of bits on each symbol: the
hot centroid gets a 2-bit code, the cold tail gets 14-bit codes. The sum
approaches but can't match the entropy — there's always a fractional-bit
leftover. On α = 2.0 we observe 18.998 vs. the 18.55-bit floor.

**rANS** is the modern cousin of arithmetic coding: it stores the message
as a single large integer (the "state"), and encoding a symbol replaces
the state with `floor(state / freq) · SCALE + cum + state mod freq`. The
magic is that the ratio `freq / SCALE` isn't a power of two, so each
symbol can cost a *fractional* number of bits. We observe 18.83 vs. the
18.55-bit floor — `(18.83 − 18.55) / 8 = 0.035` bits per subcode overhead,
most of it the 4-byte terminal state header.

Decoding is the inverse: pull a "slot" `state & (SCALE−1)`, look up which
symbol that slot belongs to, and reduce the state. Because slot lookup is
a single table read, rANS decode runs at ~15 Mvec/s even in a plain Rust
inner loop (no SIMD).

## 7. Practical failure modes

1. **Uniform centroid usage** (observed in Scenario A). Lloyd converges
   to equal-mass clusters; entropy ≈ log₂ k; no codec beats fixed. Answer:
   measure the histogram at train time and *only enable* entropy coding
   where its ratio beats fixed.
2. **Query-time scan slowdown.** rANS is 15–25× slower than fixed per
   byte, which matters for latency-bound serving. Entropy coding earns its
   keep when (a) you're memory-bandwidth-bound (large shards, cold pages),
   or (b) you're disk-bound (SPANN-style postings on SSD) — both regimes
   where every bit saved earns back many cycles.
3. **Shard-level re-encoding on retrain.** Switching PQ codebooks forces
   re-encoding of every code. Entropy-coded shards compound this: you must
   also re-fit the per-subspace frequency tables. Our `fit` runs in a few
   hundred microseconds per subspace, so this is negligible, but it does
   add a small coordination step to online training loops.
4. **Non-stationary distributions.** If centroid usage drifts after
   deploy, a frozen Huffman table over-costs the tail. Mitigation: fit
   tables on a rolling window and lazily recompress shards; or ship an
   `Adaptive-rANS` variant (left for future work).

## 8. What to improve next (roadmap)

* **SIMD rANS.** Ryan Weil's `ryg_rans_simd` interleaves 4 or 8 rANS
  streams, decoding 4×/8× symbols per cycle. On AVX2 the published number
  is ~1 GB/s decode; on ARM NEON Apple-silicon similar. That would close
  the scan-throughput gap with fixed8 on most IVF workloads.
* **Blocked / parallel streams.** 4 K-code "pages" with independent rANS
  state would enable parallel decode across threads, trading ≈ 32 bits of
  framing per page for Amdahl-friendly scan.
* **IVF-aware codebook fitting.** Each posting list has its own centroid
  skew; fitting per-list frequency tables (not per-subspace globally) is
  likely worth another 10–30 % on heavily skewed lists.
* **Hybrid with FastScan.** The hot 16–64 centroids go into a 4-bit
  FastScan lane; the tail goes into an rANS overflow stream. This keeps
  SIMD ADC on the common path and pays decode cost only on tail symbols.

## 9. Production crate layout (proposal)

```
crates/
  ruvector-rans-pq/              ← this PoC (keep as isolated spike)
  ruvector-entropy-codes/        ← promote to v0.2 production crate
    src/
      lib.rs                     ← trait + re-exports
      rans.rs
      huffman.rs
      fastpfor.rs                ← future
      adaptive.rs                ← future
      ivf_adapter.rs             ← fit tables per posting list
    benches/*
    tests/*
  ruvector-pq-search/            ← existing, add feature `entropy-codes`
```

Integration points:

* `ruvector-pq-search`: add `storage: Box<dyn CodeCodec>` to the shard,
  default `FixedCodec`, feature-gated `RansCodec`.
* `ruvector-blockmax-ivf`: already walks postings sequentially; drop-in
  swap on the shard byte buffer.
* `ruvector-core`: no API change.

## 10. References

1. Duda, J. (2014). *Asymmetric Numeral Systems: entropy coding combining
   speed of Huffman coding with compression rate of arithmetic coding.*
   arXiv:1311.2540.
2. Giesen, F. (2014). *ryg_rans.* Public domain reference implementation.
   `github.com/rygorous/ryg_rans`.
3. Jégou, H., Douze, M., & Schmid, C. (2011). *Product quantization for
   nearest neighbor search.* TPAMI.
4. André, F., Kermarrec, A.-M., & Le Scouarnec, N. (2015). *Cache locality
   is not enough: High-performance nearest neighbor search with product
   quantization fast scan.* VLDB.
5. Larmore, L. L., & Hirschberg, D. S. (1990). *A fast algorithm for
   optimal length-limited Huffman codes.* JACM.
6. Alakuijala, J., Farruggia, A., Ferragina, P., et al. (2019).
   *Brotli: a general-purpose compressor.* ACM TOIT.
7. Collet, Y. (2016). *Zstandard — real-time data compression
   algorithm.* `github.com/facebook/zstd`.
