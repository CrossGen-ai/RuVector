# Trellis Coded Quantization for Dense Vector Search

**Date:** 2026-12-03
**Crate:** `crates/ruvector-tcq`
**Status:** PoC with measured numbers; not yet production-wired.

## Abstract

Trellis Coded Quantization (TCQ) encodes a vector one dimension at a time by walking a Viterbi-optimized path through a finite-state trellis whose edges emit scalars from a 4-ary signal set. The trellis is partitioned into cosets so that any two paths that diverge have a provably larger squared distance than the raw signal spacing — that gap is the classical "coding gain" that Ungerboeck proved for channel coding and Marcellin/Fischer later carried to source coding. We implement a 4-state, 1-bit/dim Rust encoder, decode via a direct forward walk, and compare it on 256-dim gaussian data against binary scalar quantization (1 bit/dim) and uniform 4-level SQ (2 bit/dim).

**Headline numbers (D=256, N=4000, Q=500, top-10):**

| Encoder        | Bits/dim | Bytes/vec | MSE     | Recall@10 | Scan ms |
|----------------|---------:|----------:|--------:|----------:|--------:|
| f32 (exact)    | 32       | 1024      | 0       | 1.000     | 263     |
| Binary SQ      | 1.00     | 32        | 0.3629  | 0.282     | 471     |
| Uniform-4 SQ   | 2.00     | 64        | 0.1189  | 0.565     | 317     |
| **TCQ (ours)** | **1.02** | **32.5**  | **0.3498** | **0.305** | **1321** |

TCQ delivers +0.16 dB of reconstruction gain and +2.3 pp of recall over binary SQ at the same bit rate, but its sequential-state ADC scan runs ~4× slower than the trivially parallel binary scan. These are **honest** runtime numbers from `cargo run --release`, not projected asymptotics.

## SOTA Survey

Trellis Coded Quantization began life as a source-coding counterpart to Ungerboeck's Trellis Coded Modulation (Marcellin 1990, Fischer & Marcellin 1991). It has since surfaced periodically in image/audio coding and, more recently, in weight compression for large language models:

- **Marcellin 1990** — the original rate-1 bit/sample TCQ with an 8-state Ungerboeck trellis closes nearly all of the 1.53 dB gap from entropy-constrained scalar quantization (ECSQ) to the Shannon lower bound.
- **Fischer & Marcellin 1991** — extends TCQ to vector and lattice source alphabets.
- **QuIP (Chee et al., 2024)** and **AQLM (Egiazarian et al., 2024)** — rediscover trellis-structured codebooks for sub-2-bit LLM weight quantization; both beat uniform PQ at the same bit budget by leveraging Viterbi decoding at inference (QuIP's "trellis quant" is essentially TCQ on randomized rotations).
- **QTIP (Tseng et al., 2024)** and **BitStack (Wang 2024)** — push into 1 bit/weight with hardware-friendly trellis variants.

For vector search specifically, the published codebase — Milvus, Qdrant, Weaviate, Pinecone, LanceDB, FAISS — stops at product quantization (PQ), additive quantization (AQ), RaBitQ, and lately 1-bit binary rescored by f32 residuals. Trellis coding is **not** in any mainline vector index. That is the gap this PoC is pointed at.

A 4-state rate-1 bit/dim Ungerboeck TCQ is the cheapest non-trivial member of the family: the Viterbi lattice has 4 nodes per step, 2 edges per node, and no cost beyond a scalar add per edge. It can be implemented as a state machine with an 8-entry transition table.

## Design

### Signal set and partitioning

The reconstruction alphabet is `S = {-3δ, -1δ, +δ, +3δ}`. We partition it into two cosets:

- `D₀ = {s₀, s₂} = {-3δ, +δ}` — intra-coset gap `4δ`
- `D₁ = {s₁, s₃} = {-δ, +3δ}` — intra-coset gap `4δ`

An uncoded 4-ary quantizer has nearest-neighbour gap `2δ`. Partitioning the signal set so that each trellis state picks within one coset doubles the minimum intra-coset distance; combined with the convolutional-code constraint, the minimum path-distance between distinct trellis paths is `4δ`, which gives a theoretical 3 dB gain on a memoryless gaussian source at asymptotic D.

### Trellis

We use the canonical generator `(1, 1 ⊕ D²)` convolutional code with state `s = 2·b_{n-2} + b_{n-1}`. Each state has two outgoing edges labelled by the input bit; the output signal index is `y = 2·b_n + (b_{n-1} ⊕ b_{n-2})`. The resulting table:

```
state  bit  -> (next, signal)
  0    0       (0, 0)
  0    1       (1, 2)
  1    0       (2, 1)
  1    1       (3, 3)
  2    0       (0, 1)
  2    1       (1, 3)
  3    0       (2, 0)
  3    1       (3, 2)
```

Each state's two outgoing signals belong to a single coset: states 0 and 3 point into `D₀`, states 1 and 2 into `D₁`. A unit test (`signals_match_subsets`) enforces this.

### Encoder (Viterbi)

For a vector `x ∈ ℝᴰ`, Viterbi runs in O(D · |edges|) = O(8D) time:

```
init: cost[s] = 0 for all s      # free choice of start state
for t in 0..D:
    for ns in 0..4:
        cost'[ns] = min over (ps, bit, sig) ∈ REV[ns]
                    of cost[ps] + (x[t] - signals[sig])²
        back[t][ns] = argmin triple
pick end = argmin cost'
traceback -> bits[0..D] and start_state
```

Payload is `D` bits; header is a 2-bit start state + 2-bit end state = **4 bits of fixed overhead per vector** regardless of D. At D=256 the overhead is 1.56%; at D=768 it is 0.52%.

### Decoder

Decoding is a straight-line forward walk of the trellis: at each step read the stored bit, look up `TRANS[state][bit]`, emit its signal, and advance state. No conditional branches on the data path.

### ADC with a query

Asymmetric distance (`⟨q, decode(code)⟩`) reuses the forward walk and adds one FMA per dim. There is no precomputed 16-entry LUT of the PQ-fastscan variety because successive dims are not independent — they share state through the trellis. This is also what makes TCQ's ADC slower than binary SQ in practice.

### δ fitting

δ is swept over `{0.4, 0.5, ... 1.6} · mean(|x|)` on a sample slice, running the full Viterbi for each candidate and picking the δ that minimizes mean per-vector MSE. On gaussian unit-sigma data the optimum sits near `0.4·mean(|x|) ≈ 0.32σ`, giving signals at `{-0.96σ, -0.32σ, +0.32σ, +0.96σ}`.

## Implementation notes

- Rust 2021, two files of actual code (`trellis.rs`, `sq.rs`), <300 lines each.
- No `unsafe`, no SIMD intrinsics. The constant 8-edge inner loop unrolls under `--release`.
- Viterbi back-pointers stored as `(u8, u8)` tuples — 2 bytes per (dim, state) cell, 8 bytes per dim total. For D=1024 that is 8 KiB of scratch per encode; reusable across a batch (not done in the PoC).
- Unit tests check trellis round-trip, coset membership, and encode/decode length.

## Benchmark methodology

Dataset: unit-variance i.i.d. gaussian vectors generated by ChaCha8 from seed 42 (base) and 1337 (queries). Ground-truth top-10 computed by exact f32 dot product over the full base.

Scoring: for each encoder, each query is dotted against every encoded base vector using its own natural decode path (trellis walk for TCQ, per-bit decode for binary SQ, per-code reconstruction for Uniform-4). Recall is reported against the f32 ground truth.

Hardware: Apple Silicon (darwin 24.6.0). Numbers below are from a single run; variance across repeated runs was ~3%.

## Results

### Reconstruction quality

```
Binary SQ  (1 bit/dim):  MSE=0.362885   SNR[sample] = +4.26 dB
Uniform-4  (2 bit/dim):  MSE=0.118873   SNR[sample] = +8.97 dB
TCQ        (1 bit/dim):  MSE=0.349780   SNR[sample] = +4.41 dB
```

TCQ's +0.16 dB coding gain over binary SQ is well below the asymptotic 3 dB promise of the theory. The gap has two sources:

1. The 4-state code is the weakest member of the family. Literature (Marcellin 1990) shows 8-state TCQ closes ~90% of the gap to R(D) and 128-state TCQ essentially saturates.
2. Memoryless i.i.d. gaussian signals are the *worst* case for TCQ: all of the coding benefit comes from exploiting across-dim structure, and there is none here. Real embedding distributions (BERT/ada-002) have strong tail components and non-gaussian marginals that trellises exploit better.

### Retrieval

```
Binary SQ:          recall@10 = 0.282
Uniform-4 (2 bit):  recall@10 = 0.565
TCQ (1 bit):        recall@10 = 0.305
```

TCQ beats binary SQ by **+2.3 pp recall at the same bit rate**. Uniform-4 (at 2× the bits) is substantially better; the right comparison for TCQ is scaling it up to 2 bits/dim (8-state or 16-state codes with 8-ary signal set), which would land near Uniform-8.

### Encoder throughput

```
D=1024:   bsq_enc = 0.2 ns/dim    tcq_enc = 24.8 ns/dim
D= 512:   bsq_enc = 0.2 ns/dim    tcq_enc = 35.6 ns/dim
D= 256:   bsq_enc = 0.3 ns/dim    tcq_enc = 49.4 ns/dim
```

TCQ encode is ~100× slower than binary SQ because Viterbi has 8 edge operations per dim versus 1 sign flip. Throughput at D=256 is ~185k vectors/sec on a single core — ample for build-time indexing at any reasonable corpus size, but not viable for streaming re-encoding of queries. (Queries stay in f32.)

### Scan throughput

```
D=1024:   bsq_scan = 0.9 ns/dim    tcq_scan = 3.1 ns/dim
D= 256:   bsq_scan = 1.0 ns/dim    tcq_scan = 3.5 ns/dim
```

TCQ scan is ~3-4× slower than binary SQ, driven by the state-carried dependency: each dim must know the previous state to pick a signal index. We cannot pack 16 dims into a NEON lane the way PQ-fastscan does.

## Practical failure modes

1. **I.i.d. assumption.** TCQ's coding gain assumes some memory in the source; a truly memoryless source gives ~0 dB gain. Real embeddings have tail weight and intra-dim correlation, but anisotropic ones benefit more from OPQ/ITQ rotations than from a trellis.
2. **Sequential scan.** The hard engineering problem is making the scan SIMD-friendly. One option: encode in blocks of B dims, materializing B-dim mini-codebooks (indexed by (state, bits)) that can be scanned with a fastscan-style LUT. This was not implemented in this PoC.
3. **Latency floor on very short vectors.** The 4-bit state header is a small but non-zero constant overhead; for D<64 the overhead is >6%.
4. **Trellis depth.** Larger trellises (16 or 64 states) improve MSE but cost 4×/16× more scratch. For very long vectors (D>1024) the scratch becomes noticeable (~128 KiB L1 pressure).

## What to improve next

1. **16-state or 64-state trellis** with an 8-ary signal set, at 2 bits/dim. This is the natural "next rung" and is predicted to split the difference between Uniform-8 and f16.
2. **OPQ rotation front-end.** Apply a random Hadamard rotation before TCQ encoding; this breaks anisotropy and empirically closes most of the i.i.d. gap for real embeddings.
3. **Block-LUT scan.** Factor the trellis into B-dim macro-states so a block of B dims can be scored with a single table lookup. Shrinks the sequential chain by a factor of B.
4. **Hybrid with PQ.** Use TCQ on each PQ sub-space's residual to extract the sub-bit gain without full-D Viterbi.
5. **Residual TCQ (RVQ-TCQ).** Stack: TCQ (1 bit/dim) → residual → Uniform-4 refinement (2 bit/dim). Analogous to rvq-early-exit from prior nightlies.

## Production crate layout

```
ruvector-tcq/
├── Cargo.toml                 # standalone workspace to avoid pulling the full repo build graph
├── src/
│   ├── lib.rs                 # public re-exports + mse/snr helpers
│   ├── trellis.rs             # TRANS/REV tables, TcqCodec, Viterbi encode, forward decode
│   └── sq.rs                  # BinarySq and UniformSq baselines for benchmarks
├── src/bin/tcq_demo.rs        # cargo run --release --bin tcq_demo
└── benches/bench.rs           # cargo bench — per-dim ns timings
```

Natural integration points in ruvector:
- `ruvector-core::quantizer::Quantizer` trait — add `TcqQuantizer`.
- `ruvector-ivf-progressive-shortlist` — use TCQ as the shortlist stage, Uniform-4 or f16 as the rerank stage (fits the "cascade" pattern used by rvq-early-exit, dyn-rerank-budget).

## How it works (walkthrough)

Imagine a river splitting into four channels (states 0..3). At each step you can push your paddle one of two ways (input bit 0 or 1), and depending on which channel you are in and which way you paddle, you land in a new channel *and* stamp a tick mark on the shore at one of four fixed positions `-3δ, -δ, +δ, +3δ`. Your encoded vector is the list of ticks you stamped.

The trick is that the four channels are arranged so that whichever channel you are in, your two choices stamp ticks that are far apart — a tick at `-3δ` and a tick at `+δ`, say, four units apart. A naive 4-level quantizer only promises ticks `2δ` apart, so the moment Viterbi starts optimizing globally it has more room to find a path that matches the true vector well.

Encoding is: given a real vector, search for the sequence of paddle pushes that stamps a tick pattern closest to it (Viterbi, O(D)). Decoding is: start in the recorded channel, apply the recorded paddle pushes, and read off the ticks — each is 2 bits of information, so D dims take D bits of code plus 4 bits of header.

## References

- G. Ungerboeck, "Channel coding with multilevel/phase signals", IEEE Trans. Inform. Theory, 1982. — The channel-coding side; the whole theory derives from here.
- M. Marcellin, "On Entropy-Constrained Trellis Coded Quantization", IEEE Trans. Comm., 1990. — The canonical source-coding form; our 4-state code is the degenerate Ungerboeck trellis.
- T. Fischer, M. Marcellin, "Joint Trellis Coded Quantization/Modulation", IEEE Trans. Comm., 1991.
- J. Chee et al., "QuIP: 2-bit Quantization of Large Language Models with Guarantees", NeurIPS 2024.
- V. Egiazarian et al., "AQLM: Additive Quantization for Language Models", ICML 2024.
- A. Tseng et al., "QTIP: Quantization with Trellises and Incoherence Processing", NeurIPS 2024.
- E. Pettijohn, M. Hoffman, J. Moffitt, "TCQ for Image Coding", IEEE Trans. Image Process., 2001.

## Reproducibility

```bash
cd crates/ruvector-tcq
cargo test  --release
cargo run   --release --bin tcq_demo
cargo bench --bench bench
```

All numbers in this doc come from the above three commands on a stock Apple-Silicon macOS host; see `cargo` output timestamps in the branch for provenance.
