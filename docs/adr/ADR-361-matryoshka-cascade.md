# ADR-361: Matryoshka representation-learning prefix cascade

- **Status**: Proposed (research PoC merged on fork branch)
- **Date**: 2027-01-02
- **Related**: research doc
  [`docs/research/nightly/2027-01-02-matryoshka-cascade/README.md`](../research/nightly/2027-01-02-matryoshka-cascade/README.md)
- **Crate**: `crates/ruvector-matryoshka-cascade`

## Status

Proposed. Reference implementation, tests, and benchmark land on
`research/nightly/2027-01-02-matryoshka-cascade`. Production
wiring (router, server `dimensions` parameter, RaBitQ codebook
sharing) is out of scope for this ADR and tracked in
[Roadmap](#roadmap-to-promotion).

## Context

Every major open-weights and commercial embedding model released in
2024–2026 ships with Matryoshka Representation Learning (MRL):
OpenAI `text-embedding-3-small/-large`, Nomic `nomic-embed-text-v1.5`
and v2, Snowflake `arctic-embed-l`, Mixedbread `mxbai-embed-large-v1`,
Stella v5. MRL guarantees that the first `p` of `d` dimensions of
every embedding is itself a usable embedding: truncated queries rank
documents almost as well as full-length queries.

ruvector today treats these vectors as opaque `[f32; d]`. Users can
truncate at index time (store `p` floats, lose full-d quality forever)
or keep the full vector and never benefit from the structure. Neither
choice matches how callers actually use `text-embedding-3` in
production: `dimensions=256` for most queries, `dimensions=1536` for
reranking and citation, both from the **same** stored embedding.

## Decision

Add a first-class **MRL-aware cascade** path:

1. Store the full-`d` vector (no storage change).
2. At query time, accept two extra parameters `(p, mult)`.
3. Rank by the first `p` floats; keep top `mult·k` candidates.
4. Rerank the shortlist by full-`d`; return top `k`.

Ship it as `ruvector-matryoshka-cascade`, a workspace crate whose
three backends (`FullScan`, `PrefixOnlyScan`, `MrlCascade`) all
implement a common `VectorSearch` trait so they are swappable in
downstream routers.

Acceptance numbers, measured by `cargo run --release -p
ruvector-matryoshka-cascade --bin mrl-bench` on a 20 000 × 768
synthetic MRL corpus:

| variant | p | mult | µs/query | recall@10 |
|---|---|---|---|---|
| full-scan baseline | 768 | 1 | 6 510 | 1.000 |
| mrl-cascade | 256 | 10 | 1 888 | 0.949 |
| mrl-cascade | 128 | 10 | 1 073 | 0.627 |

A cascade run at `p=256, mult=10` is **3.45× faster** than baseline
while keeping **0.949 recall@10**. The rerank stage is essentially
free (≈ 90 µs of the 1 888 µs), so almost all the speedup comes from
the prefix scan.

## Consequences

**Positive:**

- Drop-in: no retraining, no new codebooks, no storage change.
- Works today for every MRL-trained embedder on the market.
- Pure scalar Rust; SIMD is a future 2–3× win on top.
- Two integer knobs, both safe defaults; recall/latency tunable
  per query without reindexing.

**Negative:**

- Cascade is wasted on non-MRL embeddings. Mitigated by a
  `prefix_energy(p)` pre-flight that refuses the path below a
  threshold.
- Synthetic-corpus numbers do not replace measurement on the
  caller's own embeddings. The crate ships both the cascade and
  the reference `FullScan` so users can compute their own
  recall/latency table.
- Adds a crate to an already large workspace. Offset by clear
  module boundaries (four small files, all < 250 lines).

**Neutral:**

- The cascade composes with every other index in the repo
  (IVF, HNSW, RaBitQ, PQ variants). Composition is not in this
  ADR; see the research doc's roadmap.

## Alternatives

1. **Truncate at index time** (`store = first p floats`). Strictly
   worse: loses full-d rerank, loses the OpenAI-style
   per-query dimensions knob, and saves only `d·(d-p)/d` bytes we
   did not need to save.
2. **PQ / RaBitQ only.** Strong and already shipped, but does not
   exploit MRL structure; the cascade is additive, not a
   replacement.
3. **Learned-index on the prefix.** Would likely beat scalar scan
   but requires training per corpus. The cascade needs neither
   training nor tuning data; learned prefixes are a future
   optimisation, not a prerequisite.
4. **Do nothing.** Users route around by calling the model twice
   with different `dimensions` values and keeping two indexes.
   Silently doubles embedding spend and storage. Not acceptable.

## Roadmap to promotion

Promote from Proposed to Accepted after:

- [ ] SIMD (`AVX2`, `NEON`) `target_feature` paths for the
      64 / 128 / 256-dim prefix dot product.
- [ ] `ruvector-core::EmbeddingProvider` exposes
      `matryoshka_prefix_width: Option<u16>`; router picks
      `MrlCascade` when present.
- [ ] `ruvector-server` exposes a `dimensions` query parameter
      that maps to `p` per request, mirroring the OpenAI API.
- [ ] Recall/latency measured on a real MRL corpus
      (e.g. Nomic v1.5 on MS MARCO passage) to replace or
      complement the synthetic table.
- [ ] Composition with IVF and RaBitQ documented and measured.
