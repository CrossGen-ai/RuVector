# ruvector-morton-ivf-posting

Morton (Z-order) curve reordering of IVF posting rows — a build-time
layout tweak that makes consecutive posting rows geometrically
adjacent, so delta compressors, early-abandon scans, and
prefetch-aware loops can rely on "the next row is probably similar".

Nightly research PoC accompanying
[ADR-361](../../docs/adr/ADR-361-morton-ivf-posting-layout.md) and
[docs/research/nightly/2026-12-15-morton-ivf-posting-layout/README.md](../../docs/research/nightly/2026-12-15-morton-ivf-posting-layout/README.md).

## Quick start

```bash
cargo test --release --offline
cargo run --release --offline --example demo
cargo run --release --offline --example bench -- 200000 64 10 200
```

## Headline results

- **Adjacency reduction ~2.6×** at d=64 vs insertion order (mean L2
  between consecutive rows: 11.20 → 4.23).
- **100% recall preservation** across all tested layouts.
- **Early-abandon speedup 1.09–1.11× at d=64** (variable at higher d,
  owed to the partial-L2 chunking strategy, not the layout).
- **Composes with downstream codecs** (Golomb-Rice, StreamVByte,
  Elias-Fano) that encode neighbour deltas.

## API sketch

```rust
use ruvector_morton_ivf_posting::{Layout, MortonConfig, Posting, scan_topk};

let cfg = MortonConfig::new(4, 16); // 4 bits * 16 dims = 64 bits
let posting = Posting::build(centroid, ids, vectors, Layout::Morton, Some(cfg));
let top10 = scan_topk(&posting, &query, 10);
```

## License

MIT OR Apache-2.0.
