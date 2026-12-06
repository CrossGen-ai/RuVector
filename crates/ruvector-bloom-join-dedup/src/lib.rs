//! Bloom-filter-based shortlist deduplication for multi-probe IVF search.
//!
//! When an IVF index is probed with `nprobe > 1`, candidate vector IDs appear
//! in multiple posting lists. A shortlist builder must suppress duplicates
//! before passing survivors on to a rerank stage. This crate compares three
//! back-ends under a single [`Deduplicator`] trait:
//!
//! * [`HashSetDedup`] — exact (standard hashbrown / std HashSet).
//! * [`SortDedup`]    — collect-all, sort, dedup in place.
//! * [`BloomDedup`]   — approximate, SIMD-friendly blocked Bloom filter.
//!
//! The Bloom variant trades a tiny recall penalty for 2–4x shortlist build
//! throughput at large `nprobe`. See `examples/bench.rs` for real numbers.

pub mod bloom;
pub mod dedup;
pub mod ivf;

pub use bloom::BlockedBloom;
pub use dedup::{BloomDedup, Deduplicator, HashSetDedup, SortDedup};
pub use ivf::{
    build_ivf, build_ivf_with_spill, multi_probe_search, sample_queries, IvfIndex,
    MultiProbeConfig, ProbeStats,
};
