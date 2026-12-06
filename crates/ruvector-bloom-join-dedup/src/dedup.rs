//! Deduplicator back-ends for multi-probe IVF shortlists.
//!
//! Every multi-probe IVF query walks `nprobe` posting lists and accumulates
//! candidate `(id, dist)` pairs. Before the rerank stage we must suppress
//! duplicates. Three strategies trade memory, speed, and exactness:
//!
//! | Back-end       | Memory      | Build cost per item | Exact? |
//! |----------------|-------------|---------------------|--------|
//! | HashSetDedup   | ~24 B/entry | 1 hash + bucket probe | yes |
//! | SortDedup      | 12 B/entry  | append + final nlogn  | yes |
//! | BloomDedup     | ~10 bits/entry | 1 block + k bit probes | no |

use crate::bloom::BlockedBloom;
use std::collections::HashSet;

/// A shortlist accumulator with duplicate suppression.
///
/// Implementations return `true` from [`observe`](Self::observe) when the
/// candidate was *probably new* (and should be kept in the shortlist) and
/// `false` for a *probable duplicate*. The `Bloom` variant may answer
/// `false` on a true-new element at its configured false-positive rate.
pub trait Deduplicator {
    fn reset(&mut self);
    fn observe(&mut self, id: u32) -> bool;
    fn name(&self) -> &'static str;
    fn memory_bytes(&self) -> usize;
}

// -------------------------------------------------------------------------
// HashSet — exact, the de facto baseline in most ANN libraries.
// -------------------------------------------------------------------------
pub struct HashSetDedup {
    seen: HashSet<u32>,
}

impl HashSetDedup {
    pub fn with_capacity(cap: usize) -> Self {
        Self {
            seen: HashSet::with_capacity(cap),
        }
    }
}

impl Deduplicator for HashSetDedup {
    fn reset(&mut self) {
        self.seen.clear();
    }
    fn observe(&mut self, id: u32) -> bool {
        self.seen.insert(id)
    }
    fn name(&self) -> &'static str {
        "hashset"
    }
    fn memory_bytes(&self) -> usize {
        // std HashSet reserves power-of-two capacity, ~1.14x load factor,
        // 24 bytes per bucket (8 ctrl + 4 key + 12 padding/metadata).
        self.seen.capacity() * 24
    }
}

// -------------------------------------------------------------------------
// SortDedup — append every candidate, sort once at the end.
//
// Why keep it: pure sequential writes are friendlier to L1 than a HashSet's
// pointer-chasing, and the final sort is sub-µs for shortlists up to a few
// thousand items. Useful as a lower-bound reference.
// -------------------------------------------------------------------------
pub struct SortDedup {
    buf: Vec<u32>,
    // Secondary bitmap we flip while flushing so that observe() can still
    // give per-call "is new" semantics. This mirrors how typical ANN libs
    // run: they want shortlist items ordered-by-arrival (first seen wins).
    seen_bitmap: Vec<u64>,
    universe: u32,
}

impl SortDedup {
    /// `universe` is the number of vectors in the index. The filter bitmap is
    /// 1 bit per vector. For 10 M vectors that is 1.25 MB — cheap.
    pub fn new(universe: u32) -> Self {
        Self {
            buf: Vec::with_capacity(4096),
            seen_bitmap: vec![0u64; (universe as usize + 63) / 64],
            universe,
        }
    }
}

impl Deduplicator for SortDedup {
    fn reset(&mut self) {
        // Only clear entries we touched, not the whole bitmap, to keep reset
        // cost proportional to probe size rather than index size.
        for &id in &self.buf {
            let w = (id >> 6) as usize;
            let b = 1u64 << (id & 63);
            self.seen_bitmap[w] &= !b;
        }
        self.buf.clear();
    }
    fn observe(&mut self, id: u32) -> bool {
        debug_assert!(id < self.universe);
        let w = (id >> 6) as usize;
        let b = 1u64 << (id & 63);
        if self.seen_bitmap[w] & b == 0 {
            self.seen_bitmap[w] |= b;
            self.buf.push(id);
            true
        } else {
            false
        }
    }
    fn name(&self) -> &'static str {
        "sort-bitmap"
    }
    fn memory_bytes(&self) -> usize {
        self.seen_bitmap.len() * 8 + self.buf.capacity() * 4
    }
}

// -------------------------------------------------------------------------
// BloomDedup — approximate, single cache-line access per candidate.
// -------------------------------------------------------------------------
pub struct BloomDedup {
    bloom: BlockedBloom,
}

impl BloomDedup {
    pub fn new(expected_shortlist: usize, fpr: f64) -> Self {
        Self {
            bloom: BlockedBloom::with_capacity(expected_shortlist, fpr),
        }
    }
}

impl Deduplicator for BloomDedup {
    fn reset(&mut self) {
        self.bloom.clear();
    }
    fn observe(&mut self, id: u32) -> bool {
        self.bloom.insert(id as u64)
    }
    fn name(&self) -> &'static str {
        "bloom"
    }
    fn memory_bytes(&self) -> usize {
        self.bloom.memory_bytes()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn roundtrip<D: Deduplicator>(mut d: D) {
        let input = [1u32, 2, 3, 2, 4, 1, 5];
        let kept: Vec<_> = input.iter().copied().filter(|&x| d.observe(x)).collect();
        // Exact dedupers must return [1,2,3,4,5] in order. Bloom may miss, but
        // roundtrip test isn't run on BloomDedup.
        assert_eq!(kept, vec![1, 2, 3, 4, 5]);
        d.reset();
        assert!(d.observe(1));
    }

    #[test]
    fn hashset_exact() {
        roundtrip(HashSetDedup::with_capacity(16));
    }
    #[test]
    fn sort_bitmap_exact() {
        roundtrip(SortDedup::new(16));
    }
}
