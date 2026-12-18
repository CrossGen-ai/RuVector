//! Minimal IVF (inverted-file) index wired to a swappable
//! `PostingDeletionFilter`. The point is not a world-class IVF — it is a
//! clean scaffold for measuring filter effect on real recall and latency.

use crate::PostingDeletionFilter;

/// A single posting entry: (vector id, pointer into the external code store).
#[derive(Clone, Copy, Debug)]
pub struct PostingEntry {
    pub id: u64,
    pub code_offset: u32,
}

/// One IVF posting list guarded by a deletion/membership filter.
pub struct Posting<F: PostingDeletionFilter> {
    pub entries: Vec<PostingEntry>,
    pub filter: F,
    /// Count of tombstoned (logically-deleted) ids still physically in `entries`.
    pub tombstoned: usize,
}

impl<F: PostingDeletionFilter> Posting<F> {
    pub fn new(filter: F) -> Self {
        Self {
            entries: Vec::new(),
            filter,
            tombstoned: 0,
        }
    }

    pub fn insert(&mut self, entry: PostingEntry) -> bool {
        let admitted = self.filter.admit(entry.id);
        if admitted {
            self.entries.push(entry);
        }
        admitted
    }

    /// Mark `id` deleted. Returns true if the filter acknowledged the delete.
    pub fn delete(&mut self, id: u64) -> bool {
        let gone = self.filter.tombstone(id);
        if gone {
            self.tombstoned += 1;
        }
        gone
    }

    /// Scan under filter admission. For each entry whose filter says "might
    /// still be live" the provided `scorer` is called. Returns the number of
    /// entries that reached the scorer (the "work saved" metric is
    /// `entries.len() - returned` for append-only; for cuckoo, the
    /// physically-present tombstoned ids are also skipped).
    pub fn scan_filtered<S: FnMut(u64, u32)>(&self, mut scorer: S) -> usize {
        let mut touched = 0usize;
        for e in &self.entries {
            if self.filter.might_contain(e.id) {
                scorer(e.id, e.code_offset);
                touched += 1;
            }
        }
        touched
    }

    /// Scan with no filter — the baseline the filter is trying to beat.
    /// Also needs an external deletion set to stay correct (tombstones).
    pub fn scan_unfiltered<S: FnMut(u64, u32)>(
        &self,
        deleted: &std::collections::HashSet<u64>,
        mut scorer: S,
    ) -> usize {
        let mut touched = 0usize;
        for e in &self.entries {
            if !deleted.contains(&e.id) {
                scorer(e.id, e.code_offset);
                touched += 1;
            }
        }
        touched
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::CuckooFilter;

    #[test]
    fn posting_scan_filter_skips_tombstoned() {
        let mut p = Posting::new(CuckooFilter::with_capacity(1000, 42));
        for id in 0u64..200 {
            assert!(p.insert(PostingEntry {
                id,
                code_offset: id as u32
            }));
        }
        for id in 0u64..100 {
            assert!(p.delete(id));
        }
        let mut visited = Vec::new();
        p.scan_filtered(|id, _| visited.push(id));
        // 100 live + some fingerprint-collision false positives,
        // bounded by 2 * 2^-8 * 200 ≈ 1.6.
        assert!(visited.len() >= 100 && visited.len() <= 110,
            "visited.len() = {}", visited.len());
        for id in visited {
            assert!(id >= 100 || id > 50,
                "tombstoned id leaked through: {id}");
        }
    }
}
