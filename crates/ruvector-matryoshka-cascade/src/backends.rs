//! Three swappable search backends.
//!
//! Each holds a borrowed view over an [`MrlDataset`] and implements
//! [`VectorSearch`]. They share the same top-k selection path so
//! timing differences isolate the dot-product cost.

use std::cmp::Ordering;

use crate::{Hit, MrlDataset, VectorSearch, dot};

/// Baseline: brute-force full-`d` cosine (dot product since vectors are
/// unit-normalized).
pub struct FullScan<'a> {
    pub ds: &'a MrlDataset,
}

/// Prefix-only: brute-force cosine on the first `p` dims. Used both as a
/// lower bound and as the first stage of [`MrlCascade`].
pub struct PrefixOnlyScan<'a> {
    pub ds: &'a MrlDataset,
    pub p: usize,
}

/// Two-stage cascade: score by `p`-dim prefix, keep top `k_short`,
/// rerank by full-`d`.
pub struct MrlCascade<'a> {
    pub ds: &'a MrlDataset,
    pub p: usize,
    /// Shortlist multiplier: we rerank `mult * k` candidates.
    pub mult: usize,
}

impl<'a> VectorSearch for FullScan<'a> {
    fn name(&self) -> &'static str {
        "full-scan"
    }

    fn search(&self, query: &[f32], k: usize) -> Vec<Hit> {
        assert_eq!(query.len(), self.ds.d);
        let mut heap: TopK = TopK::new(k);
        for i in 0..self.ds.n {
            let s = dot(query, self.ds.row(i));
            heap.push(i as u32, s);
        }
        heap.into_sorted()
    }
}

impl<'a> VectorSearch for PrefixOnlyScan<'a> {
    fn name(&self) -> &'static str {
        "prefix-only"
    }

    fn search(&self, query: &[f32], k: usize) -> Vec<Hit> {
        assert_eq!(query.len(), self.ds.d);
        let p = self.p.min(self.ds.d);
        let qp = &query[..p];
        let mut heap: TopK = TopK::new(k);
        for i in 0..self.ds.n {
            let s = dot(qp, &self.ds.row(i)[..p]);
            heap.push(i as u32, s);
        }
        heap.into_sorted()
    }
}

impl<'a> VectorSearch for MrlCascade<'a> {
    fn name(&self) -> &'static str {
        "mrl-cascade"
    }

    fn search(&self, query: &[f32], k: usize) -> Vec<Hit> {
        assert_eq!(query.len(), self.ds.d);
        let p = self.p.min(self.ds.d);
        let qp = &query[..p];
        let shortlist_size = (k * self.mult).min(self.ds.n).max(k);

        // Stage 1: prefix shortlist.
        let mut shortlist: TopK = TopK::new(shortlist_size);
        for i in 0..self.ds.n {
            let s = dot(qp, &self.ds.row(i)[..p]);
            shortlist.push(i as u32, s);
        }
        let candidates = shortlist.into_sorted();

        // Stage 2: full-d rerank over the shortlist only.
        let mut rerank: TopK = TopK::new(k);
        for (id, _) in &candidates {
            let s = dot(query, self.ds.row(*id as usize));
            rerank.push(*id, s);
        }
        rerank.into_sorted()
    }
}

/// Simple bounded max-heap that keeps the k largest `(id, score)` pairs.
struct TopK {
    k: usize,
    items: Vec<Hit>,
}

impl TopK {
    fn new(k: usize) -> Self {
        Self {
            k,
            items: Vec::with_capacity(k + 1),
        }
    }

    fn push(&mut self, id: u32, score: f32) {
        if self.items.len() < self.k {
            self.items.push((id, score));
            if self.items.len() == self.k {
                self.sort_desc();
            }
            return;
        }
        // items is sorted descending; last is min.
        if let Some(last) = self.items.last() {
            if score > last.1 {
                self.items[self.k - 1] = (id, score);
                self.sort_desc();
            }
        }
    }

    fn sort_desc(&mut self) {
        self.items.sort_by(|a, b| {
            b.1.partial_cmp(&a.1).unwrap_or(Ordering::Equal)
        });
    }

    fn into_sorted(mut self) -> Vec<Hit> {
        self.sort_desc();
        self.items
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{generate_mrl_dataset, recall_at_k};

    fn make_query(ds: &MrlDataset) -> Vec<f32> {
        ds.row(0).to_vec()
    }

    #[test]
    fn full_scan_returns_self_first() {
        let ds = generate_mrl_dataset(128, 64, 0.25, 11);
        let q = make_query(&ds);
        let s = FullScan { ds: &ds };
        let hits = s.search(&q, 5);
        assert_eq!(hits.len(), 5);
        assert_eq!(hits[0].0, 0); // query is row 0, best match is itself
    }

    #[test]
    fn prefix_only_finds_self() {
        let ds = generate_mrl_dataset(128, 128, 0.25, 12);
        let q = make_query(&ds);
        let s = PrefixOnlyScan { ds: &ds, p: 32 };
        let hits = s.search(&q, 3);
        // Self should be in top-3 even under aggressive truncation because
        // it has the same prefix.
        assert!(hits.iter().any(|(id, _)| *id == 0));
    }

    #[test]
    fn cascade_matches_full_scan_at_high_recall() {
        let ds = generate_mrl_dataset(512, 256, 0.25, 13);
        let q = make_query(&ds);
        let gold = FullScan { ds: &ds }.search(&q, 10);
        let cascade = MrlCascade {
            ds: &ds,
            p: 64,
            mult: 10,
        };
        let got = cascade.search(&q, 10);
        let r = recall_at_k(&got, &gold, 10);
        assert!(r >= 0.9, "cascade recall@10 = {} (want >= 0.9)", r);
    }

    #[test]
    fn cascade_returns_exactly_k_hits() {
        let ds = generate_mrl_dataset(200, 128, 0.25, 14);
        let q = make_query(&ds);
        let cascade = MrlCascade {
            ds: &ds,
            p: 32,
            mult: 4,
        };
        let got = cascade.search(&q, 15);
        assert_eq!(got.len(), 15);
    }

    #[test]
    fn topk_sorted_descending() {
        let mut t = TopK::new(3);
        for (i, s) in [(0u32, 1.0), (1, 5.0), (2, 3.0), (3, 2.0), (4, 9.0)] {
            t.push(i, s);
        }
        let out = t.into_sorted();
        assert_eq!(out.len(), 3);
        assert!(out[0].1 >= out[1].1 && out[1].1 >= out[2].1);
        assert_eq!(out[0].0, 4);
    }
}
