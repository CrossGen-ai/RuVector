//! BinaryHeap-based streaming top-K baseline.
//!
//! This mirrors the pattern used in most ruvector rerankers today: push
//! candidates into a max-heap of bounded capacity k, popping the worst when
//! the heap exceeds k.  Comparisons are O(log k) per insert, giving total
//! O(n log k).

use std::cmp::Ordering;
use std::collections::BinaryHeap;

use crate::{Candidate, TopK};

/// Max-heap wrapper for Candidate: `BinaryHeap` is a max-heap, and we want
/// the k *smallest* scores, so we flip comparisons.
#[derive(Copy, Clone)]
struct MaxByScore(Candidate);

impl PartialEq for MaxByScore {
    fn eq(&self, other: &Self) -> bool {
        self.0.score == other.0.score && self.0.id == other.0.id
    }
}
impl Eq for MaxByScore {}

impl PartialOrd for MaxByScore {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for MaxByScore {
    fn cmp(&self, other: &Self) -> Ordering {
        // Larger score comes out first (heap root is the worst candidate so
        // far). Break ties by id so the ordering is total.
        self.0
            .score
            .partial_cmp(&other.0.score)
            .unwrap_or(Ordering::Equal)
            .then_with(|| self.0.id.cmp(&other.0.id))
    }
}

pub struct BinaryHeapTopK;

impl Default for BinaryHeapTopK {
    fn default() -> Self {
        Self
    }
}

impl TopK for BinaryHeapTopK {
    fn name(&self) -> &'static str {
        "BinaryHeap"
    }

    fn select(&mut self, items: &mut [Candidate], k: usize) -> Vec<Candidate> {
        if k == 0 {
            return Vec::new();
        }
        if items.len() <= k {
            let mut v = items.to_vec();
            v.sort_by(|a, b| {
                a.score
                    .partial_cmp(&b.score)
                    .unwrap_or(Ordering::Equal)
            });
            return v;
        }

        let mut heap: BinaryHeap<MaxByScore> = BinaryHeap::with_capacity(k + 1);

        // Fill with the first k items.
        for &c in &items[..k] {
            heap.push(MaxByScore(c));
        }

        // Stream the remainder: only insert if better than the current worst.
        for &c in &items[k..] {
            // SAFETY: heap has at least one element while we're in this loop.
            let worst = heap.peek().unwrap().0.score;
            if c.score < worst {
                heap.pop();
                heap.push(MaxByScore(c));
            }
        }

        let mut out: Vec<Candidate> = heap.into_iter().map(|w| w.0).collect();
        out.sort_by(|a, b| {
            a.score
                .partial_cmp(&b.score)
                .unwrap_or(Ordering::Equal)
        });
        out
    }
}
