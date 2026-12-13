//! Floyd-Rivest Top-K selection for ANN rerank shortlists.
//!
//! Provides a `TopK` trait with three batch implementations:
//!
//! * [`BinaryHeapTopK`] — classical `BinaryHeap<Reverse<(f32, u32)>>` streaming
//!   top-K.  O(n log k).
//! * [`QuickselectTopK`] — in-place quickselect with Lomuto partition and
//!   median-of-three pivot.  Expected ~3n comparisons.
//! * [`FloydRivestTopK`] — Floyd-Rivest sampling pivot + Hoare partition.
//!   Expected ~1.5n + O(k^{2/3}) comparisons.
//!
//! All three return the k smallest `(score, id)` pairs (smallest score wins,
//! matching the "distance" convention used elsewhere in ruvector).  To use
//! for max-K (e.g. inner-product scores), negate the score.

pub mod heap;
pub mod quickselect;
pub mod floyd_rivest;

pub use heap::BinaryHeapTopK;
pub use quickselect::QuickselectTopK;
pub use floyd_rivest::FloydRivestTopK;

/// A (score, id) candidate produced by an ANN shortlist stage.
#[derive(Copy, Clone, Debug)]
pub struct Candidate {
    pub score: f32,
    pub id: u32,
}

impl Candidate {
    #[inline]
    pub fn new(score: f32, id: u32) -> Self {
        Self { score, id }
    }
}

/// Batch top-K selector: consume a slice of candidates, return the k smallest.
pub trait TopK {
    fn select(&mut self, items: &mut [Candidate], k: usize) -> Vec<Candidate>;
    fn name(&self) -> &'static str;
}

/// Brute-force sort-based top-K.  Reference implementation for correctness
/// tests only.
pub fn brute_force_topk(items: &[Candidate], k: usize) -> Vec<Candidate> {
    let mut v: Vec<Candidate> = items.to_vec();
    v.sort_by(|a, b| a.score.partial_cmp(&b.score).unwrap_or(std::cmp::Ordering::Equal));
    v.truncate(k);
    v
}

#[inline]
pub(crate) fn score_lt(a: &Candidate, b: &Candidate) -> bool {
    a.score < b.score
}
