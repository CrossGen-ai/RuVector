//! Shared types for the ANN trait so flat and nsg backends compose.

use std::cmp::Ordering;

/// A labelled vector in the index.
#[derive(Clone, Debug)]
pub struct Point {
    pub id: u32,
    pub vec: Vec<f32>,
}

/// (distance², id) pair used by beam search.
#[derive(Copy, Clone, Debug)]
pub struct Candidate {
    pub dist: f32,
    pub id: u32,
}

impl PartialEq for Candidate {
    fn eq(&self, other: &Self) -> bool {
        self.dist == other.dist && self.id == other.id
    }
}
impl Eq for Candidate {}
impl PartialOrd for Candidate {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for Candidate {
    fn cmp(&self, other: &Self) -> Ordering {
        // smaller distance = "greater" so BinaryHeap is a max-heap by dist
        other
            .dist
            .partial_cmp(&self.dist)
            .unwrap_or(Ordering::Equal)
            .then(self.id.cmp(&other.id))
    }
}

/// Minimum interface every backend implements.
pub trait AnnIndex {
    /// Build the index. Points are indexed by `id`, which must be dense
    /// `0..n` so adjacency arrays stay compact.
    fn build(points: Vec<Point>, params: BuildParams) -> Self;

    /// Return the `k` nearest ids to `query` (ordered by increasing dist²).
    fn search(&self, query: &[f32], k: usize) -> Vec<u32>;

    /// Short human-readable backend tag for logs.
    fn tag(&self) -> &'static str;
}

/// Build-time knobs shared by the two backends. `flat` ignores everything
/// except the point list; `nsg` honours all three.
#[derive(Copy, Clone, Debug)]
pub struct BuildParams {
    pub l_build: usize,
    pub r_max: usize,
    pub l_search: usize,
}

impl Default for BuildParams {
    fn default() -> Self {
        Self {
            l_build: 100,
            r_max: 32,
            l_search: 64,
        }
    }
}
