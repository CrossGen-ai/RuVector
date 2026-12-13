//! Brute-force reference backend. Recall = 1.0 by construction;
//! used to generate ground-truth labels for every other backend.

use crate::graph::{AnnIndex, BuildParams, Point};
use crate::l2_sq;

pub struct Flat {
    points: Vec<Point>,
}

impl AnnIndex for Flat {
    fn build(points: Vec<Point>, _params: BuildParams) -> Self {
        Self { points }
    }

    fn search(&self, query: &[f32], k: usize) -> Vec<u32> {
        let mut scored: Vec<(f32, u32)> = self
            .points
            .iter()
            .map(|p| (l2_sq(&p.vec, query), p.id))
            .collect();
        scored.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
        scored.into_iter().take(k).map(|(_, id)| id).collect()
    }

    fn tag(&self) -> &'static str {
        "flat"
    }
}

impl Flat {
    /// Expose point access for the NSG builder (used to compute the
    /// k-NN candidate pool).
    pub fn points(&self) -> &[Point] {
        &self.points
    }
}
