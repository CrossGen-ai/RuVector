//! Morton (Z-order) IVF posting layout.
//!
//! This crate reorders vectors within each IVF posting by their Morton
//! (Z-order) code of truncated, quantized coordinates. The reordering
//! aims to make successive scan accesses geometrically adjacent, which
//! helps hardware prefetching and improves early-abandon pruning rates.
//!
//! See `docs/research/nightly/2026-12-15-morton-ivf-posting-layout/README.md`.

pub mod morton;
pub mod posting;
pub mod scan;

pub use morton::{morton_encode, morton_encode_batch, BBox, MortonConfig};
pub use posting::{Layout, Posting};
pub use scan::{partial_l2_sq, scan_topk, scan_topk_early_abandon, Hit};

/// Trait for a posting layout strategy. Backends implement `reorder`
/// over a raw vectors+ids input and return the chosen order.
pub trait PostingLayoutStrategy {
    fn reorder(&self, centroid: &[f32], vectors: &[Vec<f32>]) -> Vec<usize>;
}

pub struct RandomStrategy;
impl PostingLayoutStrategy for RandomStrategy {
    fn reorder(&self, _c: &[f32], v: &[Vec<f32>]) -> Vec<usize> {
        (0..v.len()).collect()
    }
}

pub struct CentroidDistanceStrategy;
impl PostingLayoutStrategy for CentroidDistanceStrategy {
    fn reorder(&self, centroid: &[f32], v: &[Vec<f32>]) -> Vec<usize> {
        let mut idx: Vec<(usize, f32)> = (0..v.len())
            .map(|i| (i, sq_l2(&v[i], centroid)))
            .collect();
        idx.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap());
        idx.into_iter().map(|p| p.0).collect()
    }
}

pub struct MortonStrategy {
    pub cfg: MortonConfig,
}
impl PostingLayoutStrategy for MortonStrategy {
    fn reorder(&self, _c: &[f32], v: &[Vec<f32>]) -> Vec<usize> {
        let bbox = BBox::fit(v);
        let codes = morton_encode_batch(v, &bbox, self.cfg);
        let mut idx: Vec<(usize, u64)> = codes.into_iter().enumerate().collect();
        idx.sort_by_key(|p| p.1);
        idx.into_iter().map(|p| p.0).collect()
    }
}

#[inline]
fn sq_l2(a: &[f32], b: &[f32]) -> f32 {
    let mut s = 0.0_f32;
    for i in 0..a.len() {
        let d = a[i] - b[i];
        s += d * d;
    }
    s
}
