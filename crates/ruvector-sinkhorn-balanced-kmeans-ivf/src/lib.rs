//! Sinkhorn-balanced k-means IVF.
//!
//! Compares three IVF partitioners on the same synthetic data:
//!   1. Vanilla Lloyd's k-means (hard assignment, unbalanced)
//!   2. Spherical k-means (cosine-space, still unbalanced)
//!   3. Sinkhorn-balanced k-means (entropy-regularized OT, near-equal lists)
//!
//! The Sinkhorn variant replaces the hard argmin assignment step with an
//! entropy-regularized optimal transport plan between points and centroids
//! under a uniform capacity marginal. Iterating Sinkhorn-Knopp scaling until
//! convergence yields a doubly-stochastic transport matrix; we then project
//! to the nearest hard assignment that respects per-centroid capacity via a
//! greedy row-max with capacity filling.
//!
//! The payoff: posting lists are near-equal, so p99 scan latency drops and
//! SIMD batching stays fully utilized.

#![forbid(unsafe_code)]
#![deny(missing_docs)]

pub mod data;
pub mod kmeans;
pub mod sinkhorn;
pub mod ivf;
pub mod metrics;

pub use data::{Dataset, DatasetSpec};
pub use ivf::{Ivf, IvfBuildStats, SearchResult, Variant};
pub use metrics::{BuildReport, QueryReport};

/// Squared L2 distance between two equal-length slices.
#[inline]
pub fn sq_l2(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let mut s = 0.0f32;
    for i in 0..a.len() {
        let d = a[i] - b[i];
        s += d * d;
    }
    s
}

/// L2-normalize a vector in place. No-op for zero vectors.
#[inline]
pub fn l2_normalize(v: &mut [f32]) {
    let mut s = 0.0f32;
    for &x in v.iter() {
        s += x * x;
    }
    let n = s.sqrt();
    if n > 1e-12 {
        let inv = 1.0 / n;
        for x in v.iter_mut() {
            *x *= inv;
        }
    }
}
