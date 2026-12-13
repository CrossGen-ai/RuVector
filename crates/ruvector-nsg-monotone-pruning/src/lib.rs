//! NSG (Navigating Spreading-out Graph) with MRNG monotone neighbor pruning.
//!
//! Three graph backends implement one trait so callers can A/B them on the
//! same dataset. All distance work is plain scalar f32 to keep the baseline
//! portable; the win here is *graph topology*, not SIMD.
//!
//! * [`Flat`]       — brute-force reference search (recall = 1.0, slow).
//! * [`NsgGraph`]   — MRNG-pruned, bounded out-degree R, fixed navigator.
//!
//! Build parameters mirror Fu et al. 2019 "Fast Approximate Nearest
//! Neighbor Search With The Navigating Spreading-out Graph":
//!
//! * `l_build`  — candidate pool size during construction (≥ R).
//! * `r_max`    — max out-degree after MRNG pruning.
//! * `l_search` — beam width during query (≥ k).

pub mod flat;
pub mod graph;
pub mod nsg;

pub use flat::Flat;
pub use graph::{AnnIndex, BuildParams, Point};
pub use nsg::{NsgGraph, NsgParams};

/// Squared L2 distance. Scalar, portable, no unsafe.
#[inline]
pub fn l2_sq(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let mut s = 0.0f32;
    for i in 0..a.len() {
        let d = a[i] - b[i];
        s += d * d;
    }
    s
}
