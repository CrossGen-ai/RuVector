//! Dominant-Axis Residual Refinement for IVF-PQ (DARR-PQ).
//!
//! Standard IVF-PQ assigns each vector to a coarse centroid and encodes the
//! residual r = x - c with Product Quantization.  The ADC distance is fast but
//! loses accuracy along the *dominant* direction of the residual distribution
//! inside a posting -- the axis that carries the most reconstruction error.
//!
//! DARR-PQ pays one byte per vector to fix that:
//!
//!   * At build time, each posting P gets a unit eigenvector v_P of its
//!     residual covariance (power iteration).
//!   * Each vector x in P stores its exact projection a_x = (x - c_P) . v_P
//!     scalar-quantized to 8 bits over the posting's observed range.
//!   * At search time the PQ-ADC distance is corrected by replacing the
//!     PQ-decoded projection with the exact one.
//!
//! The crate ships three swappable search backends behind one trait so the
//! benchmark can compare them head-to-head on identical codes:
//!
//!   * [`search::BaselineAdc`]      -- plain IVF-PQ-ADC
//!   * [`search::NormAugmentedAdc`] -- + 1 byte per vector encoding ||r||^2
//!   * [`search::DarrAdc`]          -- + 1 byte per vector encoding a_x

pub mod darr;
pub mod ivf;
pub mod pq;
pub mod search;

pub use darr::{DarrPosting, DarrStats};
pub use ivf::{IvfIndex, Posting};
pub use pq::{AdcLut, PqCodebook, PqCodes};
pub use search::{BaselineAdc, DarrAdc, NormAugmentedAdc, SearchBackend, SearchResult};

/// Squared L2 distance between two slices of equal length.
#[inline]
pub fn sqr_l2(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let mut s = 0.0f32;
    for i in 0..a.len() {
        let d = a[i] - b[i];
        s += d * d;
    }
    s
}

/// Dot product.
#[inline]
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let mut s = 0.0f32;
    for i in 0..a.len() {
        s += a[i] * b[i];
    }
    s
}
