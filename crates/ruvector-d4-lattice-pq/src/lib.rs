//! D4 lattice product quantization.
//!
//! Standard product quantization (PQ) splits a d-dimensional vector into
//! m sub-vectors and runs Lloyd k-means on each subspace to build a 256-entry
//! codebook. Encoding then costs O(k · d_sub) per subvector — 1024 flops for
//! the usual d_sub=4, k=256 setting.
//!
//! The D4 lattice is the densest sphere packing in 4-D (Schläfli / checkerboard
//! lattice). For 4-D subspaces its closest-point algorithm (Conway & Sloane,
//! 1982) runs in a handful of ops — ~20× faster to encode than k-means PQ —
//! and the lattice's packing density of π²/16 gives lower reconstruction MSE
//! than the cubic grid Z^4 that scalar quantization implicitly uses.
//!
//! This crate ships three interchangeable 4-D sub-quantizers behind a single
//! trait and measures encode time, reconstruction MSE, and recall@10 under a
//! common asymmetric ADC search:
//!
//!   - `ScalarZ4`   — independent round-to-grid per coordinate (cubic lattice)
//!   - `LatticeD4`  — D4 closest-point via Conway-Sloane fast quantizer
//!   - `KMeansPq`   — Lloyd k-means, 256 centroids (classical PQ baseline)
//!
//! All three use ≤ 8 bits per subspace so the on-disk layout is identical and
//! the comparison is apples-to-apples.

pub mod d4;
pub mod codebook;
pub mod pq;
pub mod dataset;

pub use d4::{closest_d4_point, D4Point};
pub use codebook::{SubQuantizer, ScalarZ4, LatticeD4, KMeansPq};
pub use pq::{ProductQuantizer, PqStats};
pub use dataset::{synthetic_gaussian, recall_at_k};
