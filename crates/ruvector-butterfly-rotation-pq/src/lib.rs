//! Butterfly-network orthogonal rotations for cheap PQ preprocessing.
//!
//! Standard OPQ (Optimized Product Quantization) multiplies vectors by a dense
//! learned orthogonal matrix `R` before PQ encoding. That costs O(d^2) time and
//! storage, which is heavy for d >= 1024.
//!
//! Butterfly rotations replace the dense matrix with log2(d) layers of
//! disjoint 2x2 Givens rotations. Each layer touches every coordinate exactly
//! once, so one pass is O(d). log2(d) passes give O(d log d) time and O(d log d)
//! storage — orders of magnitude cheaper than OPQ for d >= 256.
//!
//! The angle at each node is learned (here, random ±theta from a seeded RNG)
//! and the result is still a proper orthogonal matrix, so distances are
//! preserved and PQ reconstruction error is the only loss.

pub mod butterfly;
pub mod pq;
pub mod dataset;

pub use butterfly::{Butterfly, RotationKind};
pub use pq::{ProductQuantizer, PqConfig};
pub use dataset::{synthetic_anisotropic, synthetic_with_variance, recall_at_k, VariancePattern};
