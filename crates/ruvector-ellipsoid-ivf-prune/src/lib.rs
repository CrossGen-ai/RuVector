//! Anisotropic bounding ellipsoids for IVF cell pruning.
//!
//! Given an IVF (Inverted File) index, each cell (posting list) is summarised
//! by a low-rank Mahalanobis ellipsoid built from the top-`r` principal axes
//! of the within-cell covariance plus a single scalar bounding the orthogonal
//! residual.  At query time, the anisotropic lower bound on the distance from
//! the query to any cell member is typically much tighter than the classical
//! spherical ball bound (`max(0, ||q-c|| - max_radius)`), which lets the
//! scanner skip whole posting lists the spherical bound would have visited.
//!
//! The pruning is sound: the bound is a *lower bound* on true distance, so
//! recall is identical to an IVF scan with no bound at all.  The win shows up
//! purely in work reduction (fewer full distance computations per query).

pub mod bound;
pub mod data;
pub mod ellipsoid;
pub mod index;

pub use bound::{CellBound, EllipsoidBound, SphericalBound};
pub use index::{IvfEllipsoidIndex, IvfStats, SearchConfig};
