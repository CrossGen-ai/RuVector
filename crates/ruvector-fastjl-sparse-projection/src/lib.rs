//! FastJL + sparse random projection for pre-rotation and dim-reduction.
//!
//! Three `JLProjector` implementations are shipped behind one trait so
//! downstream ANN indexers (IVF, PQ, HNSW) can swap backends without
//! changing call sites:
//!
//! * [`DenseGaussianJL`] — classical Johnson–Lindenstrauss projection with
//!   i.i.d. N(0, 1/k) entries. O(d*k) per projection, no structure.
//! * [`SparseAchlioptasJL`] — Achlioptas (2001/2003): entries ±√(3/k) with
//!   prob 1/6 each and 0 with prob 2/3.  Only ~k*d/3 nonzeros, so ~3x
//!   faster than dense while preserving (1±ε) distances.
//! * [`FastJL`] — Ailon-Chazelle FastJL: diagonal Rademacher ∘ Walsh-Hadamard
//!   ∘ sparse Gaussian sampling.  O(d log d + k log d) when projecting one
//!   vector.  Hadamard pre-conditioning spreads mass so the sparse row can
//!   use a tiny expected support without clobbering heavy coordinates.
//!
//! All three return a projected `Vec<f32>` of length `k`.  Expected norm
//! preservation is (1±ε) with k = O(log n / ε²).  See the ADR and the
//! research write-up for the exact Lemma 1.1 bound used here.

pub mod dense;
pub mod sparse_achlioptas;
pub mod fastjl;

pub use dense::DenseGaussianJL;
pub use sparse_achlioptas::SparseAchlioptasJL;
pub use fastjl::FastJL;

/// A JL-style random projector: input dimension `d`, output dimension `k`.
///
/// Implementations are seeded (reproducible) and MUST be deterministic
/// once constructed: `project` on the same input returns the same output.
pub trait JLProjector {
    /// Input (ambient) dimension.
    fn in_dim(&self) -> usize;
    /// Output (sketch) dimension.
    fn out_dim(&self) -> usize;
    /// Project a single `d`-vector into `k`-space.  Panics if `x.len() != in_dim()`.
    fn project(&self, x: &[f32]) -> Vec<f32>;
    /// Short identifying name, used in benchmark prints.
    fn name(&self) -> &'static str;
}

/// Pairwise squared distance between two equal-length vectors.
#[inline]
pub fn sq_dist(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let mut s = 0.0f32;
    for i in 0..a.len() {
        let d = a[i] - b[i];
        s += d * d;
    }
    s
}

/// Round `x` up to the smallest power of two >= x.  Used for Hadamard padding.
#[inline]
pub fn next_pow2(x: usize) -> usize {
    let mut p = 1;
    while p < x { p <<= 1; }
    p
}
