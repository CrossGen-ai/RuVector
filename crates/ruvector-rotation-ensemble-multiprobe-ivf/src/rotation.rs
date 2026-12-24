//! Johnson–Lindenstrauss sketches built from signed Hadamard transforms.
//!
//! A `HadamardSketch` is a random linear map R^dim → R^target_dim built as
//! the first `target_dim` coordinates of  (1/sqrt(dim_pow2)) · H · D · P · x
//! zero-padded to the next power of two, where:
//!   * P is a random coordinate permutation,
//!   * D is a random ±1 diagonal,
//!   * H is the natural-order Walsh–Hadamard matrix of size dim_pow2.
//! The full DHP composition is an orthogonal map on R^dim_pow2 (Ailon–Chazelle
//! "fast JL"). Truncating to the first `target_dim` coordinates yields a
//! projection whose pairwise distances are preserved up to a 1 ± eps factor
//! with high probability when target_dim is large enough.
//!
//! For the rotation-ensemble multi-probe strategy, we use K independent
//! sketches (different seeds). Each sketch is an O(d log d) application
//! and no dense matrix is ever materialized.

use rand::Rng;
use rand_chacha::ChaCha12Rng;

#[derive(Clone)]
pub struct HadamardSketch {
    pub dim: usize,
    pub dim_pow2: usize,
    pub target_dim: usize,
    pub perm: Vec<usize>,
    pub signs: Vec<f32>,
}

#[allow(dead_code)]
pub type HadamardRotation = HadamardSketch;

impl HadamardSketch {
    /// Build a new sketch with target dimension `target_dim` (must satisfy
    /// 1 <= target_dim <= next_pow2(dim)).
    pub fn new(dim: usize, target_dim: usize, rng: &mut ChaCha12Rng) -> Self {
        let dim_pow2 = next_pow2(dim.max(1));
        assert!(target_dim >= 1 && target_dim <= dim_pow2);
        let mut perm: Vec<usize> = (0..dim_pow2).collect();
        for i in (1..dim_pow2).rev() {
            let j = rng.gen_range(0..=i);
            perm.swap(i, j);
        }
        let signs: Vec<f32> =
            (0..dim_pow2).map(|_| if rng.gen::<bool>() { 1.0 } else { -1.0 }).collect();
        Self { dim, dim_pow2, target_dim, perm, signs }
    }

    /// Apply the sketch to `v` (length `dim`) and return a Vec of length
    /// `target_dim`.
    pub fn transform(&self, v: &[f32]) -> Vec<f32> {
        assert_eq!(v.len(), self.dim);
        let mut buf = vec![0.0f32; self.dim_pow2];
        for i in 0..self.dim {
            let j = self.perm[i];
            buf[j] = v[i] * self.signs[j];
        }
        // In-place Walsh–Hadamard, natural order.
        let mut h = 1usize;
        while h < self.dim_pow2 {
            let mut i = 0;
            while i < self.dim_pow2 {
                for j in i..(i + h) {
                    let x = buf[j];
                    let y = buf[j + h];
                    buf[j] = x + y;
                    buf[j + h] = x - y;
                }
                i += h * 2;
            }
            h *= 2;
        }
        // Keep variance comparable: normalize so that E[|P x|^2] ≈ (target_dim/dim_pow2)·|x|^2,
        // then scale by sqrt(dim_pow2/target_dim) to get an unbiased estimator of |x|^2.
        let norm = 1.0f32 / (self.target_dim as f32).sqrt();
        for x in buf.iter_mut() {
            *x *= norm;
        }
        buf.truncate(self.target_dim);
        buf
    }
}

#[inline]
fn next_pow2(n: usize) -> usize {
    let mut p = 1usize;
    while p < n {
        p <<= 1;
    }
    p
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{l2_sq, seeded_rng};

    #[test]
    fn full_sketch_is_near_isometry() {
        // target_dim == dim_pow2 and dim is a power of two => exact isometry
        // up to a constant scale.
        let mut rng = seeded_rng(7);
        let sk = HadamardSketch::new(64, 64, &mut rng);
        let a: Vec<f32> = (0..64).map(|i| (i as f32 * 0.17).sin()).collect();
        let b: Vec<f32> = (0..64).map(|i| (i as f32 * 0.23).cos()).collect();
        let d_orig = l2_sq(&a, &b);
        let d_sk = l2_sq(&sk.transform(&a), &sk.transform(&b));
        // With target_dim=dim_pow2, the normalization is 1/sqrt(dim_pow2)
        // so distances come back exactly. Allow tiny FP slack.
        assert!(
            (d_orig - d_sk).abs() / d_orig < 1e-4,
            "{} vs {}",
            d_orig,
            d_sk
        );
    }

    #[test]
    fn truncated_sketch_is_unbiased_estimator() {
        // Average over many seeds: E[d_sk] ≈ d_orig.
        let dim = 128usize;
        let target = 32usize;
        let a: Vec<f32> = (0..dim).map(|i| ((i as f32) * 0.11).sin()).collect();
        let b: Vec<f32> = (0..dim).map(|i| ((i as f32) * 0.09).cos()).collect();
        let d_orig = l2_sq(&a, &b);
        let trials = 200usize;
        let mut acc = 0.0f32;
        for s in 0..trials {
            let mut rng = seeded_rng(1000 + s as u64);
            let sk = HadamardSketch::new(dim, target, &mut rng);
            acc += l2_sq(&sk.transform(&a), &sk.transform(&b));
        }
        let mean = acc / trials as f32;
        let rel = (mean - d_orig).abs() / d_orig;
        assert!(rel < 0.08, "biased estimator: mean={} orig={} rel={}", mean, d_orig, rel);
    }
}
