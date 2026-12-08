//! Butterfly orthogonal rotations in O(d log d).

use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;

/// Which kind of rotation to apply at each butterfly node.
#[derive(Copy, Clone, Debug)]
pub enum RotationKind {
    /// Identity — no rotation. Baseline for comparison.
    Identity,
    /// Walsh-Hadamard: fixed 2x2 blocks of `[[1,1],[1,-1]]/sqrt(2)`.
    /// Equivalent to the Fast Walsh-Hadamard Transform, O(d log d), no RNG.
    Hadamard,
    /// Learned Givens rotations with per-node angles drawn from a seeded RNG.
    Butterfly,
}

/// Butterfly rotation network: `layers` passes of disjoint 2x2 rotations.
///
/// For dimension `d` (must be a power of two), layer `l` pairs each coordinate
/// `i` with `i XOR (1 << l)`. After `log2(d)` layers every coordinate has mixed
/// with every other, producing a dense orthogonal transform in O(d log d).
pub struct Butterfly {
    pub dim: usize,
    pub kind: RotationKind,
    /// Per-layer, per-pair cosines. Shape: `[log2(d)][d/2]`.
    cos: Vec<Vec<f32>>,
    /// Per-layer, per-pair sines.
    sin: Vec<Vec<f32>>,
}

impl Butterfly {
    /// Build a new butterfly network.
    ///
    /// `dim` must be a power of two.
    /// `seed` seeds the RNG for `RotationKind::Butterfly`; ignored otherwise.
    pub fn new(dim: usize, kind: RotationKind, seed: u64) -> Self {
        assert!(dim.is_power_of_two(), "dim must be a power of two");
        let layers = dim.trailing_zeros() as usize;
        let pairs_per_layer = dim / 2;

        let (cos, sin) = match kind {
            RotationKind::Identity => {
                let c = vec![vec![1.0; pairs_per_layer]; layers];
                let s = vec![vec![0.0; pairs_per_layer]; layers];
                (c, s)
            }
            RotationKind::Hadamard => {
                // 2x2 Hadamard: [[1,1],[1,-1]]/sqrt(2) = rotation by -pi/4.
                let inv_sqrt2 = 1.0 / (2.0_f32).sqrt();
                let c = vec![vec![inv_sqrt2; pairs_per_layer]; layers];
                let s = vec![vec![inv_sqrt2; pairs_per_layer]; layers];
                (c, s)
            }
            RotationKind::Butterfly => {
                let mut rng = ChaCha8Rng::seed_from_u64(seed);
                let mut c = Vec::with_capacity(layers);
                let mut s = Vec::with_capacity(layers);
                for _ in 0..layers {
                    let mut cl = Vec::with_capacity(pairs_per_layer);
                    let mut sl = Vec::with_capacity(pairs_per_layer);
                    for _ in 0..pairs_per_layer {
                        // Random angle in (-pi/2, pi/2).
                        let theta: f32 = rng.gen_range(-std::f32::consts::FRAC_PI_2
                            ..std::f32::consts::FRAC_PI_2);
                        cl.push(theta.cos());
                        sl.push(theta.sin());
                    }
                    c.push(cl);
                    s.push(sl);
                }
                (c, s)
            }
        };

        Butterfly { dim, kind, cos, sin }
    }

    /// Apply the butterfly rotation in place.
    ///
    /// `x` must have length `self.dim`. Runs in O(d log d).
    pub fn apply(&self, x: &mut [f32]) {
        assert_eq!(x.len(), self.dim);
        let layers = self.cos.len();
        for l in 0..layers {
            let stride = 1usize << l;
            let cos_l = &self.cos[l];
            let sin_l = &self.sin[l];
            // Pair index p enumerates the d/2 pairs in layer l.
            // The pair (i, j) with j = i XOR stride is at positions
            // (block*2*stride + off, block*2*stride + off + stride).
            let mut p = 0usize;
            let mut i = 0usize;
            while i < self.dim {
                for off in 0..stride {
                    let a = i + off;
                    let b = a + stride;
                    let xa = x[a];
                    let xb = x[b];
                    let c = cos_l[p];
                    let s = sin_l[p];
                    x[a] = c * xa - s * xb;
                    x[b] = s * xa + c * xb;
                    p += 1;
                }
                i += 2 * stride;
            }
            debug_assert_eq!(p, self.dim / 2);
        }
    }

    /// Apply to a batch; returns a new owned matrix in row-major order.
    pub fn apply_batch(&self, xs: &[f32], n: usize) -> Vec<f32> {
        assert_eq!(xs.len(), n * self.dim);
        let mut out = xs.to_vec();
        for i in 0..n {
            let row = &mut out[i * self.dim..(i + 1) * self.dim];
            self.apply(row);
        }
        out
    }

    /// Number of scalar ops (muls + adds) per vector. For comparison vs OPQ.
    pub fn flops_per_vec(&self) -> usize {
        // 6 flops per 2x2 rotation (4 muls + 2 adds in the rewritten form,
        // but conservatively 6 with the subtract). log2(d) layers, d/2 pairs.
        let layers = self.cos.len();
        6 * (self.dim / 2) * layers
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn norm(x: &[f32]) -> f32 {
        x.iter().map(|v| v * v).sum::<f32>().sqrt()
    }

    #[test]
    fn preserves_norm_butterfly() {
        let b = Butterfly::new(64, RotationKind::Butterfly, 42);
        let mut x: Vec<f32> = (0..64).map(|i| (i as f32).sin()).collect();
        let n0 = norm(&x);
        b.apply(&mut x);
        let n1 = norm(&x);
        assert!((n0 - n1).abs() < 1e-4, "norm drift: {} -> {}", n0, n1);
    }

    #[test]
    fn preserves_norm_hadamard() {
        let b = Butterfly::new(128, RotationKind::Hadamard, 0);
        let mut x: Vec<f32> = (0..128).map(|i| (i as f32 * 0.37).cos()).collect();
        let n0 = norm(&x);
        b.apply(&mut x);
        let n1 = norm(&x);
        assert!((n0 - n1).abs() < 1e-3, "norm drift: {} -> {}", n0, n1);
    }

    #[test]
    fn identity_is_identity() {
        let b = Butterfly::new(32, RotationKind::Identity, 0);
        let x0: Vec<f32> = (0..32).map(|i| i as f32).collect();
        let mut x = x0.clone();
        b.apply(&mut x);
        for (a, b) in x0.iter().zip(x.iter()) {
            assert!((a - b).abs() < 1e-6);
        }
    }

    #[test]
    fn preserves_pairwise_distance() {
        let b = Butterfly::new(256, RotationKind::Butterfly, 7);
        let mut a: Vec<f32> = (0..256).map(|i| (i as f32 * 0.11).sin()).collect();
        let mut c: Vec<f32> = (0..256).map(|i| (i as f32 * 0.09).cos()).collect();
        let d0: f32 = a.iter().zip(c.iter()).map(|(x, y)| (x - y).powi(2)).sum();
        b.apply(&mut a);
        b.apply(&mut c);
        let d1: f32 = a.iter().zip(c.iter()).map(|(x, y)| (x - y).powi(2)).sum();
        let rel = (d0 - d1).abs() / d0.max(1e-9);
        assert!(rel < 1e-3, "distance drift: {} -> {} (rel {})", d0, d1, rel);
    }
}
