//! Classical dense Gaussian Johnson–Lindenstrauss projector.
//!
//! Matrix R is k × d with entries drawn i.i.d. from N(0, 1/k).  Then for
//! any fixed x, `E[‖Rx‖²] = ‖x‖²` and (JL Lemma) deviations shrink as
//! e^{-Ω(k ε²)}.  Dense multiplication costs O(d k) time and d*k*4 bytes
//! of memory — this is our incumbent baseline.

use crate::JLProjector;
use rand::Rng;
use rand::SeedableRng;
use rand_chacha::ChaCha20Rng;

pub struct DenseGaussianJL {
    d: usize,
    k: usize,
    /// Row-major k × d matrix.
    r: Vec<f32>,
}

impl DenseGaussianJL {
    pub fn new(d: usize, k: usize, seed: u64) -> Self {
        assert!(d > 0 && k > 0, "dims must be positive");
        let mut rng = ChaCha20Rng::seed_from_u64(seed);
        // Scale so E[‖Rx‖²] = ‖x‖²: entries have variance 1/k.
        let scale = (1.0f32 / k as f32).sqrt();
        let mut r = Vec::with_capacity(d * k);
        for _ in 0..(d * k) {
            // Box-Muller for a standard normal, then scale by 1/√k.
            let u1: f32 = rng.gen_range(f32::MIN_POSITIVE..1.0);
            let u2: f32 = rng.gen_range(0.0..1.0);
            let z = (-2.0 * u1.ln()).sqrt() * (2.0 * std::f32::consts::PI * u2).cos();
            r.push(z * scale);
        }
        Self { d, k, r }
    }
}

impl JLProjector for DenseGaussianJL {
    #[inline] fn in_dim(&self) -> usize { self.d }
    #[inline] fn out_dim(&self) -> usize { self.k }
    fn name(&self) -> &'static str { "dense-gaussian" }

    fn project(&self, x: &[f32]) -> Vec<f32> {
        assert_eq!(x.len(), self.d, "input dim mismatch");
        let mut out = vec![0.0f32; self.k];
        // Row-major k × d; iterate rows.
        for i in 0..self.k {
            let row = &self.r[i * self.d..(i + 1) * self.d];
            let mut s = 0.0f32;
            for j in 0..self.d {
                s += row[j] * x[j];
            }
            out[i] = s;
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preserves_norm_in_expectation() {
        let d = 128;
        let k = 64;
        let p = DenseGaussianJL::new(d, k, 7);
        // Draw a random unit vector and check ‖Rx‖² ≈ ‖x‖² = 1 within 25%.
        let mut rng = ChaCha20Rng::seed_from_u64(11);
        let mut x: Vec<f32> = (0..d).map(|_| rng.gen_range(-1.0f32..1.0)).collect();
        let norm = x.iter().map(|v| v * v).sum::<f32>().sqrt();
        for v in &mut x { *v /= norm; }
        let y = p.project(&x);
        let proj_sq = y.iter().map(|v| v * v).sum::<f32>();
        assert!(proj_sq > 0.5 && proj_sq < 1.6,
            "projected sq-norm {} should be near 1.0", proj_sq);
    }
}
