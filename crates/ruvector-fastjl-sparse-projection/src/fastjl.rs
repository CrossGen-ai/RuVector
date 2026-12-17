//! Ailon–Chazelle FastJL transform.
//!
//! Projects as `P · H · D · x` where:
//!   * D is a d × d diagonal Rademacher (±1) matrix.
//!   * H is the d × d Walsh–Hadamard transform (d padded to next power of 2).
//!   * P is a sparse k × d matrix of i.i.d. N(0, 1/q) entries with prob q,
//!     zero otherwise, where q ≈ Θ((log² n)/d) in theory.  In this PoC we
//!     let the caller pick `sparsity` (expected fraction of non-zeros per
//!     row); 0.1 is a good default for practical dims.
//!
//! The Hadamard step costs O(d log d), pre-conditions x so no single
//! coordinate carries disproportionate mass (with prob 1-1/n), and then
//! the sparse P can safely sample a tiny fraction of coordinates and still
//! give a (1±ε) JL embedding (Ailon & Chazelle, SICOMP 2009).
//!
//! Because Hadamard requires power-of-two `d`, we transparently pad with
//! zeros to `d_pad = next_pow2(d)` and project from there.

use crate::{next_pow2, JLProjector};
use rand::Rng;
use rand::SeedableRng;
use rand_chacha::ChaCha20Rng;

struct SparseEntry { col: u32, val: f32 }

pub struct FastJL {
    d: usize,
    d_pad: usize,
    k: usize,
    /// ±1 diagonal; length d_pad, zero-padded beyond d.
    diag: Vec<i8>,
    /// Sparse projection rows into padded space; each row has a list of (col, val).
    p_rows: Vec<Vec<SparseEntry>>,
}

impl FastJL {
    /// `sparsity` is the expected fraction of non-zeros per row of P (in (0, 1]).
    pub fn new(d: usize, k: usize, sparsity: f32, seed: u64) -> Self {
        assert!(d > 0 && k > 0, "dims must be positive");
        assert!(sparsity > 0.0 && sparsity <= 1.0, "sparsity in (0, 1]");
        let d_pad = next_pow2(d);
        let mut rng = ChaCha20Rng::seed_from_u64(seed);
        let diag: Vec<i8> = (0..d_pad)
            .map(|i| if i < d { if rng.gen::<bool>() { 1 } else { -1 } } else { 0 })
            .collect();

        // Each P[i,j] ~ N(0, σ²) w.p. q, else 0, where σ² is picked so
        // E[‖P H D x‖²] = ‖x‖².  Since H is unnormalized Walsh–Hadamard,
        // ‖H D x‖² = d_pad * ‖x‖² for any x (D is ±1 on the non-pad
        // positions, 0 elsewhere).  Then E[‖Py‖²] = k · q · σ² · ‖y‖², so
        // σ² = 1 / (k · q · d_pad).
        let q = sparsity;
        let entry_std = (1.0f32 / (q * k as f32 * d_pad as f32)).sqrt();

        let mut p_rows = Vec::with_capacity(k);
        for _ in 0..k {
            let mut row = Vec::new();
            for j in 0..d_pad {
                let u: f32 = rng.gen_range(0.0..1.0);
                if u < q {
                    // Standard-normal via Box–Muller.
                    let u1: f32 = rng.gen_range(f32::MIN_POSITIVE..1.0);
                    let u2: f32 = rng.gen_range(0.0..1.0);
                    let z = (-2.0 * u1.ln()).sqrt() * (2.0 * std::f32::consts::PI * u2).cos();
                    row.push(SparseEntry { col: j as u32, val: z * entry_std });
                }
            }
            p_rows.push(row);
        }
        Self { d, d_pad, k, diag, p_rows }
    }

    /// Diagnostic: total non-zeros in the sparse P.
    pub fn nnz(&self) -> usize { self.p_rows.iter().map(|r| r.len()).sum() }

    /// In-place Walsh–Hadamard transform on a buffer of length d_pad (power of 2).
    /// Not normalized; caller folds the 1/√d_pad factor into the projection scale.
    fn hadamard_inplace(buf: &mut [f32]) {
        let n = buf.len();
        debug_assert!(n.is_power_of_two());
        let mut h = 1usize;
        while h < n {
            let mut i = 0usize;
            while i < n {
                for j in i..(i + h) {
                    let a = buf[j];
                    let b = buf[j + h];
                    buf[j] = a + b;
                    buf[j + h] = a - b;
                }
                i += h * 2;
            }
            h *= 2;
        }
    }
}

impl JLProjector for FastJL {
    #[inline] fn in_dim(&self) -> usize { self.d }
    #[inline] fn out_dim(&self) -> usize { self.k }
    fn name(&self) -> &'static str { "fastjl" }

    fn project(&self, x: &[f32]) -> Vec<f32> {
        assert_eq!(x.len(), self.d, "input dim mismatch");
        // 1. y = D * x  (padded).
        let mut y = vec![0.0f32; self.d_pad];
        for i in 0..self.d {
            y[i] = x[i] * self.diag[i] as f32;
        }
        // 2. y = H * y (Walsh-Hadamard, unnormalized).
        Self::hadamard_inplace(&mut y);
        // 3. out = P * y  (sparse).
        let mut out = vec![0.0f32; self.k];
        for (i, row) in self.p_rows.iter().enumerate() {
            let mut s = 0.0f32;
            for e in row {
                s += e.val * y[e.col as usize];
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
    fn hadamard_self_inverse() {
        let mut v = vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        FastJL::hadamard_inplace(&mut v);
        // H * e_0 = (1,1,1,1,1,1,1,1).
        for x in &v { assert!((x - 1.0).abs() < 1e-6); }
        FastJL::hadamard_inplace(&mut v);
        // H * H * e_0 = 8 * e_0.
        assert!((v[0] - 8.0).abs() < 1e-5);
        for i in 1..8 { assert!(v[i].abs() < 1e-5); }
    }

    #[test]
    fn preserves_norm_in_expectation() {
        let d = 256;
        let k = 128;
        let p = FastJL::new(d, k, 0.2, 5);
        let mut rng = ChaCha20Rng::seed_from_u64(41);
        let mut x: Vec<f32> = (0..d).map(|_| rng.gen_range(-1.0f32..1.0)).collect();
        let norm = x.iter().map(|v| v * v).sum::<f32>().sqrt();
        for v in &mut x { *v /= norm; }
        let y = p.project(&x);
        let proj_sq = y.iter().map(|v| v * v).sum::<f32>();
        assert!(proj_sq > 0.4 && proj_sq < 1.8,
            "proj_sq {} should be ~1 within variance", proj_sq);
    }

    #[test]
    fn non_power_of_two_dim_ok() {
        // d = 100 pads to 128.
        let p = FastJL::new(100, 32, 0.3, 17);
        assert_eq!(p.d_pad, 128);
        let x = vec![0.1f32; 100];
        let y = p.project(&x);
        assert_eq!(y.len(), 32);
    }
}
