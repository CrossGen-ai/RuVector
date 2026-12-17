//! Sparse Achlioptas ±1/0 JL projector.
//!
//! R_{ij} = √(3/k) with prob 1/6, −√(3/k) with prob 1/6, 0 with prob 2/3.
//! Expected 2d/3 zeros per row, so one projection costs ~d*k/3 mul-adds
//! instead of d*k — and zeros collapse into a signed index list, so no
//! multiplication happens at all.  Still a (1±ε) JL embedding (Achlioptas,
//! JCSS 66 2003).

use crate::JLProjector;
use rand::Rng;
use rand::SeedableRng;
use rand_chacha::ChaCha20Rng;

/// Row representation: lists of input indices with positive and negative sign.
struct Row {
    pos: Vec<u32>,
    neg: Vec<u32>,
}

pub struct SparseAchlioptasJL {
    d: usize,
    k: usize,
    scale: f32,
    rows: Vec<Row>,
}

impl SparseAchlioptasJL {
    pub fn new(d: usize, k: usize, seed: u64) -> Self {
        assert!(d > 0 && k > 0, "dims must be positive");
        let mut rng = ChaCha20Rng::seed_from_u64(seed);
        let scale = (3.0f32 / k as f32).sqrt();
        let mut rows = Vec::with_capacity(k);
        for _ in 0..k {
            let mut pos = Vec::new();
            let mut neg = Vec::new();
            for j in 0..d {
                let u: f32 = rng.gen_range(0.0..1.0);
                if u < 1.0 / 6.0 {
                    pos.push(j as u32);
                } else if u < 2.0 / 6.0 {
                    neg.push(j as u32);
                }
            }
            rows.push(Row { pos, neg });
        }
        Self { d, k, scale, rows }
    }

    /// Total number of structural non-zeros across R.  Diagnostic only.
    pub fn nnz(&self) -> usize {
        self.rows.iter().map(|r| r.pos.len() + r.neg.len()).sum()
    }
}

impl JLProjector for SparseAchlioptasJL {
    #[inline] fn in_dim(&self) -> usize { self.d }
    #[inline] fn out_dim(&self) -> usize { self.k }
    fn name(&self) -> &'static str { "sparse-achlioptas" }

    fn project(&self, x: &[f32]) -> Vec<f32> {
        assert_eq!(x.len(), self.d, "input dim mismatch");
        let mut out = vec![0.0f32; self.k];
        for (i, row) in self.rows.iter().enumerate() {
            let mut s = 0.0f32;
            for &j in &row.pos { s += x[j as usize]; }
            for &j in &row.neg { s -= x[j as usize]; }
            out[i] = s * self.scale;
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sparsity_near_one_third() {
        let d = 4096;
        let k = 128;
        let p = SparseAchlioptasJL::new(d, k, 42);
        let nnz = p.nnz();
        let expected = d * k / 3;
        // Within 10% of theoretical density 1/3.
        let lo = expected - expected / 10;
        let hi = expected + expected / 10;
        assert!(nnz >= lo && nnz <= hi,
            "nnz {} should be near {} ({}..{})", nnz, expected, lo, hi);
    }

    #[test]
    fn preserves_norm_in_expectation() {
        let d = 256;
        let k = 128;
        let p = SparseAchlioptasJL::new(d, k, 3);
        let mut rng = ChaCha20Rng::seed_from_u64(99);
        let mut x: Vec<f32> = (0..d).map(|_| rng.gen_range(-1.0f32..1.0)).collect();
        let norm = x.iter().map(|v| v * v).sum::<f32>().sqrt();
        for v in &mut x { *v /= norm; }
        let y = p.project(&x);
        let proj_sq = y.iter().map(|v| v * v).sum::<f32>();
        assert!(proj_sq > 0.5 && proj_sq < 1.6, "proj_sq {} ~ 1", proj_sq);
    }
}
