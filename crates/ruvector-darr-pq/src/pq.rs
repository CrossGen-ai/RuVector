//! Product Quantization on residuals, trained with mini-batch k-means per
//! subspace.  Supports encoding and ADC LUT construction.

use crate::sqr_l2;
use rand::seq::SliceRandom;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

/// Trained PQ codebook.  `m` subspaces of `sub_dim` each, 256 centroids each.
#[derive(Clone)]
pub struct PqCodebook {
    pub dim: usize,
    pub m: usize,
    pub sub_dim: usize,
    /// Flattened: m * 256 * sub_dim.
    pub centroids: Vec<f32>,
}

/// PQ codes: `m` bytes per vector, packed row-major (vec0_m0, vec0_m1, ...).
#[derive(Clone, Debug)]
pub struct PqCodes {
    pub m: usize,
    pub codes: Vec<u8>,
}

/// ADC lookup table for one query against one posting.
/// Shape: `m * 256` f32 entries; `lut[m * 256 + c]` = d(q_sub_m, centroid[m][c])^2.
pub struct AdcLut {
    pub m: usize,
    pub table: Vec<f32>,
}

impl PqCodebook {
    /// Train on a set of residual vectors.  `iters` k-means iterations per
    /// subspace.
    pub fn train(residuals: &[f32], dim: usize, m: usize, iters: usize, seed: u64) -> Self {
        assert_eq!(dim % m, 0, "dim must be divisible by m");
        let sub_dim = dim / m;
        let n = residuals.len() / dim;
        assert!(n >= 256, "need at least 256 training residuals; got {n}");
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let mut centroids = vec![0.0f32; m * 256 * sub_dim];
        // Train each subspace independently.
        let mut idx: Vec<usize> = (0..n).collect();
        for sub in 0..m {
            // init: pick 256 random distinct vectors' sub-slices.
            idx.shuffle(&mut rng);
            for c in 0..256 {
                let src = idx[c] * dim + sub * sub_dim;
                let dst = sub * 256 * sub_dim + c * sub_dim;
                centroids[dst..dst + sub_dim].copy_from_slice(&residuals[src..src + sub_dim]);
            }
            // Lloyd iterations.
            let mut assignment = vec![0u8; n];
            for _ in 0..iters {
                // assign
                for i in 0..n {
                    let v = &residuals[i * dim + sub * sub_dim..i * dim + sub * sub_dim + sub_dim];
                    let mut best = 0u8;
                    let mut best_d = f32::MAX;
                    for c in 0..256 {
                        let cs = sub * 256 * sub_dim + c * sub_dim;
                        let d = sqr_l2(v, &centroids[cs..cs + sub_dim]);
                        if d < best_d {
                            best_d = d;
                            best = c as u8;
                        }
                    }
                    assignment[i] = best;
                }
                // update
                let mut sums = vec![0.0f32; 256 * sub_dim];
                let mut counts = vec![0u32; 256];
                for i in 0..n {
                    let c = assignment[i] as usize;
                    counts[c] += 1;
                    let src = i * dim + sub * sub_dim;
                    let dst = c * sub_dim;
                    for j in 0..sub_dim {
                        sums[dst + j] += residuals[src + j];
                    }
                }
                for c in 0..256 {
                    let cs = sub * 256 * sub_dim + c * sub_dim;
                    if counts[c] > 0 {
                        let inv = 1.0 / counts[c] as f32;
                        for j in 0..sub_dim {
                            centroids[cs + j] = sums[c * sub_dim + j] * inv;
                        }
                    } else {
                        // revive: reseed from a random training vector.
                        let r = (rng.get_seed()[0] as usize + c) % n;
                        let src = r * dim + sub * sub_dim;
                        centroids[cs..cs + sub_dim]
                            .copy_from_slice(&residuals[src..src + sub_dim]);
                    }
                }
            }
        }
        Self {
            dim,
            m,
            sub_dim,
            centroids,
        }
    }

    /// Encode one residual to m bytes of PQ codes.
    pub fn encode_one(&self, r: &[f32], out: &mut [u8]) {
        debug_assert_eq!(r.len(), self.dim);
        debug_assert_eq!(out.len(), self.m);
        for sub in 0..self.m {
            let rv = &r[sub * self.sub_dim..(sub + 1) * self.sub_dim];
            let mut best = 0u8;
            let mut best_d = f32::MAX;
            for c in 0..256 {
                let cs = sub * 256 * self.sub_dim + c * self.sub_dim;
                let d = sqr_l2(rv, &self.centroids[cs..cs + self.sub_dim]);
                if d < best_d {
                    best_d = d;
                    best = c as u8;
                }
            }
            out[sub] = best;
        }
    }

    /// Encode N residuals.
    pub fn encode(&self, residuals: &[f32]) -> PqCodes {
        let n = residuals.len() / self.dim;
        let mut codes = vec![0u8; n * self.m];
        for i in 0..n {
            let r = &residuals[i * self.dim..(i + 1) * self.dim];
            self.encode_one(r, &mut codes[i * self.m..(i + 1) * self.m]);
        }
        PqCodes { m: self.m, codes }
    }

    /// Decode one PQ-coded vector back to full dim.
    pub fn decode_one(&self, code: &[u8], out: &mut [f32]) {
        debug_assert_eq!(code.len(), self.m);
        debug_assert_eq!(out.len(), self.dim);
        for sub in 0..self.m {
            let c = code[sub] as usize;
            let cs = sub * 256 * self.sub_dim + c * self.sub_dim;
            let dst = sub * self.sub_dim;
            out[dst..dst + self.sub_dim]
                .copy_from_slice(&self.centroids[cs..cs + self.sub_dim]);
        }
    }

    /// Build ADC lookup for a given (query - centroid) residual.
    pub fn build_lut(&self, q_resid: &[f32]) -> AdcLut {
        debug_assert_eq!(q_resid.len(), self.dim);
        let mut table = vec![0.0f32; self.m * 256];
        for sub in 0..self.m {
            let qs = &q_resid[sub * self.sub_dim..(sub + 1) * self.sub_dim];
            for c in 0..256 {
                let cs = sub * 256 * self.sub_dim + c * self.sub_dim;
                table[sub * 256 + c] = sqr_l2(qs, &self.centroids[cs..cs + self.sub_dim]);
            }
        }
        AdcLut { m: self.m, table }
    }

    /// Precompute projection of every codebook centroid onto a direction v.
    /// Returns a flat table of shape m*256 storing centroid_m[c] . v_m.
    pub fn project_centroids(&self, v: &[f32]) -> Vec<f32> {
        debug_assert_eq!(v.len(), self.dim);
        let mut out = vec![0.0f32; self.m * 256];
        for sub in 0..self.m {
            let vs = &v[sub * self.sub_dim..(sub + 1) * self.sub_dim];
            for c in 0..256 {
                let cs = sub * 256 * self.sub_dim + c * self.sub_dim;
                let mut s = 0.0f32;
                for j in 0..self.sub_dim {
                    s += self.centroids[cs + j] * vs[j];
                }
                out[sub * 256 + c] = s;
            }
        }
        out
    }
}

impl AdcLut {
    /// Compute ADC distance for one PQ-coded vector.
    #[inline]
    pub fn distance(&self, code: &[u8]) -> f32 {
        debug_assert_eq!(code.len(), self.m);
        let mut s = 0.0f32;
        for sub in 0..self.m {
            s += self.table[sub * 256 + code[sub] as usize];
        }
        s
    }
}
