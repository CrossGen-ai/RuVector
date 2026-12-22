//! Product Quantizer: M subspaces, each with its own k-means codebook.
//! Supports Asymmetric Distance Computation (ADC) via a precomputed
//! query-to-centroid LUT.

use crate::math::{kmeans, l2_sq_strided, Rng};

#[derive(Clone)]
pub struct ProductQuantizer {
    pub d: usize,
    pub m: usize,       // number of subspaces
    pub ds: usize,      // d / m
    pub ks: usize,      // centroids per subspace (usually 256)
    /// Codebooks laid out contiguously: m sub-codebooks, each `ks * ds` f32.
    pub codebooks: Vec<f32>,
}

impl ProductQuantizer {
    /// Train M independent sub-codebooks via Lloyd k-means.
    pub fn train(
        data: &[f32],
        n: usize,
        d: usize,
        m: usize,
        ks: usize,
        iters: usize,
        seed: u64,
    ) -> Self {
        assert_eq!(d % m, 0, "d must be divisible by m");
        let ds = d / m;
        let mut codebooks = vec![0.0f32; m * ks * ds];
        for sub in 0..m {
            // Extract subspace
            let mut sub_data = vec![0.0f32; n * ds];
            for i in 0..n {
                for j in 0..ds {
                    sub_data[i * ds + j] = data[i * d + sub * ds + j];
                }
            }
            let (cb, _) = kmeans(&sub_data, n, ds, ks, iters, seed ^ (sub as u64).wrapping_mul(0x51a1));
            codebooks[sub * ks * ds..(sub + 1) * ks * ds].copy_from_slice(&cb);
        }
        Self { d, m, ds, ks, codebooks }
    }

    /// Encode a single vector `x` of length `d` into `m` byte codes (ks <= 256).
    pub fn encode(&self, x: &[f32], out: &mut [u8]) {
        debug_assert_eq!(x.len(), self.d);
        debug_assert_eq!(out.len(), self.m);
        for sub in 0..self.m {
            let cb_base = sub * self.ks * self.ds;
            let x_base = sub * self.ds;
            let mut best = 0u8;
            let mut bd = f32::INFINITY;
            for c in 0..self.ks {
                let cent = &self.codebooks[cb_base + c * self.ds..cb_base + (c + 1) * self.ds];
                let xs = &x[x_base..x_base + self.ds];
                let mut s = 0.0f32;
                for j in 0..self.ds {
                    let d_ = xs[j] - cent[j];
                    s += d_ * d_;
                }
                if s < bd {
                    bd = s;
                    best = c as u8;
                }
            }
            out[sub] = best;
        }
    }

    pub fn encode_batch(&self, data: &[f32], n: usize) -> Vec<u8> {
        let mut out = vec![0u8; n * self.m];
        for i in 0..n {
            self.encode(&data[i * self.d..(i + 1) * self.d], &mut out[i * self.m..(i + 1) * self.m]);
        }
        out
    }

    /// Build ADC lookup table: shape `[m, ks]` of squared distances
    /// from the query to each centroid of each subspace.
    pub fn adc_lut(&self, query: &[f32]) -> Vec<f32> {
        debug_assert_eq!(query.len(), self.d);
        let mut lut = vec![0.0f32; self.m * self.ks];
        for sub in 0..self.m {
            let cb_base = sub * self.ks * self.ds;
            let q_base = sub * self.ds;
            for c in 0..self.ks {
                let cent = &self.codebooks[cb_base + c * self.ds..cb_base + (c + 1) * self.ds];
                let mut s = 0.0f32;
                for j in 0..self.ds {
                    let d_ = query[q_base + j] - cent[j];
                    s += d_ * d_;
                }
                lut[sub * self.ks + c] = s;
            }
        }
        lut
    }

    /// Sum ADC distances across M subspaces for a given byte-code row.
    #[inline]
    pub fn adc_distance(&self, lut: &[f32], code: &[u8]) -> f32 {
        let mut s = 0.0f32;
        for sub in 0..self.m {
            s += lut[sub * self.ks + code[sub] as usize];
        }
        s
    }

    /// Memory footprint of the codebooks in bytes.
    pub fn codebook_bytes(&self) -> usize {
        self.codebooks.len() * 4
    }
}

/// Reconstruct a vector from its code (for recall measurement).
pub fn pq_reconstruct(pq: &ProductQuantizer, code: &[u8], out: &mut [f32]) {
    for sub in 0..pq.m {
        let c = code[sub] as usize;
        let cb_base = sub * pq.ks * pq.ds;
        let x_base = sub * pq.ds;
        for j in 0..pq.ds {
            out[x_base + j] = pq.codebooks[cb_base + c * pq.ds + j];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::Rng;

    #[test]
    fn pq_round_trip_reduces_error() {
        let d = 32;
        let n = 1000;
        let mut rng = Rng::new(42);
        let mut data = vec![0.0f32; n * d];
        for v in &mut data {
            *v = rng.gauss();
        }
        let pq = ProductQuantizer::train(&data, n, d, 8, 16, 8, 123);
        let codes = pq.encode_batch(&data, n);

        // Reconstructed MSE should be less than the variance of random codes.
        let mut recon_mse = 0.0;
        for i in 0..n {
            let mut recon = vec![0.0f32; d];
            pq_reconstruct(&pq, &codes[i * pq.m..(i + 1) * pq.m], &mut recon);
            for j in 0..d {
                let e = data[i * d + j] - recon[j];
                recon_mse += e * e;
            }
        }
        recon_mse /= (n * d) as f32;

        // Random baseline: squared distance to a random centroid per sub.
        let mut random_mse = 0.0;
        for i in 0..n {
            let fake = vec![0u8; pq.m];
            let mut recon = vec![0.0f32; d];
            pq_reconstruct(&pq, &fake, &mut recon);
            for j in 0..d {
                let e = data[i * d + j] - recon[j];
                random_mse += e * e;
            }
        }
        random_mse /= (n * d) as f32;

        assert!(recon_mse < random_mse, "PQ should beat trivial random: {} vs {}", recon_mse, random_mse);
    }
}
