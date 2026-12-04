//! Minimal Product Quantizer used to drive the codecs honestly.
//!
//! We train M independent 256-centroid k-means (Lloyd, ~5 iters is enough for
//! benchmark purposes — we care about realistic usage *skew*, not optimal
//! quantization error). The trainer intentionally seeds centroids with the
//! first K vectors in each subspace, so a skewed training set yields a
//! skewed centroid-usage histogram, which is exactly what entropy coding
//! exploits.

use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

pub struct Pq {
    pub m: usize,
    pub dsub: usize,
    pub k: usize,
    /// [m * k * dsub] flat.
    pub centroids: Vec<f32>,
}

impl Pq {
    pub fn train(data: &[f32], dim: usize, m: usize, k: usize, iters: usize) -> Self {
        assert_eq!(dim % m, 0);
        let dsub = dim / m;
        let n = data.len() / dim;
        let mut centroids = vec![0.0f32; m * k * dsub];

        for mi in 0..m {
            // Seed centroids from first K vectors' slice m.
            for ki in 0..k {
                let src = ki * dim + mi * dsub;
                let dst = (mi * k + ki) * dsub;
                centroids[dst..dst + dsub].copy_from_slice(&data[src..src + dsub]);
            }
            // Lloyd iterations on this subspace.
            let mut assign = vec![0u32; n];
            for _ in 0..iters {
                for i in 0..n {
                    let v = &data[i * dim + mi * dsub..i * dim + mi * dsub + dsub];
                    let mut best = 0usize;
                    let mut bestd = f32::INFINITY;
                    for ki in 0..k {
                        let c = &centroids[(mi * k + ki) * dsub..(mi * k + ki) * dsub + dsub];
                        let mut d = 0.0f32;
                        for j in 0..dsub {
                            let dx = v[j] - c[j];
                            d += dx * dx;
                        }
                        if d < bestd {
                            bestd = d;
                            best = ki;
                        }
                    }
                    assign[i] = best as u32;
                }
                let mut sums = vec![0.0f32; k * dsub];
                let mut counts = vec![0u32; k];
                for i in 0..n {
                    let v = &data[i * dim + mi * dsub..i * dim + mi * dsub + dsub];
                    let ki = assign[i] as usize;
                    let s = &mut sums[ki * dsub..ki * dsub + dsub];
                    for j in 0..dsub {
                        s[j] += v[j];
                    }
                    counts[ki] += 1;
                }
                for ki in 0..k {
                    if counts[ki] > 0 {
                        let c = &mut centroids[(mi * k + ki) * dsub..(mi * k + ki) * dsub + dsub];
                        let s = &sums[ki * dsub..ki * dsub + dsub];
                        let inv = 1.0 / counts[ki] as f32;
                        for j in 0..dsub {
                            c[j] = s[j] * inv;
                        }
                    }
                }
            }
        }
        Pq { m, dsub, k, centroids }
    }

    pub fn encode_one(&self, v: &[f32]) -> Vec<u8> {
        let mut codes = vec![0u8; self.m];
        for mi in 0..self.m {
            let slice = &v[mi * self.dsub..(mi + 1) * self.dsub];
            let mut best = 0usize;
            let mut bestd = f32::INFINITY;
            for ki in 0..self.k {
                let c = &self.centroids[(mi * self.k + ki) * self.dsub..(mi * self.k + ki) * self.dsub + self.dsub];
                let mut d = 0.0f32;
                for j in 0..self.dsub {
                    let dx = slice[j] - c[j];
                    d += dx * dx;
                }
                if d < bestd {
                    bestd = d;
                    best = ki;
                }
            }
            codes[mi] = best as u8;
        }
        codes
    }

    pub fn encode_all(&self, data: &[f32], dim: usize) -> Vec<u8> {
        let n = data.len() / dim;
        let mut out = vec![0u8; n * self.m];
        for i in 0..n {
            let codes = self.encode_one(&data[i * dim..(i + 1) * dim]);
            out[i * self.m..(i + 1) * self.m].copy_from_slice(&codes);
        }
        out
    }

    /// Build ADC lookup table (m * k) of squared-L2 distances from query.
    pub fn adc_lut(&self, query: &[f32]) -> Vec<f32> {
        let mut lut = vec![0.0f32; self.m * self.k];
        for mi in 0..self.m {
            let q = &query[mi * self.dsub..(mi + 1) * self.dsub];
            for ki in 0..self.k {
                let c = &self.centroids[(mi * self.k + ki) * self.dsub..(mi * self.k + ki) * self.dsub + self.dsub];
                let mut d = 0.0f32;
                for j in 0..self.dsub {
                    let dx = q[j] - c[j];
                    d += dx * dx;
                }
                lut[mi * self.k + ki] = d;
            }
        }
        lut
    }

    #[inline]
    pub fn adc_scan_one(&self, lut: &[f32], codes: &[u8]) -> f32 {
        let mut d = 0.0f32;
        for mi in 0..self.m {
            d += lut[mi * self.k + codes[mi] as usize];
        }
        d
    }
}

/// Draw a flat NxM Zipf-distributed PQ-code buffer: `codes[i*m+mi]` samples
/// an iid Zipf(alpha) random variable in `0..256`. Alpha=0 is uniform (max
/// entropy); alpha=1 gives moderate skew typical of real text-embedding PQ
/// trainings; alpha=1.5 gives strong skew (image embeddings with dominant
/// backgrounds, etc.).
///
/// This bypasses k-means and lets us measure codec behaviour on the
/// distributions real pipelines produce. k-means on balanced synthetic
/// Gaussian mixtures gives entropy ~ log2(k) regardless of input skew, so
/// it understates what entropy coding can do in practice.
pub fn synth_zipf_codes(n: usize, m: usize, alpha: f64, seed: u64) -> Vec<u8> {
    let mut rng = StdRng::seed_from_u64(seed);
    // Build CDF over 256 Zipfian ranks (independent per subspace).
    let mut cdfs: Vec<Vec<f64>> = Vec::with_capacity(m);
    for mi in 0..m {
        let shift = (mi as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        let mut weights = vec![0.0f64; 256];
        // Permute ranks per subspace so the "common" symbol isn't always 0.
        let mut perm: Vec<u8> = (0..=255u8).collect();
        for i in 0..256 {
            let j = ((shift.rotate_left(i as u32) as usize) >> 8) % 256;
            perm.swap(i, j);
        }
        let mut acc = 0.0f64;
        for r in 0..256usize {
            let w = 1.0 / ((r as f64 + 1.0).powf(alpha));
            weights[perm[r] as usize] = w;
            acc += w;
        }
        let mut cdf = vec![0.0f64; 256];
        let mut c = 0.0f64;
        for s in 0..256 {
            c += weights[s] / acc;
            cdf[s] = c;
        }
        cdfs.push(cdf);
    }
    let mut out = vec![0u8; n * m];
    for i in 0..n {
        for mi in 0..m {
            let u: f64 = rng.gen();
            let cdf = &cdfs[mi];
            // binary search
            let mut lo = 0usize;
            let mut hi = 255usize;
            while lo < hi {
                let mid = (lo + hi) >> 1;
                if cdf[mid] < u { lo = mid + 1; } else { hi = mid; }
            }
            out[i * m + mi] = lo as u8;
        }
    }
    out
}

/// Deterministic synthetic data with skewed centroid usage.
///
/// Produces `n` vectors of dimension `dim` drawn from a mixture of
/// `n_modes` isotropic Gaussians whose mixing weights decay geometrically
/// (ratio 0.5). That mode-usage skew propagates into PQ-centroid usage
/// after k-means and is what Huffman / rANS compress.
pub fn synth_skewed(n: usize, dim: usize, n_modes: usize, seed: u64) -> Vec<f32> {
    let mut rng = StdRng::seed_from_u64(seed);
    let mut centers = vec![0.0f32; n_modes * dim];
    for v in centers.iter_mut() {
        *v = rng.gen_range(-4.0..4.0);
    }
    // Geometric weights: w_i = 0.5^i.
    let mut weights = vec![0.0f32; n_modes];
    let mut acc = 0.0f32;
    for i in 0..n_modes {
        weights[i] = 0.5f32.powi(i as i32);
        acc += weights[i];
    }
    for w in weights.iter_mut() {
        *w /= acc;
    }
    let mut cum = vec![0.0f32; n_modes];
    let mut c = 0.0;
    for i in 0..n_modes {
        c += weights[i];
        cum[i] = c;
    }

    let mut out = vec![0.0f32; n * dim];
    for i in 0..n {
        let u: f32 = rng.gen();
        let mut mode = n_modes - 1;
        for k in 0..n_modes {
            if u <= cum[k] {
                mode = k;
                break;
            }
        }
        for j in 0..dim {
            let noise: f32 = rng.gen_range(-1.0..1.0);
            out[i * dim + j] = centers[mode * dim + j] + noise * 0.5;
        }
    }
    out
}
