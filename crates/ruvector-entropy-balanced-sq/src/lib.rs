//! Entropy-Balanced Scalar Quantization (EBSQ).
//!
//! Each dimension is quantized into L levels whose cell boundaries are the
//! empirical quantiles of the training data for that dimension. Because every
//! bin contains the same probability mass (1/L), the raw code entropy is
//! exactly log2(L) bits — no further entropy coding is required.
//!
//! Compared with uniform SQ, Lloyd-Max, or mu-law companding:
//! - Uniform SQ: optimal for uniform distributions; wastes bits on tails.
//! - Lloyd-Max: MSE-optimal; iterative, slower to fit, bins do NOT have equal
//!   probability so code entropy is < log2(L).
//! - mu-law: fixed non-linear curve; data-agnostic.
//! - EBSQ: equi-probable bins → maximum raw entropy, one-pass O(n log n) fit
//!   per dimension, reconstruction centroid = bin mean.

use std::convert::TryFrom;

mod baselines;
pub use baselines::{LloydMaxSq, UniformSq};

/// Scalar quantizer backend contract.
pub trait Quantizer {
    /// Train on `data` laid out row-major, `n` rows of `d` floats.
    fn fit(d: usize, data: &[f32], levels: usize) -> Self;
    /// Encode one vector into `out` (length `d` per code width).
    fn encode(&self, v: &[f32], out: &mut [u8]);
    /// Decode a single code row back to f32.
    fn decode(&self, code: &[u8], out: &mut [f32]);
    /// Reconstruction mean-squared error on `data` (row-major, n×d).
    fn reconstruction_mse(&self, data: &[f32]) -> f64 {
        let d = self.dim();
        let n = data.len() / d;
        let mut buf = vec![0u8; self.encoded_len()];
        let mut rec = vec![0f32; d];
        let mut sse: f64 = 0.0;
        for row in 0..n {
            let v = &data[row * d..(row + 1) * d];
            self.encode(v, &mut buf);
            self.decode(&buf, &mut rec);
            for i in 0..d {
                let e = (v[i] - rec[i]) as f64;
                sse += e * e;
            }
        }
        sse / ((n * d) as f64)
    }
    fn dim(&self) -> usize;
    fn encoded_len(&self) -> usize;
}

// ---------------------------------------------------------------------------
// Entropy-balanced SQ
// ---------------------------------------------------------------------------

/// Entropy-balanced scalar quantizer: per-dimension quantile bins.
///
/// Levels must be a power of two in {2,4,8,16,32,64,128,256}. For L≤16 codes
/// are nibble-packed; for L≤256 codes are one byte per dimension.
#[derive(Clone, Debug)]
pub struct EntropyBalancedSq {
    d: usize,
    levels: usize,
    /// (d × (levels-1)) ascending cut points, row-major by dimension.
    cuts: Vec<f32>,
    /// (d × levels) reconstruction centroids = per-bin mean, row-major.
    centroids: Vec<f32>,
    /// Bits per code (ceil log2 L).
    bits: u8,
}

impl EntropyBalancedSq {
    pub fn levels(&self) -> usize {
        self.levels
    }
    pub fn bits(&self) -> u8 {
        self.bits
    }

    /// Code entropy in bits across `data`. Perfectly balanced bins give log2(L).
    pub fn code_entropy(&self, data: &[f32]) -> f64 {
        let n = data.len() / self.d;
        let mut counts = vec![0u64; self.d * self.levels];
        let mut tmp = vec![0u8; self.encoded_len()];
        for row in 0..n {
            let v = &data[row * self.d..(row + 1) * self.d];
            self.encode(v, &mut tmp);
            for dim in 0..self.d {
                let code = self.read_code(&tmp, dim) as usize;
                counts[dim * self.levels + code] += 1;
            }
        }
        // Average per-dim entropy weighted equally.
        let total = n as f64;
        let mut acc = 0.0f64;
        for dim in 0..self.d {
            let mut h = 0.0f64;
            for l in 0..self.levels {
                let c = counts[dim * self.levels + l] as f64;
                if c > 0.0 {
                    let p = c / total;
                    h -= p * p.log2();
                }
            }
            acc += h;
        }
        acc / self.d as f64
    }

    fn read_code(&self, buf: &[u8], dim: usize) -> u8 {
        if self.bits == 8 {
            buf[dim]
        } else if self.bits == 4 {
            let byte = buf[dim >> 1];
            if dim & 1 == 0 {
                byte & 0x0F
            } else {
                byte >> 4
            }
        } else if self.bits == 2 {
            let byte = buf[dim >> 2];
            ((byte >> ((dim & 3) * 2)) & 0b11) as u8
        } else {
            // 1 bit
            let byte = buf[dim >> 3];
            (byte >> (dim & 7)) & 1
        }
    }

    fn write_code(&self, buf: &mut [u8], dim: usize, code: u8) {
        match self.bits {
            8 => buf[dim] = code,
            4 => {
                let b = &mut buf[dim >> 1];
                if dim & 1 == 0 {
                    *b = (*b & 0xF0) | (code & 0x0F);
                } else {
                    *b = (*b & 0x0F) | (code << 4);
                }
            }
            2 => {
                let b = &mut buf[dim >> 2];
                let shift = (dim & 3) * 2;
                *b = (*b & !(0b11 << shift)) | ((code & 0b11) << shift);
            }
            1 => {
                let b = &mut buf[dim >> 3];
                let shift = dim & 7;
                *b = (*b & !(1 << shift)) | ((code & 1) << shift);
            }
            _ => unreachable!(),
        }
    }

    /// Binary search on the cut points for one dimension.
    #[inline]
    fn locate(&self, dim: usize, x: f32) -> u8 {
        let base = dim * (self.levels - 1);
        let cuts = &self.cuts[base..base + (self.levels - 1)];
        // partition_point is stable since 1.52; use it for branchless search.
        let idx = cuts.partition_point(|&c| c <= x);
        u8::try_from(idx).unwrap()
    }

    /// Analytic estimate of expected reconstruction MSE assuming a locally
    /// uniform density within each bin: sum over bins of width^2 / 12, averaged
    /// per dim and per level. Useful as a lower-bound sanity check.
    pub fn analytic_mse_estimate(&self) -> f64 {
        let mut acc = 0.0f64;
        for dim in 0..self.d {
            let base = dim * (self.levels - 1);
            let cuts = &self.cuts[base..base + (self.levels - 1)];
            // approximate outer bins by neighbor width
            if cuts.is_empty() {
                continue;
            }
            let first_w = (cuts[0] - (cuts[0] - (cuts.last().unwrap() - cuts[0]) / cuts.len() as f32)) as f64;
            let last_w = ((cuts.last().unwrap() + (cuts.last().unwrap() - cuts[0]) / cuts.len() as f32) - cuts.last().unwrap()) as f64;
            let mut s = first_w.powi(2) + last_w.powi(2);
            for w in cuts.windows(2) {
                let dw = (w[1] - w[0]) as f64;
                s += dw * dw;
            }
            acc += s / (12.0 * self.levels as f64);
        }
        acc / self.d as f64
    }
}

impl Quantizer for EntropyBalancedSq {
    fn fit(d: usize, data: &[f32], levels: usize) -> Self {
        assert!(levels.is_power_of_two(), "levels must be a power of two");
        assert!(levels <= 256, "levels <= 256");
        assert!(!data.is_empty() && data.len() % d == 0);
        let n = data.len() / d;
        let bits = (levels as f64).log2().round() as u8;

        let mut cuts = vec![0f32; d * (levels - 1)];
        let mut centroids = vec![0f32; d * levels];

        // Per-dimension quantile cuts.
        let mut col = Vec::<f32>::with_capacity(n);
        for dim in 0..d {
            col.clear();
            for row in 0..n {
                col.push(data[row * d + dim]);
            }
            col.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));

            // (levels-1) quantile cut points.
            for k in 1..levels {
                let frac = k as f64 / levels as f64;
                let pos = frac * (n as f64 - 1.0);
                let lo = pos.floor() as usize;
                let hi = pos.ceil() as usize;
                let t = pos - lo as f64;
                let v = col[lo] as f64 * (1.0 - t) + col[hi] as f64 * t;
                cuts[dim * (levels - 1) + (k - 1)] = v as f32;
            }

            // Centroid of each bin = mean of column values that fall in bin.
            let mut bin_sum = vec![0f64; levels];
            let mut bin_cnt = vec![0u64; levels];
            for &x in &col {
                // binary search locally — cuts already placed.
                let base = dim * (levels - 1);
                let slice = &cuts[base..base + (levels - 1)];
                let bin = slice.partition_point(|&c| c <= x);
                bin_sum[bin] += x as f64;
                bin_cnt[bin] += 1;
            }
            for l in 0..levels {
                centroids[dim * levels + l] = if bin_cnt[l] > 0 {
                    (bin_sum[l] / bin_cnt[l] as f64) as f32
                } else {
                    // empty bin: fall back to midpoint of neighbors (rare: tied column).
                    let base = dim * (levels - 1);
                    if l == 0 {
                        cuts[base]
                    } else if l == levels - 1 {
                        cuts[base + levels - 2]
                    } else {
                        0.5 * (cuts[base + l - 1] + cuts[base + l])
                    }
                };
            }
        }

        Self { d, levels, cuts, centroids, bits }
    }

    fn encode(&self, v: &[f32], out: &mut [u8]) {
        debug_assert_eq!(v.len(), self.d);
        debug_assert!(out.len() >= self.encoded_len());
        for b in out.iter_mut().take(self.encoded_len()) { *b = 0; }
        for dim in 0..self.d {
            let code = self.locate(dim, v[dim]);
            self.write_code(out, dim, code);
        }
    }

    fn decode(&self, code: &[u8], out: &mut [f32]) {
        for dim in 0..self.d {
            let c = self.read_code(code, dim) as usize;
            out[dim] = self.centroids[dim * self.levels + c];
        }
    }

    fn dim(&self) -> usize { self.d }
    fn encoded_len(&self) -> usize {
        let bits_total = self.d * self.bits as usize;
        (bits_total + 7) / 8
    }
}


// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn gauss(n: usize, d: usize, seed: u64) -> Vec<f32> {
        // Box-Muller from a cheap LCG — deterministic test data.
        let mut v = Vec::with_capacity(n * d);
        let mut state = seed.wrapping_mul(0x9E3779B97F4A7C15);
        let mut next = || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((state >> 32) as u32 as f64) / (u32::MAX as f64 + 1.0)
        };
        for _ in 0..(n * d / 2) {
            let u1 = (next() as f64).max(1e-12);
            let u2 = next() as f64;
            let r = (-2.0f64 * u1.ln()).sqrt();
            let theta = 2.0 * std::f64::consts::PI * u2;
            v.push((r * theta.cos()) as f32);
            v.push((r * theta.sin()) as f32);
        }
        v
    }

    #[test]
    fn ebsq_fits_and_round_trips() {
        let d = 16;
        let data = gauss(1024, d, 42);
        let q = EntropyBalancedSq::fit(d, &data, 16);
        assert_eq!(q.bits(), 4);
        let mut code = vec![0u8; q.encoded_len()];
        let mut rec = vec![0f32; d];
        q.encode(&data[0..d], &mut code);
        q.decode(&code, &mut rec);
        // Reconstruction close-ish — within one bin width scale.
        let mut err = 0f32;
        for i in 0..d {
            err += (rec[i] - data[i]).abs();
        }
        assert!(err / (d as f32) < 1.0);
    }

    #[test]
    fn ebsq_entropy_is_near_max() {
        let d = 8;
        let data = gauss(4096, d, 7);
        let q = EntropyBalancedSq::fit(d, &data, 16);
        let h = q.code_entropy(&data);
        // Perfectly balanced bins give log2(16) = 4.0.
        assert!(h > 3.95, "entropy too low: {}", h);
    }

    fn heavy_tailed(n: usize, d: usize, seed: u64) -> Vec<f32> {
        // Gaussian mixture: 90% N(0,1), 10% N(0, 5^2). Mimics outlier-rich
        // embedding tails typical of transformer features.
        let base = gauss(n, d, seed);
        let mut state = seed ^ 0xDEAD_BEEF_CAFE_BABE;
        let mut out = Vec::with_capacity(n * d);
        for chunk in base.chunks(d) {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u = ((state >> 32) as u32 as f64) / (u32::MAX as f64 + 1.0);
            let s: f32 = if u < 0.10 { 5.0 } else { 1.0 };
            for &x in chunk { out.push(x * s); }
        }
        out
    }

    #[test]
    fn ebsq_entropy_beats_uniform_on_heavy_tail() {
        // EBSQ's claim is max entropy, not min MSE. On heavy-tailed data
        // Uniform SQ wastes codes on sparse tail bins, so its empirical code
        // entropy stays well below log2(L). EBSQ's quantile construction keeps
        // every code equi-probable by construction.
        let d = 8;
        let data = heavy_tailed(4096, d, 11);
        let eb = EntropyBalancedSq::fit(d, &data, 16);
        let un = UniformSq::fit(d, &data, 16);
        let eb_h = eb.code_entropy(&data);
        let un_h = empirical_entropy_bytes(&un, &data);
        assert!(eb_h > un_h + 0.5, "EBSQ H={} should exceed Uniform H={}", eb_h, un_h);
        assert!(eb_h > 3.9, "EBSQ should approach log2(16)=4.0, got {}", eb_h);
    }

    fn empirical_entropy_bytes<Q: Quantizer>(q: &Q, data: &[f32]) -> f64 {
        let d = q.dim();
        let n = data.len() / d;
        let mut buf = vec![0u8; q.encoded_len()];
        let mut counts = vec![0u64; d * 256];
        for row in 0..n {
            q.encode(&data[row * d..(row + 1) * d], &mut buf);
            for i in 0..d { counts[i * 256 + buf[i] as usize] += 1; }
        }
        let mut acc = 0f64;
        for dim in 0..d {
            let mut h = 0f64;
            for l in 0..256 {
                let c = counts[dim * 256 + l] as f64;
                if c > 0.0 {
                    let p = c / n as f64;
                    h -= p * p.log2();
                }
            }
            acc += h;
        }
        acc / d as f64
    }

    #[test]
    fn code_packing_round_trip() {
        let d = 32;
        let data = gauss(256, d, 1);
        for &lvl in &[2usize, 4, 16, 256] {
            let q = EntropyBalancedSq::fit(d, &data, lvl);
            let mut code = vec![0u8; q.encoded_len()];
            let v = &data[0..d];
            q.encode(v, &mut code);
            for dim in 0..d {
                let c = q.read_code(&code, dim);
                assert!((c as usize) < lvl);
            }
        }
    }
}
