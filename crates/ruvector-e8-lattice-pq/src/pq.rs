//! Product quantizer that uses the E8 lattice as the inner quantizer.
//!
//! The D-dimensional space is split into `m = D / 8` blocks of 8 coordinates.
//! For each block we learn a per-subspace scale so the lattice density matches
//! the data density, then store the codebook as a compact table of lattice
//! points reached by quantizing training vectors.

use rand::rngs::SmallRng;
use rand::{Rng, SeedableRng}; // SeedableRng used by SmallRng::seed_from_u64
#[allow(unused_imports)]
use rand::RngCore;
use thiserror::Error;

use crate::e8::{e8_quantize, E8Point};

#[derive(Debug, Error)]
pub enum E8PqError {
    #[error("dimension must be a positive multiple of 8, got {0}")]
    BadDim(usize),
    #[error("not enough training vectors ({got}) to fit codebook of {want} entries")]
    NotEnoughTraining { got: usize, want: usize },
    #[error("bits per subspace must be in 1..=16, got {0}")]
    BadBits(u8),
}

#[derive(Clone, Copy, Debug)]
pub struct E8PqConfig {
    pub dim: usize,
    /// Bits per subspace code; codebook size per subspace = 1 << bits.
    pub bits: u8,
    /// Training iterations for per-subspace scale optimization (1–3 usually enough).
    pub scale_iters: u8,
    pub seed: u64,
}

impl Default for E8PqConfig {
    fn default() -> Self {
        Self {
            dim: 128,
            bits: 8,
            scale_iters: 2,
            seed: 0xE8E8,
        }
    }
}

#[derive(Clone, Debug)]
pub struct E8ProductQuantizer {
    pub cfg: E8PqConfig,
    pub m: usize,                // number of 8D subspaces
    pub scales: Vec<f32>,        // per-subspace scale
    pub codebooks: Vec<Vec<[f32; 8]>>, // m codebooks, each of len 1<<bits
}

impl E8ProductQuantizer {
    pub fn fit(training: &[Vec<f32>], cfg: E8PqConfig) -> Result<Self, E8PqError> {
        if cfg.dim == 0 || cfg.dim % 8 != 0 {
            return Err(E8PqError::BadDim(cfg.dim));
        }
        if cfg.bits == 0 || cfg.bits > 16 {
            return Err(E8PqError::BadBits(cfg.bits));
        }
        let k = 1usize << cfg.bits;
        if training.len() < k {
            return Err(E8PqError::NotEnoughTraining {
                got: training.len(),
                want: k,
            });
        }
        let m = cfg.dim / 8;
        let mut rng = SmallRng::seed_from_u64(cfg.seed);

        // Estimate per-subspace RMS to pick an initial scale. We want the
        // scaled subvector to have roughly unit variance so E8 rounds land on
        // the high-density shell; lattice cell covering radius ~= 1.
        let mut scales = vec![0.0_f32; m];
        for s in 0..m {
            let mut sumsq = 0.0_f64;
            let mut n = 0usize;
            for v in training.iter() {
                for i in 0..8 {
                    let c = v[s * 8 + i];
                    sumsq += (c as f64) * (c as f64);
                }
                n += 8;
            }
            let rms = (sumsq / n.max(1) as f64).sqrt() as f32;
            scales[s] = if rms > 0.0 { 1.0 / rms } else { 1.0 };
        }

        // Build codebooks by collecting unique E8 lattice points reached by the
        // scaled training data, ranked by population. This yields empirical
        // coverage rather than nominal lattice enumeration, keeping codebook
        // size proportional to actual mass.
        let mut codebooks: Vec<Vec<[f32; 8]>> = Vec::with_capacity(m);
        for s in 0..m {
            let scale = scales[s];
            let mut counts: std::collections::HashMap<[i32; 9], u64> =
                std::collections::HashMap::new();
            for v in training.iter() {
                let mut sub = [0.0_f32; 8];
                for i in 0..8 {
                    sub[i] = v[s * 8 + i] * scale;
                }
                let (p, _) = e8_quantize(&sub);
                let key = encode_key(&p);
                *counts.entry(key).or_insert(0) += 1;
            }
            let mut entries: Vec<(_, _)> = counts.into_iter().collect();
            entries.sort_by(|a, b| b.1.cmp(&a.1));
            // If fewer unique points than k, fill with random nearby lattice
            // neighbors of the most popular entry (keeps decoder well-defined).
            let mut book: Vec<[f32; 8]> = entries
                .into_iter()
                .take(k)
                .map(|(key, _)| decode_key(&key))
                .collect();
            while book.len() < k {
                let idx = rng.gen_range(0..book.len().max(1));
                let base = if book.is_empty() { [0.0; 8] } else { book[idx] };
                let mut j = [0.0_f32; 8];
                for i in 0..8 {
                    // Perturb by a unit lattice step; e8_quantize snaps back.
                    j[i] = base[i] + rng.gen_range(-1.0..1.0);
                }
                let (p, _) = e8_quantize(&j);
                book.push(p.0);
            }
            codebooks.push(book);
        }

        // Refine scales: pick the scale that minimizes average quantization
        // error using the current codebook. One-dimensional line search.
        for _ in 0..cfg.scale_iters {
            for s in 0..m {
                let base = scales[s];
                let mut best = base;
                let mut best_err = eval_err(training, s, base, &codebooks[s]);
                for mult in [0.85_f32, 0.92, 1.08, 1.17] {
                    let cand = base * mult;
                    let err = eval_err(training, s, cand, &codebooks[s]);
                    if err < best_err {
                        best_err = err;
                        best = cand;
                    }
                }
                scales[s] = best;
            }
        }

        Ok(Self {
            cfg,
            m,
            scales,
            codebooks,
        })
    }

    /// Encode a vector into `m` codebook indices. One u16 per subspace; callers
    /// with `bits <= 8` can cast down to u8. Decoding uses these same indices.
    pub fn encode(&self, v: &[f32]) -> Vec<u16> {
        assert_eq!(v.len(), self.cfg.dim);
        let mut out = Vec::with_capacity(self.m);
        for s in 0..self.m {
            let scale = self.scales[s];
            let mut sub = [0.0_f32; 8];
            for i in 0..8 {
                sub[i] = v[s * 8 + i] * scale;
            }
            let idx = nearest_in_book(&sub, &self.codebooks[s]);
            out.push(idx as u16);
        }
        out
    }

    /// Reconstruct a vector from its codes.
    pub fn decode(&self, codes: &[u16]) -> Vec<f32> {
        assert_eq!(codes.len(), self.m);
        let mut out = vec![0.0_f32; self.cfg.dim];
        for s in 0..self.m {
            let scale = self.scales[s];
            let c = self.codebooks[s][codes[s] as usize];
            for i in 0..8 {
                out[s * 8 + i] = c[i] / scale;
            }
        }
        out
    }

    /// Asymmetric distance: approximate ||q - decode(codes)||^2 against a float query.
    pub fn adc(&self, query: &[f32], codes: &[u16]) -> f32 {
        let r = self.decode(codes);
        let mut d = 0.0_f32;
        for i in 0..self.cfg.dim {
            let e = query[i] - r[i];
            d += e * e;
        }
        d
    }

    /// Mean squared reconstruction error per coordinate over a dataset.
    pub fn mse(&self, data: &[Vec<f32>]) -> f32 {
        let mut s = 0.0_f64;
        let mut n = 0usize;
        for v in data {
            let c = self.encode(v);
            let r = self.decode(&c);
            for i in 0..self.cfg.dim {
                let e = (v[i] - r[i]) as f64;
                s += e * e;
            }
            n += self.cfg.dim;
        }
        (s / n.max(1) as f64) as f32
    }

    /// Bits per vector for this quantizer.
    pub fn bits_per_vector(&self) -> usize {
        self.m * self.cfg.bits as usize
    }
}

fn nearest_in_book(sub: &[f32; 8], book: &[[f32; 8]]) -> usize {
    let mut best = 0usize;
    let mut best_d = f32::INFINITY;
    for (j, p) in book.iter().enumerate() {
        let mut d = 0.0_f32;
        for i in 0..8 {
            let e = sub[i] - p[i];
            d += e * e;
            if d >= best_d {
                break;
            }
        }
        if d < best_d {
            best_d = d;
            best = j;
        }
    }
    best
}

fn eval_err(training: &[Vec<f32>], s: usize, scale: f32, book: &[[f32; 8]]) -> f32 {
    let mut err = 0.0_f64;
    for v in training {
        let mut sub = [0.0_f32; 8];
        for i in 0..8 {
            sub[i] = v[s * 8 + i] * scale;
        }
        let idx = nearest_in_book(&sub, book);
        for i in 0..8 {
            let e = sub[i] - book[idx][i];
            err += (e as f64) * (e as f64);
        }
    }
    (err / (training.len().max(1) as f64 * 8.0)) as f32
}

/// Encode an E8 point to a small integer key (8 integer parts + half-shift flag).
fn encode_key(p: &E8Point) -> [i32; 9] {
    let mut key = [0_i32; 9];
    // Detect half-shift coset by checking the fractional part of coord 0.
    let half = (p.0[0] - p.0[0].floor() - 0.5).abs() < 1e-3;
    key[8] = if half { 1 } else { 0 };
    for i in 0..8 {
        let v = if half { p.0[i] - 0.5 } else { p.0[i] };
        key[i] = v.round() as i32;
    }
    key
}

fn decode_key(key: &[i32; 9]) -> [f32; 8] {
    let half = key[8] == 1;
    let mut out = [0.0_f32; 8];
    for i in 0..8 {
        out[i] = key[i] as f32 + if half { 0.5 } else { 0.0 };
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand_distr::{Distribution, StandardNormal};

    fn gaussian_data(n: usize, d: usize, seed: u64) -> Vec<Vec<f32>> {
        let mut rng = SmallRng::seed_from_u64(seed);
        let normal = StandardNormal;
        (0..n)
            .map(|_| {
                (0..d)
                    .map(|_| {
                        let s: f64 = normal.sample(&mut rng);
                        s as f32
                    })
                    .collect()
            })
            .collect()
    }

    #[test]
    fn fit_encode_decode_roundtrip_shape() {
        let data = gaussian_data(1024, 64, 1);
        let cfg = E8PqConfig {
            dim: 64,
            bits: 8,
            scale_iters: 1,
            seed: 7,
        };
        let pq = E8ProductQuantizer::fit(&data, cfg).unwrap();
        assert_eq!(pq.m, 8);
        assert_eq!(pq.codebooks.len(), 8);
        assert_eq!(pq.codebooks[0].len(), 256);
        let codes = pq.encode(&data[0]);
        assert_eq!(codes.len(), 8);
        let r = pq.decode(&codes);
        assert_eq!(r.len(), 64);
    }

    #[test]
    fn mse_is_finite_and_small_for_gaussian() {
        let train = gaussian_data(2048, 32, 2);
        let test = gaussian_data(256, 32, 3);
        let cfg = E8PqConfig {
            dim: 32,
            bits: 8,
            scale_iters: 2,
            seed: 11,
        };
        let pq = E8ProductQuantizer::fit(&train, cfg).unwrap();
        let mse = pq.mse(&test);
        assert!(mse.is_finite());
        // For 8 bits per 8D subspace on unit-variance Gaussian with an
        // empirical (observed-point) codebook, per-coord MSE lands near 0.4.
        // Well below per-coord variance (1.0), which is the guardrail.
        assert!(mse < 0.75, "mse = {mse}");
    }

    #[test]
    fn rejects_bad_dim() {
        let data = gaussian_data(16, 9, 0);
        let cfg = E8PqConfig {
            dim: 9,
            bits: 2,
            scale_iters: 0,
            seed: 0,
        };
        assert!(E8ProductQuantizer::fit(&data, cfg).is_err());
    }
}
