//! Synthetic dataset generator — reproducible Gaussian-mixture vectors.
//!
//! We draw `n_base` database vectors from a mixture of `k` Gaussians
//! with random centers on the unit sphere and isotropic covariance
//! `sigma^2 I`. Queries are sampled from the same mixture so that true
//! nearest neighbors are nontrivial but concentrated near one component.
//! This mirrors the clustered structure of real embedding corpora
//! (BERT, OpenAI embeddings) more faithfully than uniform-cube vectors.

use rand::prelude::*;
use rand_chacha::ChaCha12Rng;
use rand_distr::{Distribution, Normal};

pub struct SynthConfig {
    pub dim: usize,
    pub n_base: usize,
    pub n_query: usize,
    pub n_calibration: usize,
    pub k_mixture: usize,
    pub sigma: f32,
    pub seed: u64,
}

impl Default for SynthConfig {
    fn default() -> Self {
        Self {
            dim: 64,
            n_base: 50_000,
            n_query: 500,
            n_calibration: 500,
            k_mixture: 32,
            sigma: 0.25,
            seed: 0xC0FFEE,
        }
    }
}

pub struct SynthDataset {
    pub dim: usize,
    pub base: Vec<Vec<f32>>,
    pub queries: Vec<Vec<f32>>,
    pub calibration: Vec<Vec<f32>>,
}

pub fn generate(cfg: &SynthConfig) -> SynthDataset {
    let mut rng = ChaCha12Rng::seed_from_u64(cfg.seed);
    let normal = Normal::new(0.0_f32, 1.0).unwrap();
    let jitter = Normal::new(0.0_f32, cfg.sigma).unwrap();

    // Random unit-sphere centers.
    let centers: Vec<Vec<f32>> = (0..cfg.k_mixture)
        .map(|_| {
            let mut v: Vec<f32> = (0..cfg.dim).map(|_| normal.sample(&mut rng)).collect();
            normalize(&mut v);
            v
        })
        .collect();

    let sample = |rng: &mut ChaCha12Rng| -> Vec<f32> {
        let c = &centers[rng.gen_range(0..cfg.k_mixture)];
        c.iter()
            .map(|x| x + jitter.sample(rng))
            .collect()
    };

    let base = (0..cfg.n_base).map(|_| sample(&mut rng)).collect();
    let queries = (0..cfg.n_query).map(|_| sample(&mut rng)).collect();
    let calibration = (0..cfg.n_calibration).map(|_| sample(&mut rng)).collect();

    SynthDataset {
        dim: cfg.dim,
        base,
        queries,
        calibration,
    }
}

fn normalize(v: &mut [f32]) {
    let n: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-12);
    for x in v.iter_mut() {
        *x /= n;
    }
}

/// Exact brute-force top-k by squared L2 distance. Returns sorted indices.
pub fn exact_topk(base: &[Vec<f32>], query: &[f32], k: usize) -> Vec<(usize, f32)> {
    let mut scored: Vec<(usize, f32)> = base
        .iter()
        .enumerate()
        .map(|(i, v)| (i, sq_l2(v, query)))
        .collect();
    let nth = k.min(scored.len() - 1);
    scored.select_nth_unstable_by(nth, |a, b| a.1.partial_cmp(&b.1).unwrap());
    scored.truncate(k);
    scored.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap());
    scored
}

#[inline]
pub fn sq_l2(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let mut s = 0.0_f32;
    for i in 0..a.len() {
        let d = a[i] - b[i];
        s += d * d;
    }
    s
}
