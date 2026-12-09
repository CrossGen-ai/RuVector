//! Synthetic datasets and ground-truth recall helpers.

use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use rand_distr::{Distribution, Normal};

/// Generate `n` Gaussian vectors of dimension `d` with the given per-coordinate
/// variance profile. `aniso` ∈ [0,1] controls how anisotropic the data is: 0
/// gives isotropic unit-variance, 1 concentrates almost all variance in the
/// first coordinates (power-law decay).
pub fn synthetic_gaussian(n: usize, d: usize, aniso: f32, seed: u64) -> Vec<f32> {
    let mut rng = StdRng::seed_from_u64(seed);
    let mut variances = vec![1f32; d];
    if aniso > 0.0 {
        // Power-law decay variance_i = (i+1)^(-2 * aniso).
        for i in 0..d {
            let v = ((i + 1) as f32).powf(-2.0 * aniso);
            variances[i] = v;
        }
        // Renormalize so total variance is d (same budget as isotropic).
        let total: f32 = variances.iter().sum();
        let scale = (d as f32) / total;
        for v in &mut variances {
            *v *= scale;
        }
    }
    let mut out = vec![0f32; n * d];
    for i in 0..n {
        for j in 0..d {
            let sigma = variances[j].sqrt();
            let normal = Normal::new(0f32, sigma).unwrap();
            out[i * d + j] = normal.sample(&mut rng);
        }
    }
    out
}

/// Pick `n_q` queries uniformly at random from a base set, with a shared RNG
/// so runs are reproducible.
pub fn sample_queries(base: &[f32], d: usize, n_q: usize, seed: u64) -> Vec<f32> {
    let mut rng = StdRng::seed_from_u64(seed);
    let n = base.len() / d;
    let mut out = vec![0f32; n_q * d];
    for i in 0..n_q {
        let pick = rng.gen_range(0..n);
        out[i * d..(i + 1) * d].copy_from_slice(&base[pick * d..(pick + 1) * d]);
    }
    out
}

/// Compute ground-truth top-k by brute-force L2 for one query against a base.
pub fn brute_force_topk(query: &[f32], base: &[f32], d: usize, k: usize) -> Vec<u32> {
    let n = base.len() / d;
    let mut dists: Vec<(u32, f32)> = (0..n)
        .map(|i| {
            let off = i * d;
            let mut s = 0f32;
            for j in 0..d {
                let e = query[j] - base[off + j];
                s += e * e;
            }
            (i as u32, s)
        })
        .collect();
    dists.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap());
    dists.into_iter().take(k).map(|(i, _)| i).collect()
}

/// Recall@k between two top-k id lists.
pub fn recall_at_k(gt: &[u32], retrieved: &[u32]) -> f32 {
    let mut hits = 0usize;
    for g in gt {
        if retrieved.contains(g) {
            hits += 1;
        }
    }
    hits as f32 / gt.len() as f32
}
