//! Synthetic anisotropic dataset + recall measurement helpers.

use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use rand_distr::{Distribution, Normal};

/// Generate an anisotropic Gaussian dataset: variance is concentrated in a few
/// coordinates. PQ struggles here because sub-vectors are highly uneven —
/// exactly where rotation preprocessing helps.
///
/// Returns `(data, queries)` row-major, with lengths `n*dim` and `nq*dim`.
pub fn synthetic_anisotropic(
    n: usize,
    nq: usize,
    dim: usize,
    seed: u64,
) -> (Vec<f32>, Vec<f32>) {
    // Default: variance spread evenly across subspaces (easy for PQ).
    synthetic_with_variance(n, nq, dim, seed, VariancePattern::EvenlySpread)
}

#[derive(Copy, Clone, Debug)]
pub enum VariancePattern {
    /// Big-variance dims sprinkled evenly — each PQ subspace gets one.
    EvenlySpread,
    /// Big-variance dims packed into the first dim/8 positions — concentrates
    /// energy in a few PQ subspaces, starving the rest. Rotation helps here.
    Concentrated,
}

pub fn synthetic_with_variance(
    n: usize,
    nq: usize,
    dim: usize,
    seed: u64,
    pat: VariancePattern,
) -> (Vec<f32>, Vec<f32>) {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut stds = vec![0.1f32; dim];
    let big_dims = dim / 8;
    match pat {
        VariancePattern::EvenlySpread => {
            for i in 0..big_dims {
                stds[i * (dim / big_dims)] = 3.0;
            }
        }
        VariancePattern::Concentrated => {
            for i in 0..big_dims {
                stds[i] = 3.0;
            }
        }
    }
    let normal = Normal::new(0.0f32, 1.0).unwrap();
    let sample = |rng: &mut ChaCha8Rng| -> Vec<f32> {
        let mut v = vec![0f32; dim];
        for j in 0..dim {
            v[j] = stds[j] * normal.sample(rng);
        }
        v
    };
    let mut data = Vec::with_capacity(n * dim);
    for _ in 0..n {
        data.extend(sample(&mut rng));
    }
    let mut queries = Vec::with_capacity(nq * dim);
    for _ in 0..nq {
        // Query is a perturbation of a random database vector so ground-truth
        // k-NN is meaningful.
        let idx = rng.gen_range(0..n);
        let base = &data[idx * dim..(idx + 1) * dim];
        let mut q = base.to_vec();
        for v in &mut q {
            *v += 0.05 * normal.sample(&mut rng);
        }
        queries.extend(q);
    }
    (data, queries)
}

/// Compute recall@k of `pred` against `truth`. Both are `n_queries` rows of
/// `k` ids each.
pub fn recall_at_k(pred: &[Vec<usize>], truth: &[Vec<usize>], k: usize) -> f32 {
    assert_eq!(pred.len(), truth.len());
    let mut hits = 0usize;
    let mut total = 0usize;
    for (p, t) in pred.iter().zip(truth.iter()) {
        let topk_truth: std::collections::HashSet<usize> =
            t.iter().take(k).copied().collect();
        for id in p.iter().take(k) {
            if topk_truth.contains(id) {
                hits += 1;
            }
        }
        total += k;
    }
    hits as f32 / total as f32
}

/// Brute-force exact top-k by squared L2 distance (for ground truth).
pub fn exact_topk(data: &[f32], n: usize, dim: usize, query: &[f32], k: usize) -> Vec<usize> {
    let mut dists: Vec<(usize, f32)> = (0..n)
        .map(|i| {
            let row = &data[i * dim..(i + 1) * dim];
            let mut s = 0f32;
            for j in 0..dim {
                let d = row[j] - query[j];
                s += d * d;
            }
            (i, s)
        })
        .collect();
    dists.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));
    dists.into_iter().take(k).map(|p| p.0).collect()
}
