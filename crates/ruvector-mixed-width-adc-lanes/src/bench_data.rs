//! Synthetic data generation: a few Gaussian clusters with heterogeneous
//! per-dimension variance so that some PQ subspaces carry much more energy
//! than others — exactly the regime where mixed-width lanes matter.

use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use rand_distr::{Distribution, Normal};

pub struct Dataset {
    pub d: usize,
    pub train: Vec<Vec<f32>>,
    pub db: Vec<Vec<f32>>,
    pub queries: Vec<Vec<f32>>,
}

/// Generate `n_db` database vectors, `n_train` training vectors and `n_q`
/// queries of dimension `d`, drawn from `n_clusters` Gaussian components.
///
/// Per-dimension standard deviation follows a steep power-law profile so a
/// handful of dimensions carry most of the variance. This is representative of
/// PCA-rotated embeddings — the regime mixed-width lanes target.
pub fn synth(
    d: usize,
    n_clusters: usize,
    n_train: usize,
    n_db: usize,
    n_q: usize,
    seed: u64,
) -> Dataset {
    let mut rng = StdRng::seed_from_u64(seed);

    // Power-law per-dim standard deviations: sigma_i = 1 / (1 + i)^0.9.
    let sigmas: Vec<f32> = (0..d)
        .map(|i| 1.0 / (1.0 + i as f32).powf(0.9))
        .collect();

    // Cluster means drawn from a wider Gaussian, scaled by sigma profile.
    let mut means: Vec<Vec<f32>> = Vec::with_capacity(n_clusters);
    for _ in 0..n_clusters {
        let mean: Vec<f32> = (0..d)
            .map(|i| {
                let n = Normal::new(0.0f32, 2.0 * sigmas[i]).unwrap();
                n.sample(&mut rng)
            })
            .collect();
        means.push(mean);
    }

    let sample_one = |rng: &mut StdRng, means: &Vec<Vec<f32>>, sigmas: &Vec<f32>| {
        let c = rng.gen_range(0..n_clusters);
        let mean = &means[c];
        let mut v = Vec::with_capacity(d);
        for i in 0..d {
            let n = Normal::new(mean[i], sigmas[i]).unwrap();
            v.push(n.sample(rng));
        }
        v
    };

    let train: Vec<Vec<f32>> = (0..n_train)
        .map(|_| sample_one(&mut rng, &means, &sigmas))
        .collect();
    let db: Vec<Vec<f32>> = (0..n_db)
        .map(|_| sample_one(&mut rng, &means, &sigmas))
        .collect();
    let queries: Vec<Vec<f32>> = (0..n_q)
        .map(|_| sample_one(&mut rng, &means, &sigmas))
        .collect();

    Dataset {
        d,
        train,
        db,
        queries,
    }
}

/// Exact top-k ground truth by brute force.
pub fn brute_top_k(db: &[Vec<f32>], query: &[f32], k: usize) -> Vec<u32> {
    let mut pairs: Vec<(f32, u32)> = db
        .iter()
        .enumerate()
        .map(|(i, v)| (crate::l2_sq(v, query), i as u32))
        .collect();
    pairs.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
    pairs.into_iter().take(k).map(|(_, id)| id).collect()
}
