//! Vanilla Lloyd and spherical k-means used as baselines.
//!
//! Both produce a hard assignment of each point to one of `k` centroids via
//! argmin of squared L2 (Lloyd) or argmax of cosine (spherical).

use rand::prelude::*;
use rand_chacha::ChaCha20Rng;
use rayon::prelude::*;

use crate::{l2_normalize, sq_l2};

/// A fitted codebook plus the hard assignments it produced.
pub struct Partition {
    /// Row-major `k * dim` centroids.
    pub centroids: Vec<f32>,
    /// Centroid id per base vector.
    pub assignments: Vec<u32>,
    /// Number of Lloyd iterations actually run.
    pub iters: usize,
}

/// Which baseline to train.
#[derive(Debug, Clone, Copy)]
pub enum BaselineKind {
    /// Lloyd's k-means in Euclidean space.
    Lloyd,
    /// Spherical k-means (L2-normalized points & centroids, cosine).
    Spherical,
}

/// Fit a baseline k-means.
pub fn fit(
    data: &[f32],
    n: usize,
    dim: usize,
    k: usize,
    max_iters: usize,
    seed: u64,
    kind: BaselineKind,
) -> Partition {
    let mut rng = ChaCha20Rng::seed_from_u64(seed);

    // For spherical we work on an L2-normalized copy.
    let owned_data: Vec<f32> = match kind {
        BaselineKind::Lloyd => data.to_vec(),
        BaselineKind::Spherical => {
            let mut d = data.to_vec();
            for i in 0..n {
                let off = i * dim;
                l2_normalize(&mut d[off..off + dim]);
            }
            d
        }
    };

    let mut centroids = kmeanspp_init(&owned_data, n, dim, k, &mut rng);
    if matches!(kind, BaselineKind::Spherical) {
        for c in 0..k {
            let off = c * dim;
            l2_normalize(&mut centroids[off..off + dim]);
        }
    }

    let mut assignments = vec![0u32; n];
    let mut iters = 0usize;
    for it in 0..max_iters {
        iters = it + 1;
        let changed = assign_step(&owned_data, n, dim, k, &centroids, &mut assignments);
        update_step(&owned_data, n, dim, k, &assignments, &mut centroids);
        if matches!(kind, BaselineKind::Spherical) {
            for c in 0..k {
                let off = c * dim;
                l2_normalize(&mut centroids[off..off + dim]);
            }
        }
        if changed == 0 {
            break;
        }
    }

    Partition {
        centroids,
        assignments,
        iters,
    }
}

/// K-means++ seeding — deterministic given `rng`.
pub fn kmeanspp_init(
    data: &[f32],
    n: usize,
    dim: usize,
    k: usize,
    rng: &mut ChaCha20Rng,
) -> Vec<f32> {
    assert!(k <= n, "k must be <= n");
    let mut centroids = vec![0.0f32; k * dim];
    let first = rng.gen_range(0..n);
    centroids[..dim].copy_from_slice(&data[first * dim..(first + 1) * dim]);

    let mut d2 = vec![f32::INFINITY; n];
    for c in 0..k - 1 {
        let cent = &centroids[c * dim..(c + 1) * dim];
        for i in 0..n {
            let v = &data[i * dim..(i + 1) * dim];
            let d = sq_l2(v, cent);
            if d < d2[i] {
                d2[i] = d;
            }
        }
        let total: f64 = d2.iter().map(|&x| x as f64).sum();
        if total <= 0.0 {
            // Degenerate — fall back to a random index.
            let idx = rng.gen_range(0..n);
            centroids[(c + 1) * dim..(c + 2) * dim]
                .copy_from_slice(&data[idx * dim..(idx + 1) * dim]);
            continue;
        }
        let mut target = rng.gen_range(0.0..total);
        let mut picked = n - 1;
        for i in 0..n {
            target -= d2[i] as f64;
            if target <= 0.0 {
                picked = i;
                break;
            }
        }
        centroids[(c + 1) * dim..(c + 2) * dim]
            .copy_from_slice(&data[picked * dim..(picked + 1) * dim]);
    }

    centroids
}

fn assign_step(
    data: &[f32],
    n: usize,
    dim: usize,
    k: usize,
    centroids: &[f32],
    assignments: &mut [u32],
) -> usize {
    let new_assigns: Vec<u32> = (0..n)
        .into_par_iter()
        .map(|i| {
            let v = &data[i * dim..(i + 1) * dim];
            let mut best = 0u32;
            let mut best_d = f32::INFINITY;
            for c in 0..k {
                let d = sq_l2(v, &centroids[c * dim..(c + 1) * dim]);
                if d < best_d {
                    best_d = d;
                    best = c as u32;
                }
            }
            best
        })
        .collect();
    let mut changed = 0usize;
    for i in 0..n {
        if new_assigns[i] != assignments[i] {
            changed += 1;
        }
        assignments[i] = new_assigns[i];
    }
    changed
}

fn update_step(
    data: &[f32],
    n: usize,
    dim: usize,
    k: usize,
    assignments: &[u32],
    centroids: &mut [f32],
) {
    let mut sums = vec![0.0f32; k * dim];
    let mut counts = vec![0u32; k];
    for i in 0..n {
        let c = assignments[i] as usize;
        counts[c] += 1;
        let off = c * dim;
        let v = &data[i * dim..(i + 1) * dim];
        for d in 0..dim {
            sums[off + d] += v[d];
        }
    }
    for c in 0..k {
        if counts[c] == 0 {
            continue;
        }
        let inv = 1.0 / counts[c] as f32;
        let off = c * dim;
        for d in 0..dim {
            centroids[off + d] = sums[off + d] * inv;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::{Dataset, DatasetSpec};

    #[test]
    fn lloyd_fits_and_assigns_everything() {
        let ds = Dataset::synthesize(&DatasetSpec {
            n: 2000,
            q: 8,
            dim: 16,
            true_clusters: 8,
            ..Default::default()
        });
        let p = fit(&ds.data, ds.n, ds.dim, 16, 20, 42, BaselineKind::Lloyd);
        assert_eq!(p.assignments.len(), ds.n);
        for &a in &p.assignments {
            assert!(a < 16);
        }
        assert!(p.iters >= 1);
    }

    #[test]
    fn spherical_centroids_unit_norm() {
        let ds = Dataset::synthesize(&DatasetSpec {
            n: 1500,
            q: 8,
            dim: 16,
            true_clusters: 8,
            ..Default::default()
        });
        let p = fit(&ds.data, ds.n, ds.dim, 12, 15, 7, BaselineKind::Spherical);
        for c in 0..12 {
            let off = c * ds.dim;
            let n2: f32 = p.centroids[off..off + ds.dim].iter().map(|x| x * x).sum();
            assert!((n2.sqrt() - 1.0).abs() < 1e-3 || n2 < 1e-10, "n={}", n2);
        }
    }
}
