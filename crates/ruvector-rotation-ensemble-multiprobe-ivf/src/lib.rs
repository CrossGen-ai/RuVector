//! Rotation-Ensemble Multi-Probe IVF (RE-MP-IVF)
//!
//! Core idea: When probing an IVF index near the Voronoi boundary of a query,
//! the deterministic top-K centroid list often misses the true owner of the
//! nearest neighbor. Instead of enlarging K linearly, we rotate the query by
//! several independent random orthogonal matrices and take the union of each
//! rotation's top-p centroids. Because different rotations distort the
//! distance landscape in independent directions, the ensemble recovers more
//! of the correct cells for the same total probe budget.
//!
//! This crate exposes a small trait hierarchy so backends can evolve
//! independently, and ships three measured probe strategies:
//!   * `TopKProbe`                : baseline deterministic top-K.
//!   * `GaussianJitterProbe`      : add i.i.d. Gaussian noise to the query.
//!   * `RotationEnsembleProbe`    : K Hadamard-based random orthogonal
//!                                   rotations, each contributes top-p probes.
//!
//! The implementation is pure Rust and depends only on `rand`.

use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha12Rng;
use std::collections::BTreeSet;

pub mod ivf;
pub mod probe;
pub mod rotation;

pub use ivf::{IvfIndex, Posting};
pub use probe::{GaussianJitterProbe, MultiProbeStrategy, ProbeStats, RotationEnsembleProbe, TopKProbe};
pub use rotation::HadamardRotation;

/// Compute squared L2 distance between two slices of equal length.
#[inline]
pub fn l2_sq(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let mut acc = 0.0f32;
    for i in 0..a.len() {
        let d = a[i] - b[i];
        acc += d * d;
    }
    acc
}

/// Deterministic RNG from a 64-bit seed.
pub fn seeded_rng(seed: u64) -> ChaCha12Rng {
    ChaCha12Rng::seed_from_u64(seed)
}

/// K-means++ seeding then a fixed number of Lloyd iterations.
///
/// Returns `nlist` centroids each of dimension `dim`.
pub fn kmeans(data: &[Vec<f32>], nlist: usize, iters: usize, seed: u64) -> Vec<Vec<f32>> {
    assert!(!data.is_empty());
    let dim = data[0].len();
    let mut rng = seeded_rng(seed);

    // k-means++ seeding.
    let mut centroids: Vec<Vec<f32>> = Vec::with_capacity(nlist);
    centroids.push(data[rng.gen_range(0..data.len())].clone());
    while centroids.len() < nlist {
        let mut weights = Vec::with_capacity(data.len());
        let mut total = 0.0f64;
        for v in data {
            let mut m = f32::INFINITY;
            for c in &centroids {
                let d = l2_sq(v, c);
                if d < m {
                    m = d;
                }
            }
            weights.push(m as f64);
            total += m as f64;
        }
        if total <= 0.0 {
            centroids.push(data[rng.gen_range(0..data.len())].clone());
            continue;
        }
        let mut target = rng.gen::<f64>() * total;
        let mut idx = 0usize;
        for (i, w) in weights.iter().enumerate() {
            target -= *w;
            if target <= 0.0 {
                idx = i;
                break;
            }
        }
        centroids.push(data[idx].clone());
    }

    // Lloyd iterations.
    for _ in 0..iters {
        let mut sums = vec![vec![0.0f32; dim]; nlist];
        let mut counts = vec![0usize; nlist];
        for v in data {
            let mut best = 0usize;
            let mut best_d = f32::INFINITY;
            for (i, c) in centroids.iter().enumerate() {
                let d = l2_sq(v, c);
                if d < best_d {
                    best_d = d;
                    best = i;
                }
            }
            for j in 0..dim {
                sums[best][j] += v[j];
            }
            counts[best] += 1;
        }
        for i in 0..nlist {
            if counts[i] > 0 {
                let c = counts[i] as f32;
                for j in 0..dim {
                    sums[i][j] /= c;
                }
                centroids[i] = sums[i].clone();
            }
        }
    }

    centroids
}

/// Compute exact ground-truth top-k neighbor ids by brute force.
pub fn brute_force_topk(query: &[f32], data: &[Vec<f32>], k: usize) -> Vec<usize> {
    let mut all: Vec<(f32, usize)> =
        data.iter().enumerate().map(|(i, v)| (l2_sq(query, v), i)).collect();
    all.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
    all.into_iter().take(k).map(|(_, i)| i).collect()
}

/// Union two sorted vectors of centroid ids into a deduplicated Vec.
#[inline]
pub(crate) fn dedup_union(mut xs: Vec<usize>) -> Vec<usize> {
    let s: BTreeSet<usize> = xs.drain(..).collect();
    s.into_iter().collect()
}
