//! IVF coarse quantizer via mini-batch k-means on the raw vectors.

use crate::sqr_l2;
use rand::seq::SliceRandom;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

/// A single IVF posting: the ids of the vectors assigned to it.
#[derive(Clone, Default)]
pub struct Posting {
    pub ids: Vec<u32>,
}

pub struct IvfIndex {
    pub dim: usize,
    pub n_coarse: usize,
    pub centroids: Vec<f32>, // n_coarse * dim
    pub postings: Vec<Posting>,
    pub assignment: Vec<u32>, // per-vector coarse id
}

impl IvfIndex {
    /// Train on vectors and assign them.  Returns an index plus the residuals
    /// (x - c_assigned) flattened in the original vector order.
    pub fn train_and_assign(
        vectors: &[f32],
        dim: usize,
        n_coarse: usize,
        iters: usize,
        seed: u64,
    ) -> (Self, Vec<f32>) {
        let n = vectors.len() / dim;
        assert!(n >= n_coarse, "need n >= n_coarse");
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let mut idx: Vec<usize> = (0..n).collect();
        idx.shuffle(&mut rng);
        let mut centroids = vec![0.0f32; n_coarse * dim];
        for c in 0..n_coarse {
            let src = idx[c] * dim;
            centroids[c * dim..(c + 1) * dim].copy_from_slice(&vectors[src..src + dim]);
        }
        let mut assignment = vec![0u32; n];
        for _ in 0..iters {
            // assign
            for i in 0..n {
                let v = &vectors[i * dim..(i + 1) * dim];
                let mut best = 0u32;
                let mut best_d = f32::MAX;
                for c in 0..n_coarse {
                    let d = sqr_l2(v, &centroids[c * dim..(c + 1) * dim]);
                    if d < best_d {
                        best_d = d;
                        best = c as u32;
                    }
                }
                assignment[i] = best;
            }
            // update
            let mut sums = vec![0.0f32; n_coarse * dim];
            let mut counts = vec![0u32; n_coarse];
            for i in 0..n {
                let c = assignment[i] as usize;
                counts[c] += 1;
                let src = i * dim;
                let dst = c * dim;
                for j in 0..dim {
                    sums[dst + j] += vectors[src + j];
                }
            }
            for c in 0..n_coarse {
                if counts[c] > 0 {
                    let inv = 1.0 / counts[c] as f32;
                    for j in 0..dim {
                        centroids[c * dim + j] = sums[c * dim + j] * inv;
                    }
                } else {
                    // revive from random vector
                    let r = rng.get_seed()[0] as usize * 7 + c;
                    let r = r % n;
                    centroids[c * dim..(c + 1) * dim]
                        .copy_from_slice(&vectors[r * dim..(r + 1) * dim]);
                }
            }
        }
        // Build postings and residuals.
        let mut postings = vec![Posting::default(); n_coarse];
        for i in 0..n {
            postings[assignment[i] as usize].ids.push(i as u32);
        }
        let mut residuals = vec![0.0f32; n * dim];
        for i in 0..n {
            let c = assignment[i] as usize;
            let v = &vectors[i * dim..(i + 1) * dim];
            let cv = &centroids[c * dim..(c + 1) * dim];
            for j in 0..dim {
                residuals[i * dim + j] = v[j] - cv[j];
            }
        }
        (
            Self {
                dim,
                n_coarse,
                centroids,
                postings,
                assignment,
            },
            residuals,
        )
    }

    /// Return the closest `nprobe` coarse centroid ids, ascending by distance.
    pub fn probe(&self, q: &[f32], nprobe: usize) -> Vec<(u32, f32)> {
        let mut dists: Vec<(u32, f32)> = (0..self.n_coarse)
            .map(|c| (c as u32, sqr_l2(q, &self.centroids[c * self.dim..(c + 1) * self.dim])))
            .collect();
        dists.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap());
        dists.truncate(nprobe);
        dists
    }

    /// Returns (q - c_p).
    pub fn residual(&self, q: &[f32], posting_id: u32) -> Vec<f32> {
        let c = &self.centroids[posting_id as usize * self.dim..(posting_id as usize + 1) * self.dim];
        q.iter().zip(c).map(|(a, b)| a - b).collect()
    }
}
