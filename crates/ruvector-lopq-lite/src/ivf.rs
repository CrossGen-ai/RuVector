//! IVF coarse quantizer: trains K cluster centroids via Lloyd k-means and
//! produces per-cell posting lists of residual vectors.

use crate::math::{kmeans, l2_sq};

#[derive(Clone)]
pub struct IvfCoarse {
    pub d: usize,
    pub k: usize,
    pub centroids: Vec<f32>, // [k * d]
}

impl IvfCoarse {
    pub fn train(data: &[f32], n: usize, d: usize, k: usize, iters: usize, seed: u64) -> Self {
        let (centroids, _assign) = kmeans(data, n, d, k, iters, seed);
        Self { d, k, centroids }
    }

    /// Assign every vector to its closest cell.
    pub fn assign_all(&self, data: &[f32], n: usize) -> Vec<u32> {
        let mut out = vec![0u32; n];
        for i in 0..n {
            out[i] = self.nearest(&data[i * self.d..(i + 1) * self.d]);
        }
        out
    }

    pub fn nearest(&self, x: &[f32]) -> u32 {
        let mut best = 0u32;
        let mut bd = f32::INFINITY;
        for c in 0..self.k {
            let d = l2_sq(x, &self.centroids[c * self.d..(c + 1) * self.d]);
            if d < bd {
                bd = d;
                best = c as u32;
            }
        }
        best
    }

    /// Return the `nprobe` closest cells to `x`, sorted by distance.
    pub fn probe(&self, x: &[f32], nprobe: usize) -> Vec<(u32, f32)> {
        let mut dists: Vec<(u32, f32)> = (0..self.k as u32)
            .map(|c| (c, l2_sq(x, &self.centroids[c as usize * self.d..(c as usize + 1) * self.d])))
            .collect();
        dists.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap());
        dists.truncate(nprobe);
        dists
    }

    /// Reconstruct residuals for the whole dataset.
    /// Output layout: residual_i = data_i - centroid_{assign_i}, in the same flat order.
    pub fn residuals(&self, data: &[f32], n: usize, assign: &[u32]) -> Vec<f32> {
        let mut out = vec![0.0f32; n * self.d];
        for i in 0..n {
            let c = assign[i] as usize;
            for j in 0..self.d {
                out[i * self.d + j] = data[i * self.d + j] - self.centroids[c * self.d + j];
            }
        }
        out
    }

    pub fn memory_bytes(&self) -> usize {
        self.centroids.len() * 4
    }
}

/// Group vector indices by cell. Returns `cell -> Vec<index>`.
pub fn posting_lists(assign: &[u32], k: usize) -> Vec<Vec<u32>> {
    let mut posts: Vec<Vec<u32>> = (0..k).map(|_| Vec::new()).collect();
    for (i, &c) in assign.iter().enumerate() {
        posts[c as usize].push(i as u32);
    }
    posts
}
