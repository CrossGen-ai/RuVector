//! Lloyd-style k-means codebook training for a single PQ subspace.
//!
//! Kept intentionally small: a few deterministic k-means iterations with
//! k-means++ init. The point of this crate is not to beat a library trainer but
//! to show that mixed-width lanes carry *less* total residual variance than any
//! uniform width at the same byte budget.

use rand::rngs::StdRng;
use rand::Rng;

/// Flat row-major `(k, dim)` codebook.
#[derive(Debug, Clone)]
pub struct Codebook {
    pub k: usize,
    pub dim: usize,
    pub centroids: Vec<f32>,
}

impl Codebook {
    pub fn centroid(&self, idx: usize) -> &[f32] {
        let base = idx * self.dim;
        &self.centroids[base..base + self.dim]
    }

    pub fn centroid_mut(&mut self, idx: usize) -> &mut [f32] {
        let base = idx * self.dim;
        &mut self.centroids[base..base + self.dim]
    }
}

fn dist_sq(a: &[f32], b: &[f32]) -> f32 {
    let mut d = 0.0f32;
    for i in 0..a.len() {
        let delta = a[i] - b[i];
        d += delta * delta;
    }
    d
}

/// Classic k-means++ init.
fn kmeanspp(samples: &[&[f32]], k: usize, rng: &mut StdRng) -> Vec<Vec<f32>> {
    let n = samples.len();
    let dim = samples[0].len();
    let mut centers: Vec<Vec<f32>> = Vec::with_capacity(k);
    let first = rng.gen_range(0..n);
    centers.push(samples[first].to_vec());
    let mut d2: Vec<f32> = samples.iter().map(|s| dist_sq(s, &centers[0])).collect();
    while centers.len() < k {
        let total: f32 = d2.iter().sum();
        if total <= 0.0 {
            // Degenerate: pick a fresh random point.
            centers.push(samples[rng.gen_range(0..n)].to_vec());
        } else {
            let mut target = rng.gen_range(0.0..total);
            let mut pick = 0usize;
            for (i, &p) in d2.iter().enumerate() {
                if target <= p {
                    pick = i;
                    break;
                }
                target -= p;
            }
            centers.push(samples[pick].to_vec());
        }
        let latest = centers.last().unwrap().clone();
        for (i, s) in samples.iter().enumerate() {
            let nd = dist_sq(s, &latest);
            if nd < d2[i] {
                d2[i] = nd;
            }
        }
        // Guard: don't spin forever on a tiny training set.
        if centers.len() > n {
            break;
        }
    }
    // Guard against duplicate-center bug for dim==0 edge case.
    assert!(!centers.is_empty());
    let _ = dim;
    centers
}

/// Train a codebook for one subspace's rows.
pub fn train_subspace_pq(
    rows: &[Vec<f32>],
    k: usize,
    iters: usize,
    rng: &mut StdRng,
) -> Codebook {
    assert!(!rows.is_empty(), "need at least one training row");
    let dim = rows[0].len();
    let n = rows.len();
    let refs: Vec<&[f32]> = rows.iter().map(|r| r.as_slice()).collect();
    let k_eff = k.min(n);

    let init = kmeanspp(&refs, k_eff, rng);
    let mut centroids: Vec<f32> = init.into_iter().flatten().collect();
    // Pad out if k > n with random jitter.
    while centroids.len() < k * dim {
        let pick = rng.gen_range(0..n);
        for &v in rows[pick].iter() {
            centroids.push(v + (rng.gen::<f32>() - 0.5) * 1e-3);
        }
    }

    let mut assignments = vec![0u32; n];
    for _ in 0..iters {
        // Assign.
        for (row_idx, row) in rows.iter().enumerate() {
            let mut best = 0usize;
            let mut best_d = f32::INFINITY;
            for c in 0..k {
                let base = c * dim;
                let d = dist_sq(row, &centroids[base..base + dim]);
                if d < best_d {
                    best_d = d;
                    best = c;
                }
            }
            assignments[row_idx] = best as u32;
        }
        // Accumulate.
        let mut sums = vec![0.0f32; k * dim];
        let mut counts = vec![0u32; k];
        for (row_idx, row) in rows.iter().enumerate() {
            let c = assignments[row_idx] as usize;
            let base = c * dim;
            for i in 0..dim {
                sums[base + i] += row[i];
            }
            counts[c] += 1;
        }
        for c in 0..k {
            if counts[c] == 0 {
                // Re-seed empty cluster on a random row.
                let pick = rng.gen_range(0..n);
                let base = c * dim;
                centroids[base..base + dim].copy_from_slice(&rows[pick]);
            } else {
                let base = c * dim;
                let inv = 1.0 / counts[c] as f32;
                for i in 0..dim {
                    centroids[base + i] = sums[base + i] * inv;
                }
            }
        }
    }

    Codebook {
        k,
        dim,
        centroids,
    }
}

/// Mean squared residual: average L2^2 between a row and its nearest centroid.
pub fn mean_residual(rows: &[Vec<f32>], book: &Codebook) -> f32 {
    let mut acc = 0.0f64;
    for row in rows {
        let mut best = f32::INFINITY;
        for c in 0..book.k {
            let d = dist_sq(row, book.centroid(c));
            if d < best {
                best = d;
            }
        }
        acc += best as f64;
    }
    (acc / rows.len() as f64) as f32
}

/// Encode a single row to its nearest centroid id.
pub fn encode_row(row: &[f32], book: &Codebook) -> u32 {
    let mut best = 0u32;
    let mut best_d = f32::INFINITY;
    for c in 0..book.k {
        let d = dist_sq(row, book.centroid(c));
        if d < best_d {
            best_d = d;
            best = c as u32;
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;

    #[test]
    fn trains_and_reduces_residual() {
        let mut rng = StdRng::seed_from_u64(42);
        let rows: Vec<Vec<f32>> = (0..256)
            .map(|i| {
                let x = (i as f32) * 0.02;
                vec![x.sin(), x.cos(), (0.5 * x).sin(), (0.3 * x).cos()]
            })
            .collect();
        let book = train_subspace_pq(&rows, 16, 10, &mut rng);
        let r = mean_residual(&rows, &book);
        assert!(r < 0.3, "residual too high: {}", r);
    }
}
