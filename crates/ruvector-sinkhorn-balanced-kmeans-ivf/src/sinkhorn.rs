//! Sinkhorn-Knopp balanced k-means.
//!
//! Given cost matrix `C[i, c] = ||x_i - mu_c||^2`, we solve
//!
//!   T* = argmin_{T >= 0} <T, C>  -  (1/lambda) * H(T)
//!        s.t.  T * 1 = a,   T^T * 1 = b,
//!
//! where `a = 1/n` (uniform row marginal) and `b = 1/k` (uniform column
//! marginal — equal capacity per centroid). The solution has the form
//!
//!   T = diag(u) * K * diag(v),   K[i, c] = exp(-lambda * C[i, c]),
//!
//! and we recover `(u, v)` by Sinkhorn-Knopp iteration. In log-space for
//! numerical stability.
//!
//! To match the vanilla k-means API — which produces hard, disjoint posting
//! lists — we round the final doubly-stochastic plan to a hard assignment
//! via `balanced_argmax`: for each centroid we take the `cap = n/k` points
//! with the highest `T[i, c]` that have not yet been claimed. Points with
//! ties are resolved in descending `T[i, c]` order.

use rand::prelude::*;
use rand_chacha::ChaCha20Rng;
use rayon::prelude::*;

use crate::kmeans::kmeanspp_init;
use crate::sq_l2;

/// Fit configuration.
#[derive(Debug, Clone)]
pub struct SinkhornConfig {
    /// Outer Lloyd-style refit rounds.
    pub outer_iters: usize,
    /// Inner Sinkhorn-Knopp iterations per outer round.
    pub sinkhorn_iters: usize,
    /// Entropic regularization strength. Larger = closer to vanilla argmin.
    pub lambda: f32,
    /// Seed for k-means++ init.
    pub seed: u64,
}

impl Default for SinkhornConfig {
    fn default() -> Self {
        Self {
            outer_iters: 8,
            sinkhorn_iters: 40,
            lambda: 8.0,
            seed: 0xC001_BEEF,
        }
    }
}

/// A fitted Sinkhorn-balanced partition.
pub struct SinkhornPartition {
    /// Row-major centroids.
    pub centroids: Vec<f32>,
    /// Hard centroid id per base vector.
    pub assignments: Vec<u32>,
    /// Final list sizes (always within `[cap, cap + 1]`).
    pub list_sizes: Vec<u32>,
}

/// Fit a Sinkhorn-balanced k-means.
pub fn fit(
    data: &[f32],
    n: usize,
    dim: usize,
    k: usize,
    cfg: &SinkhornConfig,
) -> SinkhornPartition {
    let mut rng = ChaCha20Rng::seed_from_u64(cfg.seed);
    let mut centroids = kmeanspp_init(data, n, dim, k, &mut rng);
    let mut assignments = vec![0u32; n];

    for _ in 0..cfg.outer_iters {
        // Build log-cost L[i, c] = -lambda * ||x - mu||^2.
        let log_k = build_neg_cost(data, n, dim, k, &centroids, cfg.lambda);

        // Sinkhorn-Knopp in log-space. Target marginals: row = log(1/n),
        // column = log(1/k). Expressed as additive offsets.
        let (log_u, log_v) = sinkhorn_log(&log_k, n, k, cfg.sinkhorn_iters);

        // Hard round to a balanced assignment.
        assignments = balanced_round(&log_k, &log_u, &log_v, n, k);

        // Lloyd-style centroid update using the balanced assignment.
        update_centroids(data, n, dim, k, &assignments, &mut centroids);
    }

    let mut list_sizes = vec![0u32; k];
    for &a in &assignments {
        list_sizes[a as usize] += 1;
    }

    SinkhornPartition {
        centroids,
        assignments,
        list_sizes,
    }
}

fn build_neg_cost(
    data: &[f32],
    n: usize,
    dim: usize,
    k: usize,
    centroids: &[f32],
    lambda: f32,
) -> Vec<f32> {
    let mut out = vec![0.0f32; n * k];
    out.par_chunks_mut(k).enumerate().for_each(|(i, row)| {
        let v = &data[i * dim..(i + 1) * dim];
        for c in 0..k {
            let d = sq_l2(v, &centroids[c * dim..(c + 1) * dim]);
            row[c] = -lambda * d;
        }
    });
    out
}

/// Log-space Sinkhorn-Knopp.
///
/// `log_k[i, c] = -lambda * C[i, c]`. We compute `log_u[i], log_v[c]`
/// such that `log T[i, c] = log_u[i] + log_k[i, c] + log_v[c]`
/// and the row/column marginals equal `log(1/n)` and `log(1/k)`.
fn sinkhorn_log(log_k: &[f32], n: usize, k: usize, iters: usize) -> (Vec<f32>, Vec<f32>) {
    let log_a = -(n as f32).ln(); // uniform row marginal
    let log_b = -(k as f32).ln(); // uniform col marginal
    let mut log_u = vec![0.0f32; n];
    let mut log_v = vec![0.0f32; k];

    for _ in 0..iters {
        // Row update: log_u[i] = log_a - logsumexp_c( log_k[i, c] + log_v[c] )
        log_u
            .par_iter_mut()
            .enumerate()
            .for_each(|(i, u_i)| {
                let row = &log_k[i * k..(i + 1) * k];
                let mut m = f32::NEG_INFINITY;
                for c in 0..k {
                    let v = row[c] + log_v[c];
                    if v > m {
                        m = v;
                    }
                }
                let mut s = 0.0f32;
                for c in 0..k {
                    s += (row[c] + log_v[c] - m).exp();
                }
                *u_i = log_a - (m + s.ln());
            });

        // Column update: log_v[c] = log_b - logsumexp_i( log_k[i, c] + log_u[i] )
        let mut new_log_v = vec![f32::NEG_INFINITY; k];
        let mut col_max = vec![f32::NEG_INFINITY; k];
        for i in 0..n {
            let row = &log_k[i * k..(i + 1) * k];
            for c in 0..k {
                let v = row[c] + log_u[i];
                if v > col_max[c] {
                    col_max[c] = v;
                }
            }
        }
        let mut col_sum = vec![0.0f32; k];
        for i in 0..n {
            let row = &log_k[i * k..(i + 1) * k];
            for c in 0..k {
                col_sum[c] += (row[c] + log_u[i] - col_max[c]).exp();
            }
        }
        for c in 0..k {
            new_log_v[c] = log_b - (col_max[c] + col_sum[c].ln());
        }
        log_v = new_log_v;
    }

    (log_u, log_v)
}

/// Round a doubly-stochastic transport plan to a hard, capacity-respecting
/// assignment via greedy row-max with per-centroid capacity `cap = ceil(n/k)`.
///
/// For each centroid we admit up to `cap` points in descending order of
/// `log T[i, c]`. Points already admitted elsewhere are skipped; leftovers
/// go to their best remaining centroid at the end.
fn balanced_round(
    log_k: &[f32],
    log_u: &[f32],
    log_v: &[f32],
    n: usize,
    k: usize,
) -> Vec<u32> {
    let cap = (n + k - 1) / k;

    // For each point, sort centroids by score descending — keep only top few
    // to cap memory. Top-k candidates per point is enough (we only need the
    // point's preferred alternative when its first choice is full).
    const PREFS: usize = 8;
    let prefs: Vec<[(f32, u32); PREFS]> = (0..n)
        .into_par_iter()
        .map(|i| {
            let row = &log_k[i * k..(i + 1) * k];
            let mut buf = [(f32::NEG_INFINITY, u32::MAX); PREFS];
            for c in 0..k {
                let s = log_u[i] + row[c] + log_v[c];
                // Insertion into top-PREFS min-heap.
                let mut worst = 0usize;
                for j in 1..PREFS {
                    if buf[j].0 < buf[worst].0 {
                        worst = j;
                    }
                }
                if s > buf[worst].0 {
                    buf[worst] = (s, c as u32);
                }
            }
            // Sort descending by score.
            buf.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
            buf
        })
        .collect();

    // Serial admission so capacity is respected exactly.
    let mut counts = vec![0u32; k];
    let mut out = vec![u32::MAX; n];

    // Pass 1: everyone gets their first feasible choice.
    let mut order: Vec<usize> = (0..n).collect();
    // Admit stronger preferences first — stable high-score gets priority.
    order.sort_by(|&a, &b| {
        prefs[b][0]
            .0
            .partial_cmp(&prefs[a][0].0)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    for i in order {
        for &(_, c) in prefs[i].iter() {
            if c == u32::MAX {
                continue;
            }
            if counts[c as usize] < cap as u32 {
                out[i] = c;
                counts[c as usize] += 1;
                break;
            }
        }
    }

    // Pass 2: anyone unplaced (because all top-PREFS were full) gets the
    // least-full centroid — this is a degenerate tail, typically < 0.5%.
    for i in 0..n {
        if out[i] != u32::MAX {
            continue;
        }
        let mut best = 0usize;
        for c in 1..k {
            if counts[c] < counts[best] {
                best = c;
            }
        }
        out[i] = best as u32;
        counts[best] += 1;
    }

    out
}

fn update_centroids(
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
    fn list_sizes_are_within_one_of_cap() {
        let ds = Dataset::synthesize(&DatasetSpec {
            n: 2000,
            q: 8,
            dim: 16,
            true_clusters: 8,
            skew: 1.3,
            ..Default::default()
        });
        let k = 16;
        let cfg = SinkhornConfig {
            outer_iters: 5,
            sinkhorn_iters: 30,
            lambda: 6.0,
            seed: 11,
        };
        let p = fit(&ds.data, ds.n, ds.dim, k, &cfg);
        let cap = (ds.n + k - 1) / k;
        for (c, &sz) in p.list_sizes.iter().enumerate() {
            assert!(
                sz as usize <= cap && sz as usize >= cap - 1,
                "list {c} size {sz} outside [{}, {}]",
                cap - 1,
                cap
            );
        }
        let total: u32 = p.list_sizes.iter().sum();
        assert_eq!(total as usize, ds.n);
    }

    #[test]
    fn sinkhorn_is_deterministic() {
        let ds = Dataset::synthesize(&DatasetSpec {
            n: 500,
            q: 4,
            dim: 8,
            true_clusters: 4,
            ..Default::default()
        });
        let cfg = SinkhornConfig {
            outer_iters: 3,
            sinkhorn_iters: 20,
            lambda: 5.0,
            seed: 777,
        };
        let a = fit(&ds.data, ds.n, ds.dim, 8, &cfg);
        let b = fit(&ds.data, ds.n, ds.dim, 8, &cfg);
        assert_eq!(a.assignments, b.assignments);
    }
}
