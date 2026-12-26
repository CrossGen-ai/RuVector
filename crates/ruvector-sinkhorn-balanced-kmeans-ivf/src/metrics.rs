//! Metric helpers.

use crate::ivf::{Ivf, Variant};
use crate::sq_l2;

/// Coefficient of variation of a vector of counts.
///
/// `std / mean`. Lower is better (more balanced).
pub fn coefficient_of_variation(xs: &[u32]) -> f64 {
    if xs.is_empty() {
        return 0.0;
    }
    let n = xs.len() as f64;
    let mean: f64 = xs.iter().map(|&x| x as f64).sum::<f64>() / n;
    if mean <= 0.0 {
        return 0.0;
    }
    let var: f64 =
        xs.iter().map(|&x| (x as f64 - mean).powi(2)).sum::<f64>() / n;
    var.sqrt() / mean
}

/// Maximum list size divided by mean list size.
pub fn max_over_mean(xs: &[u32]) -> f64 {
    if xs.is_empty() {
        return 0.0;
    }
    let max = *xs.iter().max().unwrap() as f64;
    let mean = xs.iter().map(|&x| x as f64).sum::<f64>() / xs.len() as f64;
    if mean <= 0.0 { 0.0 } else { max / mean }
}

/// A build-time report over one variant.
#[derive(Debug, Clone)]
pub struct BuildReport {
    /// Partitioner used.
    pub variant: Variant,
    /// Build wall-clock (ms).
    pub build_ms: f64,
    /// Coefficient of variation across posting lists.
    pub cv: f64,
    /// Max-list-size / mean-list-size.
    pub max_over_mean: f64,
    /// Smallest list size.
    pub min_list: u32,
    /// Largest list size.
    pub max_list: u32,
    /// Approx bytes held by the index structures (not counting data copy).
    pub index_bytes: usize,
}

impl BuildReport {
    /// Collect a build report from an Ivf index.
    pub fn from_ivf(ivf: &Ivf) -> Self {
        let sizes = &ivf.stats.list_sizes;
        let index_bytes = sizes.iter().map(|&s| s as usize * 4).sum::<usize>()
            + ivf.stats.list_sizes.len() * 4;
        Self {
            variant: ivf.stats.variant,
            build_ms: ivf.stats.build_ms,
            cv: coefficient_of_variation(sizes),
            max_over_mean: max_over_mean(sizes),
            min_list: *sizes.iter().min().unwrap_or(&0),
            max_list: *sizes.iter().max().unwrap_or(&0),
            index_bytes,
        }
    }
}

/// Per-query report.
#[derive(Debug, Clone)]
pub struct QueryReport {
    /// Partitioner used.
    pub variant: Variant,
    /// Mean recall@top_k against brute-force top_k.
    pub recall_at_k: f64,
    /// Mean vectors scanned per query.
    pub mean_scanned: f64,
    /// p50 vectors scanned.
    pub p50_scanned: usize,
    /// p99 vectors scanned.
    pub p99_scanned: usize,
    /// Max vectors scanned.
    pub max_scanned: usize,
    /// Mean wall-clock latency per query (microseconds).
    pub mean_latency_us: f64,
    /// p99 wall-clock latency (microseconds).
    pub p99_latency_us: f64,
}

/// Run queries and build a QueryReport against brute-force ground truth.
pub fn eval_queries(
    ivf: &Ivf,
    data: &[f32],
    n: usize,
    dim: usize,
    queries: &[f32],
    q: usize,
    nprobe: usize,
    top_k: usize,
) -> QueryReport {
    let gt = brute_force_truth(data, n, dim, queries, q, top_k);
    let mut recalls = Vec::with_capacity(q);
    let mut scanned = Vec::with_capacity(q);
    let mut lats_us = Vec::with_capacity(q);

    for qi in 0..q {
        let qv = &queries[qi * dim..(qi + 1) * dim];
        let t0 = std::time::Instant::now();
        let hits = ivf.search(qv, nprobe, top_k);
        let us = t0.elapsed().as_nanos() as f64 / 1000.0;
        lats_us.push(us);
        let scan = ivf.scan_count(qv, nprobe);
        scanned.push(scan);
        let got: std::collections::HashSet<u32> = hits.iter().map(|h| h.id).collect();
        let want: &[u32] = &gt[qi];
        let hit_cnt = want.iter().filter(|id| got.contains(id)).count();
        recalls.push(hit_cnt as f64 / top_k as f64);
    }

    let mut scan_sorted = scanned.clone();
    scan_sorted.sort_unstable();
    let p50 = scan_sorted[scan_sorted.len() / 2];
    let p99 = scan_sorted[((scan_sorted.len() as f64 * 0.99) as usize).min(scan_sorted.len() - 1)];
    let max = *scan_sorted.last().unwrap();
    let mean_scan = scanned.iter().sum::<usize>() as f64 / q as f64;
    let mean_recall = recalls.iter().sum::<f64>() / q as f64;

    let mut lat_sorted = lats_us.clone();
    lat_sorted
        .sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let lat_p99 =
        lat_sorted[((lat_sorted.len() as f64 * 0.99) as usize).min(lat_sorted.len() - 1)];
    let lat_mean = lats_us.iter().sum::<f64>() / q as f64;

    QueryReport {
        variant: ivf.stats.variant,
        recall_at_k: mean_recall,
        mean_scanned: mean_scan,
        p50_scanned: p50,
        p99_scanned: p99,
        max_scanned: max,
        mean_latency_us: lat_mean,
        p99_latency_us: lat_p99,
    }
}

fn brute_force_truth(
    data: &[f32],
    n: usize,
    dim: usize,
    queries: &[f32],
    q: usize,
    top_k: usize,
) -> Vec<Vec<u32>> {
    (0..q)
        .map(|qi| {
            let qv = &queries[qi * dim..(qi + 1) * dim];
            let mut best: Vec<(f32, u32)> = (0..n)
                .map(|i| (sq_l2(qv, &data[i * dim..(i + 1) * dim]), i as u32))
                .collect();
            best.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
            best.into_iter().take(top_k).map(|p| p.1).collect()
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cv_zero_for_uniform() {
        assert_eq!(coefficient_of_variation(&[10, 10, 10, 10]), 0.0);
    }

    #[test]
    fn cv_positive_for_skewed() {
        let cv = coefficient_of_variation(&[1, 2, 3, 100]);
        assert!(cv > 0.5);
    }
}
