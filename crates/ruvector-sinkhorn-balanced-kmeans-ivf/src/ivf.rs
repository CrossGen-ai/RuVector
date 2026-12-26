//! IVF index that works with any of the three partitioners.

use std::time::Instant;

use crate::kmeans::{self, BaselineKind};
use crate::sinkhorn::{self, SinkhornConfig};
use crate::sq_l2;

/// Which partitioner to use for the IVF.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Variant {
    /// Vanilla Lloyd k-means (baseline).
    Lloyd,
    /// Spherical k-means (cosine).
    Spherical,
    /// Sinkhorn-balanced k-means.
    SinkhornBalanced,
}

/// Build statistics captured during index construction.
#[derive(Debug, Clone)]
pub struct IvfBuildStats {
    /// Which partitioner was used.
    pub variant: Variant,
    /// Wall-clock build time in milliseconds.
    pub build_ms: f64,
    /// Final posting list sizes.
    pub list_sizes: Vec<u32>,
}

/// One search hit.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SearchResult {
    /// Base vector id.
    pub id: u32,
    /// Squared L2 distance.
    pub dist: f32,
}

/// IVF index.
pub struct Ivf {
    centroids: Vec<f32>,
    dim: usize,
    k: usize,
    /// For each list, the ids of its members.
    lists: Vec<Vec<u32>>,
    /// Flat copy of the data for scan.
    data: Vec<f32>,
    /// Build stats.
    pub stats: IvfBuildStats,
}

impl Ivf {
    /// Build an IVF index over `data`.
    pub fn build(
        data: &[f32],
        n: usize,
        dim: usize,
        k: usize,
        variant: Variant,
        seed: u64,
    ) -> Self {
        let t0 = Instant::now();
        let (centroids, assignments) = match variant {
            Variant::Lloyd => {
                let p = kmeans::fit(data, n, dim, k, 15, seed, BaselineKind::Lloyd);
                (p.centroids, p.assignments)
            }
            Variant::Spherical => {
                let p = kmeans::fit(data, n, dim, k, 15, seed, BaselineKind::Spherical);
                (p.centroids, p.assignments)
            }
            Variant::SinkhornBalanced => {
                let cfg = SinkhornConfig {
                    outer_iters: 8,
                    sinkhorn_iters: 40,
                    lambda: 6.0,
                    seed,
                };
                let p = sinkhorn::fit(data, n, dim, k, &cfg);
                (p.centroids, p.assignments)
            }
        };
        let build_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let mut lists: Vec<Vec<u32>> = (0..k).map(|_| Vec::new()).collect();
        for i in 0..n {
            lists[assignments[i] as usize].push(i as u32);
        }
        let list_sizes: Vec<u32> = lists.iter().map(|l| l.len() as u32).collect();

        Self {
            centroids,
            dim,
            k,
            lists,
            data: data.to_vec(),
            stats: IvfBuildStats {
                variant,
                build_ms,
                list_sizes,
            },
        }
    }

    /// Return the top-`top_k` nearest base vectors by searching `nprobe`
    /// closest centroids.
    pub fn search(&self, query: &[f32], nprobe: usize, top_k: usize) -> Vec<SearchResult> {
        // Score centroids.
        let mut cent_scores: Vec<(f32, u32)> = (0..self.k)
            .map(|c| {
                let d = sq_l2(query, &self.centroids[c * self.dim..(c + 1) * self.dim]);
                (d, c as u32)
            })
            .collect();
        cent_scores.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));

        // Scan selected lists.
        let n_use = nprobe.min(self.k);
        let mut heap: Vec<SearchResult> = Vec::with_capacity(top_k + 1);
        for probe in &cent_scores[..n_use] {
            for &id in &self.lists[probe.1 as usize] {
                let off = id as usize * self.dim;
                let d = sq_l2(query, &self.data[off..off + self.dim]);
                if heap.len() < top_k {
                    heap.push(SearchResult { id, dist: d });
                    heap.sort_by(|a, b| {
                        b.dist.partial_cmp(&a.dist).unwrap_or(std::cmp::Ordering::Equal)
                    });
                } else if d < heap[0].dist {
                    heap[0] = SearchResult { id, dist: d };
                    heap.sort_by(|a, b| {
                        b.dist.partial_cmp(&a.dist).unwrap_or(std::cmp::Ordering::Equal)
                    });
                }
            }
        }
        heap.sort_by(|a, b| a.dist.partial_cmp(&b.dist).unwrap_or(std::cmp::Ordering::Equal));
        heap
    }

    /// Return the number of vectors scanned when probing the `nprobe` best
    /// centroids for `query`. Used for the latency-balance analysis.
    pub fn scan_count(&self, query: &[f32], nprobe: usize) -> usize {
        let mut cent_scores: Vec<(f32, u32)> = (0..self.k)
            .map(|c| {
                let d = sq_l2(query, &self.centroids[c * self.dim..(c + 1) * self.dim]);
                (d, c as u32)
            })
            .collect();
        cent_scores.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
        let n_use = nprobe.min(self.k);
        cent_scores[..n_use]
            .iter()
            .map(|p| self.lists[p.1 as usize].len())
            .sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::{Dataset, DatasetSpec};

    #[test]
    fn ivf_finds_near_neighbor() {
        let ds = Dataset::synthesize(&DatasetSpec {
            n: 3000,
            q: 20,
            dim: 32,
            true_clusters: 8,
            ..Default::default()
        });
        let ivf = Ivf::build(&ds.data, ds.n, ds.dim, 32, Variant::SinkhornBalanced, 1);
        let r = ivf.search(ds.query(0), 8, 5);
        assert_eq!(r.len(), 5);
        // Distances must be monotonic.
        for pair in r.windows(2) {
            assert!(pair[0].dist <= pair[1].dist);
        }
    }

    #[test]
    fn sinkhorn_lists_more_balanced_than_lloyd() {
        let ds = Dataset::synthesize(&DatasetSpec {
            n: 5000,
            q: 20,
            dim: 32,
            true_clusters: 8,
            skew: 1.4,
            ..Default::default()
        });
        let a = Ivf::build(&ds.data, ds.n, ds.dim, 32, Variant::Lloyd, 2);
        let b = Ivf::build(&ds.data, ds.n, ds.dim, 32, Variant::SinkhornBalanced, 2);
        let cv_a = crate::metrics::coefficient_of_variation(&a.stats.list_sizes);
        let cv_b = crate::metrics::coefficient_of_variation(&b.stats.list_sizes);
        assert!(
            cv_b + 0.05 < cv_a,
            "Sinkhorn CV ({cv_b:.3}) must beat Lloyd CV ({cv_a:.3}) by >= 0.05",
        );
    }
}
