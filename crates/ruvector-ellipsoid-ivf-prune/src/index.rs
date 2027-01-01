//! IVF index with pluggable per-cell lower-bound models.
//!
//! The index is deliberately simple: Lloyd's k-means to fit centroids, one
//! assignment pass, per-cell bound fit, and a linear posting-list scan at
//! query time.  The only thing we change across variants is the bound model
//! (`SphericalBound` vs `EllipsoidBound` with various ranks), so any speedup
//! we measure is traceable to the bound alone.

use crate::bound::{CellBound, EllipsoidBound, SphericalBound};
use crate::data::Rng;
use crate::ellipsoid::fit_ellipsoid;

/// What bound model to build for each cell.
#[derive(Clone, Copy, Debug)]
pub enum BoundKind {
    /// Single scalar: cell-max-radius.
    Spherical,
    /// Rank-`r` ellipsoid plus one scalar for the orthogonal residual.
    Ellipsoid { rank: usize },
}

#[derive(Clone, Debug)]
pub struct SearchConfig {
    pub k: usize,
    pub nprobe: usize,
}

#[derive(Debug, Default, Clone)]
pub struct IvfStats {
    /// Number of cells actually scanned in full (bound did not prune).
    pub cells_scanned: usize,
    /// Number of cells skipped via the bound.
    pub cells_pruned: usize,
    /// Number of full distance computations against cell members.
    pub full_distances: usize,
    /// Number of bound evaluations performed.
    pub bound_evals: usize,
}

/// IVF index holding centroids, per-cell posting lists, and per-cell bounds.
pub struct IvfEllipsoidIndex {
    dim: usize,
    pub centroids: Vec<Vec<f32>>,
    pub postings: Vec<Vec<usize>>,
    pub vectors: Vec<Vec<f32>>,
    spherical: Vec<SphericalBound>,
    ellipsoid: Option<Vec<EllipsoidBound>>,
    pub bound_kind: BoundKind,
}

impl IvfEllipsoidIndex {
    /// Build an IVF index over `vectors` with `nlist` cells and the given
    /// bound model.  Uses Lloyd's k-means with `kmeans_iters` passes seeded
    /// deterministically from `seed`.
    pub fn build(
        vectors: Vec<Vec<f32>>,
        nlist: usize,
        bound_kind: BoundKind,
        kmeans_iters: usize,
        seed: u64,
    ) -> Self {
        assert!(!vectors.is_empty());
        let dim = vectors[0].len();
        let centroids = kmeans(&vectors, nlist, kmeans_iters, seed);
        let mut postings: Vec<Vec<usize>> = vec![Vec::new(); nlist];
        for (i, v) in vectors.iter().enumerate() {
            let c = argmin_centroid(v, &centroids);
            postings[c].push(i);
        }

        // Spherical bound: always computed (serves as the baseline and as
        // a sanity floor the ellipsoid bound must never drop below).
        let spherical: Vec<SphericalBound> = postings
            .iter()
            .zip(centroids.iter())
            .map(|(p, c)| {
                let mut maxr = 0.0f32;
                for &i in p {
                    let d2: f32 = vectors[i]
                        .iter()
                        .zip(c.iter())
                        .map(|(a, b)| {
                            let d = a - b;
                            d * d
                        })
                        .sum();
                    let d = d2.sqrt();
                    if d > maxr {
                        maxr = d;
                    }
                }
                SphericalBound { max_radius: maxr }
            })
            .collect();

        let ellipsoid = match bound_kind {
            BoundKind::Spherical => None,
            BoundKind::Ellipsoid { rank } => {
                let mut bounds = Vec::with_capacity(nlist);
                for (p, c) in postings.iter().zip(centroids.iter()) {
                    let refs: Vec<&[f32]> =
                        p.iter().map(|&i| vectors[i].as_slice()).collect();
                    bounds.push(fit_ellipsoid(&refs, c, rank, 10));
                }
                Some(bounds)
            }
        };

        Self {
            dim,
            centroids,
            postings,
            vectors,
            spherical,
            ellipsoid,
            bound_kind,
        }
    }

    /// Search with the configured bound.  Returns (top_k, stats).
    pub fn search(
        &self,
        query: &[f32],
        cfg: &SearchConfig,
    ) -> (Vec<(usize, f32)>, IvfStats) {
        assert_eq!(query.len(), self.dim);
        let mut stats = IvfStats::default();

        // 1. Coarse probe: rank centroids by squared distance, take top nprobe.
        let mut probes: Vec<(usize, f32)> = self
            .centroids
            .iter()
            .enumerate()
            .map(|(i, c)| (i, sq_dist(query, c)))
            .collect();
        probes.sort_unstable_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));
        probes.truncate(cfg.nprobe);

        // 2. Min-heap of size k, backed by a Vec (small k so linear ok).
        let mut topk: Vec<(usize, f32)> = Vec::with_capacity(cfg.k + 1);
        let mut kth_sq = f32::INFINITY;

        for (cell, _centroid_d2) in &probes {
            let centroid = &self.centroids[*cell];
            stats.bound_evals += 1;
            let bound_sq = match self.bound_kind {
                BoundKind::Spherical => self.spherical[*cell].lower_bound_sq(query, centroid),
                BoundKind::Ellipsoid { .. } => {
                    let ell_sq = self.ellipsoid.as_ref().unwrap()[*cell]
                        .lower_bound_sq(query, centroid);
                    // Use the TIGHTER of the two bounds; both are valid, so
                    // taking the max is safe and strictly improves pruning.
                    let sph_sq = self.spherical[*cell].lower_bound_sq(query, centroid);
                    ell_sq.max(sph_sq)
                }
            };
            if bound_sq >= kth_sq {
                stats.cells_pruned += 1;
                continue;
            }
            stats.cells_scanned += 1;

            // Full scan of this posting list.
            for &idx in &self.postings[*cell] {
                stats.full_distances += 1;
                let d2 = sq_dist(query, &self.vectors[idx]);
                if d2 < kth_sq || topk.len() < cfg.k {
                    insert_sorted(&mut topk, idx, d2, cfg.k);
                    if topk.len() == cfg.k {
                        kth_sq = topk[topk.len() - 1].1;
                    }
                }
            }
        }

        (topk, stats)
    }
}

/// Exact brute-force scan, used to compute ground-truth recall.
pub fn exact_topk(query: &[f32], vectors: &[Vec<f32>], k: usize) -> Vec<(usize, f32)> {
    let mut all: Vec<(usize, f32)> = vectors
        .iter()
        .enumerate()
        .map(|(i, v)| (i, sq_dist(query, v)))
        .collect();
    all.sort_unstable_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));
    all.truncate(k);
    all
}

fn insert_sorted(topk: &mut Vec<(usize, f32)>, idx: usize, d2: f32, k: usize) {
    let pos = topk
        .binary_search_by(|p| p.1.partial_cmp(&d2).unwrap_or(std::cmp::Ordering::Equal))
        .unwrap_or_else(|p| p);
    topk.insert(pos, (idx, d2));
    if topk.len() > k {
        topk.truncate(k);
    }
}

fn argmin_centroid(v: &[f32], centroids: &[Vec<f32>]) -> usize {
    let mut best = 0usize;
    let mut best_d = f32::INFINITY;
    for (i, c) in centroids.iter().enumerate() {
        let d = sq_dist(v, c);
        if d < best_d {
            best_d = d;
            best = i;
        }
    }
    best
}

fn kmeans(points: &[Vec<f32>], k: usize, iters: usize, seed: u64) -> Vec<Vec<f32>> {
    let d = points[0].len();
    let mut rng = Rng::new(seed);

    // Seed with `k` distinct points (simple, not k-means++ — good enough here).
    let mut centroids: Vec<Vec<f32>> = Vec::with_capacity(k);
    let mut seen = std::collections::HashSet::new();
    while centroids.len() < k {
        let idx = (rng.next_u64() % points.len() as u64) as usize;
        if seen.insert(idx) {
            centroids.push(points[idx].clone());
        }
        if seen.len() == points.len() {
            // Unlikely unless k >= n; just pad by cloning.
            while centroids.len() < k {
                centroids.push(points[centroids.len() % points.len()].clone());
            }
        }
    }

    for _ in 0..iters {
        // Assign
        let mut sums = vec![vec![0.0f32; d]; k];
        let mut counts = vec![0usize; k];
        for p in points {
            let c = argmin_centroid(p, &centroids);
            counts[c] += 1;
            for j in 0..d {
                sums[c][j] += p[j];
            }
        }
        // Update
        for c in 0..k {
            if counts[c] > 0 {
                for j in 0..d {
                    centroids[c][j] = sums[c][j] / counts[c] as f32;
                }
            }
        }
    }
    centroids
}

#[inline]
fn sq_dist(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let mut s = 0.0f32;
    for i in 0..a.len() {
        let d = a[i] - b[i];
        s += d * d;
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::anisotropic_gmm;

    #[test]
    fn ellipsoid_never_under_prunes_relative_to_spherical() {
        // Recall must be identical: both bounds are sound, we take the tighter.
        let (pts, _) = anisotropic_gmm(400, 16, 8, 99);
        let queries = crate::data::make_queries(20, 16, 8, 1001);
        let k = 10;

        let sph = IvfEllipsoidIndex::build(pts.clone(), 16, BoundKind::Spherical, 8, 7);
        let ell = IvfEllipsoidIndex::build(pts, 16, BoundKind::Ellipsoid { rank: 4 }, 8, 7);

        for q in &queries {
            let cfg = SearchConfig { k, nprobe: 8 };
            let (s_res, _) = sph.search(q, &cfg);
            let (e_res, _) = ell.search(q, &cfg);
            // Same top-k set (ignoring order ties).
            let sset: std::collections::BTreeSet<usize> =
                s_res.iter().map(|(i, _)| *i).collect();
            let eset: std::collections::BTreeSet<usize> =
                e_res.iter().map(|(i, _)| *i).collect();
            assert_eq!(sset, eset, "ellipsoid diverged from spherical recall");
        }
    }

    #[test]
    fn ellipsoid_prunes_at_least_as_much_as_spherical() {
        let (pts, _) = anisotropic_gmm(400, 16, 8, 42);
        let queries = crate::data::make_queries(50, 16, 8, 99);
        let cfg = SearchConfig { k: 10, nprobe: 8 };

        let sph = IvfEllipsoidIndex::build(pts.clone(), 16, BoundKind::Spherical, 8, 7);
        let ell = IvfEllipsoidIndex::build(pts, 16, BoundKind::Ellipsoid { rank: 4 }, 8, 7);

        let mut s_total = 0usize;
        let mut e_total = 0usize;
        for q in &queries {
            s_total += sph.search(q, &cfg).1.cells_pruned;
            e_total += ell.search(q, &cfg).1.cells_pruned;
        }
        // The ellipsoid variant must prune >= as many cells as spherical,
        // since we take max(ell, sph) as the bound.
        assert!(
            e_total >= s_total,
            "ellipsoid pruned fewer cells ({e_total}) than spherical ({s_total})"
        );
    }
}
