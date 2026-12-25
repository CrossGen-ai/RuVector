//! bandit-nprobe-ivf: Thompson-sampled per-query `nprobe` for IVF search.
//!
//! Fixed `nprobe` wastes compute on easy queries and starves hard ones.
//! We model per-query nprobe choice as a contextual multi-armed bandit:
//!
//! * Arms: a small ladder of nprobe values, e.g. `[4, 8, 16, 32, 64]`.
//! * Context: a coarse bucket derived from the gap between the query's
//!   first and second closest IVF centroids — a cheap proxy for "how
//!   ambiguous is this query".
//! * Reward: after scanning the chosen arm, we compare the returned
//!   top-k against the top-k of the largest arm (periodically, as a
//!   verification probe) and award 1 if recall ≥ target, else 0.
//! * Policy: Thompson sampling — per (bucket, arm) Beta(α, β) posterior.
//!
//! The policy is cheap (one Beta draw per arm per query) and converges
//! online, with no offline training.
//!
//! This crate is a standalone research PoC. It builds an IVF index with
//! k-means++ seeding and one Lloyd pass over a synthetic Gaussian mixture
//! and provides an exact brute-force oracle for ground truth. All
//! benchmark numbers in the companion README/gist come from the `bench`
//! binary in this crate — no mocks, no simulated latencies.

use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

pub type Vector = Vec<f32>;

/// Squared Euclidean distance.
#[inline]
pub fn dist2(a: &[f32], b: &[f32]) -> f32 {
    let mut s = 0.0f32;
    for i in 0..a.len() {
        let d = a[i] - b[i];
        s += d * d;
    }
    s
}

/// Inverted-file index: C coarse centroids, one posting list per centroid.
pub struct IvfIndex {
    pub dim: usize,
    pub centroids: Vec<Vector>, // C x dim
    pub lists: Vec<Vec<u32>>,   // posting lists of vector ids
    pub vectors: Vec<Vector>,   // N x dim
}

impl IvfIndex {
    /// Build with k-means++ init + a single Lloyd refinement pass.
    pub fn build(vectors: Vec<Vector>, num_centroids: usize, seed: u64) -> Self {
        assert!(!vectors.is_empty());
        let dim = vectors[0].len();
        let mut rng = StdRng::seed_from_u64(seed);

        // k-means++ seeding.
        let mut centroids: Vec<Vector> = Vec::with_capacity(num_centroids);
        centroids.push(vectors[rng.gen_range(0..vectors.len())].clone());
        let mut d2: Vec<f32> = vectors
            .iter()
            .map(|v| dist2(v, &centroids[0]))
            .collect();
        while centroids.len() < num_centroids {
            let total: f32 = d2.iter().sum();
            let mut r = rng.gen::<f32>() * total;
            let mut chosen = 0;
            for (i, w) in d2.iter().enumerate() {
                r -= w;
                if r <= 0.0 {
                    chosen = i;
                    break;
                }
            }
            centroids.push(vectors[chosen].clone());
            for (i, v) in vectors.iter().enumerate() {
                let d = dist2(v, &centroids[centroids.len() - 1]);
                if d < d2[i] {
                    d2[i] = d;
                }
            }
        }

        // Single Lloyd refinement pass.
        let mut assign = vec![0u32; vectors.len()];
        let mut sums = vec![vec![0.0f32; dim]; num_centroids];
        let mut counts = vec![0u32; num_centroids];
        for (i, v) in vectors.iter().enumerate() {
            let mut best = 0usize;
            let mut best_d = f32::INFINITY;
            for (c, cen) in centroids.iter().enumerate() {
                let d = dist2(v, cen);
                if d < best_d {
                    best_d = d;
                    best = c;
                }
            }
            assign[i] = best as u32;
            counts[best] += 1;
            let s = &mut sums[best];
            for k in 0..dim {
                s[k] += v[k];
            }
        }
        for c in 0..num_centroids {
            if counts[c] > 0 {
                let inv = 1.0 / counts[c] as f32;
                for k in 0..dim {
                    centroids[c][k] = sums[c][k] * inv;
                }
            }
        }

        // Final assignment to posting lists.
        let mut lists = vec![Vec::<u32>::new(); num_centroids];
        for (i, v) in vectors.iter().enumerate() {
            let mut best = 0usize;
            let mut best_d = f32::INFINITY;
            for (c, cen) in centroids.iter().enumerate() {
                let d = dist2(v, cen);
                if d < best_d {
                    best_d = d;
                    best = c;
                }
            }
            lists[best].push(i as u32);
        }

        IvfIndex {
            dim,
            centroids,
            lists,
            vectors,
        }
    }

    /// Rank centroids by squared distance to q; return the full ranking
    /// plus each centroid's distance (both length C).
    pub fn rank_centroids(&self, q: &[f32]) -> (Vec<u32>, Vec<f32>) {
        let mut pairs: Vec<(u32, f32)> = self
            .centroids
            .iter()
            .enumerate()
            .map(|(i, c)| (i as u32, dist2(q, c)))
            .collect();
        pairs.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap());
        let order: Vec<u32> = pairs.iter().map(|p| p.0).collect();
        let dists: Vec<f32> = pairs.iter().map(|p| p.1).collect();
        (order, dists)
    }

    /// Scan a precomputed centroid ranking's first `nprobe` lists and
    /// return top-k vector ids by squared distance to q.
    pub fn search_with_order(
        &self,
        q: &[f32],
        order: &[u32],
        nprobe: usize,
        k: usize,
    ) -> Vec<u32> {
        let mut candidates: Vec<(u32, f32)> = Vec::with_capacity(nprobe * 64);
        for &c in &order[..nprobe.min(order.len())] {
            for &vid in &self.lists[c as usize] {
                let d = dist2(q, &self.vectors[vid as usize]);
                candidates.push((vid, d));
            }
        }
        if candidates.len() > k {
            candidates
                .select_nth_unstable_by(k, |a, b| a.1.partial_cmp(&b.1).unwrap());
            candidates.truncate(k);
        }
        candidates.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap());
        candidates.into_iter().map(|p| p.0).collect()
    }

    /// Brute-force oracle: scan every vector; return top-k ids.
    pub fn brute_force(&self, q: &[f32], k: usize) -> Vec<u32> {
        let mut pairs: Vec<(u32, f32)> = self
            .vectors
            .iter()
            .enumerate()
            .map(|(i, v)| (i as u32, dist2(q, v)))
            .collect();
        pairs.select_nth_unstable_by(k, |a, b| a.1.partial_cmp(&b.1).unwrap());
        pairs.truncate(k);
        pairs.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap());
        pairs.into_iter().map(|p| p.0).collect()
    }
}

/// Thompson-sampling contextual bandit over a ladder of `nprobe` values.
///
/// Context is a coarse bucket of the centroid-gap ratio: `d2 - d1` divided
/// by `d1` (small ratio = ambiguous query -> favor larger nprobe).
pub struct Bandit {
    pub arms: Vec<usize>,           // nprobe candidates, ascending
    pub buckets: usize,             // number of context buckets
    pub alpha: Vec<Vec<f32>>,       // buckets x arms (successes)
    pub beta: Vec<Vec<f32>>,        // buckets x arms (failures)
    pub rng: StdRng,
    pub gap_max: f32,               // ratio value that saturates the top bucket
}

impl Bandit {
    pub fn new(arms: Vec<usize>, buckets: usize, seed: u64, gap_max: f32) -> Self {
        let a = arms.len();
        Bandit {
            arms,
            buckets,
            alpha: vec![vec![1.0; a]; buckets],
            beta: vec![vec![1.0; a]; buckets],
            rng: StdRng::seed_from_u64(seed),
            gap_max,
        }
    }

    /// Compute the context bucket for a given per-query centroid ranking.
    pub fn bucket(&self, centroid_dists: &[f32]) -> usize {
        if centroid_dists.len() < 2 {
            return 0;
        }
        let d1 = centroid_dists[0].max(1e-9);
        let d2 = centroid_dists[1];
        let ratio = (d2 - d1) / d1;
        let b = (ratio / self.gap_max * self.buckets as f32) as isize;
        b.max(0).min(self.buckets as isize - 1) as usize
    }

    /// Draw a Beta sample using the standard two-Gamma trick, with a
    /// Marsaglia-Tsang shape>=1 gamma sampler.
    fn beta_sample(&mut self, a: f32, b: f32) -> f32 {
        let x = gamma_sample(&mut self.rng, a);
        let y = gamma_sample(&mut self.rng, b);
        x / (x + y)
    }

    /// Choose an arm index for the given context bucket.
    pub fn choose(&mut self, bucket: usize) -> usize {
        let mut best = 0usize;
        let mut best_s = f32::NEG_INFINITY;
        for i in 0..self.arms.len() {
            let a = self.alpha[bucket][i];
            let b = self.beta[bucket][i];
            let s = self.beta_sample(a, b);
            if s > best_s {
                best_s = s;
                best = i;
            }
        }
        best
    }

    /// Update the posterior for the chosen (bucket, arm) with a 0/1 reward.
    pub fn update(&mut self, bucket: usize, arm: usize, reward: f32) {
        if reward > 0.5 {
            self.alpha[bucket][arm] += 1.0;
        } else {
            self.beta[bucket][arm] += 1.0;
        }
    }
}

/// Marsaglia–Tsang method for Gamma(shape, 1) with shape>=1; for shape<1
/// we use the boost trick: draw Gamma(shape+1, 1) * U^(1/shape).
fn gamma_sample(rng: &mut StdRng, shape: f32) -> f32 {
    if shape < 1.0 {
        let u: f32 = rng.gen::<f32>().max(1e-12);
        return gamma_sample(rng, shape + 1.0) * u.powf(1.0 / shape);
    }
    let d = shape - 1.0 / 3.0;
    let c = 1.0 / (9.0 * d).sqrt();
    loop {
        let x: f32 = normal_sample(rng);
        let v_raw = 1.0 + c * x;
        if v_raw <= 0.0 {
            continue;
        }
        let v = v_raw * v_raw * v_raw;
        let u: f32 = rng.gen::<f32>().max(1e-12);
        if u < 1.0 - 0.0331 * (x * x) * (x * x) {
            return d * v;
        }
        if u.ln() < 0.5 * x * x + d * (1.0 - v + v.ln()) {
            return d * v;
        }
    }
}

fn normal_sample(rng: &mut StdRng) -> f32 {
    // Box-Muller
    let u1: f32 = rng.gen::<f32>().max(1e-12);
    let u2: f32 = rng.gen::<f32>();
    (-2.0 * u1.ln()).sqrt() * (2.0 * std::f32::consts::PI * u2).cos()
}

/// Compute recall@k between a candidate result and a ground-truth result.
pub fn recall(candidate: &[u32], truth: &[u32]) -> f32 {
    if truth.is_empty() {
        return 1.0;
    }
    let mut hits = 0usize;
    for id in candidate {
        if truth.contains(id) {
            hits += 1;
        }
    }
    hits as f32 / truth.len() as f32
}

/// Generate a synthetic Gaussian mixture dataset: `clusters` blobs,
/// `n_per_cluster` points each, in `dim` dimensions. Centers are sampled
/// on a sphere of radius `center_radius` with per-cluster variance 1.
pub fn gaussian_mixture(
    clusters: usize,
    n_per_cluster: usize,
    dim: usize,
    center_radius: f32,
    seed: u64,
) -> Vec<Vector> {
    let mut rng = StdRng::seed_from_u64(seed);
    let mut centers: Vec<Vector> = Vec::with_capacity(clusters);
    for _ in 0..clusters {
        let mut c = vec![0.0f32; dim];
        let mut norm = 0.0f32;
        for k in 0..dim {
            c[k] = normal_sample(&mut rng);
            norm += c[k] * c[k];
        }
        let s = center_radius / norm.sqrt().max(1e-9);
        for k in 0..dim {
            c[k] *= s;
        }
        centers.push(c);
    }
    let mut out: Vec<Vector> = Vec::with_capacity(clusters * n_per_cluster);
    for c in 0..clusters {
        for _ in 0..n_per_cluster {
            let mut v = vec![0.0f32; dim];
            for k in 0..dim {
                v[k] = centers[c][k] + normal_sample(&mut rng);
            }
            out.push(v);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ivf_build_covers_all_vectors() {
        let data = gaussian_mixture(8, 64, 16, 10.0, 1);
        let idx = IvfIndex::build(data.clone(), 8, 2);
        let total: usize = idx.lists.iter().map(|l| l.len()).sum();
        assert_eq!(total, data.len());
    }

    #[test]
    fn ivf_full_scan_matches_brute_force() {
        let data = gaussian_mixture(4, 32, 8, 5.0, 3);
        let idx = IvfIndex::build(data, 4, 4);
        let q = vec![0.1f32; 8];
        let truth = idx.brute_force(&q, 5);
        let (order, _dists) = idx.rank_centroids(&q);
        let got = idx.search_with_order(&q, &order, idx.lists.len(), 5);
        assert_eq!(got.len(), 5);
        assert_eq!(recall(&got, &truth), 1.0);
    }

    #[test]
    fn bandit_beta_sample_in_unit_interval() {
        let mut b = Bandit::new(vec![4, 8, 16], 3, 7, 1.0);
        for _ in 0..1000 {
            let s = b.beta_sample(2.0, 3.0);
            assert!(s >= 0.0 && s <= 1.0);
        }
    }

    #[test]
    fn bandit_converges_to_best_arm_single_bucket() {
        // Two arms, reward p=0.2 vs p=0.8. Thompson should pick arm 1.
        let mut rng = StdRng::seed_from_u64(42);
        let mut b = Bandit::new(vec![4, 32], 1, 123, 10.0);
        let mut picks = [0usize; 2];
        for _ in 0..2000 {
            let arm = b.choose(0);
            let p = if arm == 0 { 0.2 } else { 0.8 };
            let r: f32 = if rng.gen::<f32>() < p { 1.0 } else { 0.0 };
            b.update(0, arm, r);
            picks[arm] += 1;
        }
        // After 2000 pulls, >75% should be arm 1 even with slow start.
        assert!(picks[1] > picks[0] * 3, "picks={:?}", picks);
    }

    #[test]
    fn bandit_bucket_bounds() {
        let b = Bandit::new(vec![4], 4, 0, 1.0);
        // d1=1, d2=1 => ratio 0 -> bucket 0
        assert_eq!(b.bucket(&[1.0, 1.0]), 0);
        // d1=1, d2=10 => ratio 9 -> clamp to last bucket
        assert_eq!(b.bucket(&[1.0, 10.0]), 3);
    }
}
