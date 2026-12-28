//! Learned Per-Posting Prefix Scan for IVF (LPPS-IVF).
//!
//! Standard IVF probes a few nearest clusters per query and scans every
//! vector in each probed posting. LPPS-IVF sorts each posting once at
//! build time by distance-to-centroid (ascending), then learns a
//! per-posting *scan fraction* `alpha_p` from a training query set, so
//! at search time only the useful prefix of each probed posting is
//! scanned.
//!
//! Three strategies share a `PostingScanner` trait so backends swap
//! cleanly:
//!
//! * `FullScanner`     — baseline: scan every item.
//! * `FixedPrefix(a)`  — naive: scan the first `a` fraction.
//! * `LearnedPrefix`   — LPPS: scan the first `alpha_p` fraction, with
//!                       `alpha_p` set to the `q`-quantile over a
//!                       held-out training set of the minimum prefix
//!                       that recovered that query's contribution to
//!                       the exact top-K.

use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use std::cmp::Ordering;

pub type Vector = Vec<f32>;

#[inline]
pub fn l2_sq(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let mut s = 0.0f32;
    for i in 0..a.len() {
        let d = a[i] - b[i];
        s += d * d;
    }
    s
}

/// A single IVF posting: items sorted by distance-to-centroid ascending.
#[derive(Debug, Clone)]
pub struct Posting {
    pub centroid: Vector,
    /// (vector-id, distance-to-centroid). Sorted by distance ascending.
    pub items: Vec<(u32, f32)>,
}

/// Minimal IVF index.
#[derive(Debug, Clone)]
pub struct IvfIndex {
    pub dim: usize,
    pub postings: Vec<Posting>,
    pub vectors: Vec<Vector>,
}

impl IvfIndex {
    /// Build via k-means-lite: random seed centroids + N refinement
    /// passes. Enough for a controlled benchmark; not production-grade.
    pub fn build(
        vectors: Vec<Vector>,
        dim: usize,
        nlist: usize,
        refine_iters: usize,
        seed: u64,
    ) -> Self {
        assert!(!vectors.is_empty());
        let n = vectors.len();
        let mut rng = StdRng::seed_from_u64(seed);

        // Seed centroids: random distinct database points.
        let mut centroid_ids = Vec::with_capacity(nlist);
        while centroid_ids.len() < nlist {
            let candidate = rng.gen_range(0..n);
            if !centroid_ids.contains(&candidate) {
                centroid_ids.push(candidate);
            }
        }
        let mut centroids: Vec<Vector> = centroid_ids.iter().map(|&i| vectors[i].clone()).collect();

        // Assign + refine.
        let mut assign = vec![0u32; n];
        for _ in 0..refine_iters.max(1) {
            // Assign.
            for (i, v) in vectors.iter().enumerate() {
                let mut best = 0u32;
                let mut best_d = f32::INFINITY;
                for (ci, c) in centroids.iter().enumerate() {
                    let d = l2_sq(v, c);
                    if d < best_d {
                        best_d = d;
                        best = ci as u32;
                    }
                }
                assign[i] = best;
            }
            // Refit centroids.
            let mut sums: Vec<Vec<f32>> = (0..nlist).map(|_| vec![0.0; dim]).collect();
            let mut counts = vec![0u32; nlist];
            for (i, &a) in assign.iter().enumerate() {
                let s = &mut sums[a as usize];
                let v = &vectors[i];
                for d in 0..dim {
                    s[d] += v[d];
                }
                counts[a as usize] += 1;
            }
            for c in 0..nlist {
                if counts[c] == 0 {
                    continue;
                }
                let inv = 1.0 / counts[c] as f32;
                for d in 0..dim {
                    centroids[c][d] = sums[c][d] * inv;
                }
            }
        }

        // Build postings sorted by dist-to-centroid ascending.
        let mut postings: Vec<Posting> = centroids
            .into_iter()
            .map(|c| Posting {
                centroid: c,
                items: Vec::new(),
            })
            .collect();
        for (i, v) in vectors.iter().enumerate() {
            let c = assign[i] as usize;
            let d = l2_sq(v, &postings[c].centroid);
            postings[c].items.push((i as u32, d));
        }
        for p in &mut postings {
            p.items
                .sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(Ordering::Equal));
        }

        IvfIndex {
            dim,
            postings,
            vectors,
        }
    }

    pub fn probe_order(&self, query: &[f32]) -> Vec<u32> {
        let mut dists: Vec<(u32, f32)> = self
            .postings
            .iter()
            .enumerate()
            .map(|(i, p)| (i as u32, l2_sq(query, &p.centroid)))
            .collect();
        dists.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(Ordering::Equal));
        dists.into_iter().map(|(i, _)| i).collect()
    }
}

/// How a probed posting is scanned.
pub trait PostingScanner {
    /// Return the number of items to scan from the given posting for the
    /// given query. Called once per probed posting per query.
    fn scan_count(&self, posting_idx: usize, posting_len: usize, query: &[f32]) -> usize;
    fn name(&self) -> &'static str;
}

pub struct FullScanner;
impl PostingScanner for FullScanner {
    fn scan_count(&self, _posting_idx: usize, posting_len: usize, _q: &[f32]) -> usize {
        posting_len
    }
    fn name(&self) -> &'static str {
        "full"
    }
}

pub struct FixedPrefix {
    pub alpha: f32,
}
impl PostingScanner for FixedPrefix {
    fn scan_count(&self, _posting_idx: usize, posting_len: usize, _q: &[f32]) -> usize {
        let n = (posting_len as f32 * self.alpha).ceil() as usize;
        n.max(1).min(posting_len)
    }
    fn name(&self) -> &'static str {
        "fixed"
    }
}

pub struct LearnedPrefix {
    pub alphas: Vec<f32>, // per-posting
}
impl PostingScanner for LearnedPrefix {
    fn scan_count(&self, posting_idx: usize, posting_len: usize, _q: &[f32]) -> usize {
        let a = self.alphas[posting_idx];
        let n = (posting_len as f32 * a).ceil() as usize;
        n.max(1).min(posting_len)
    }
    fn name(&self) -> &'static str {
        "learned"
    }
}

/// Top-K min-heap by negated distance (so we evict farthest).
#[derive(Debug, Clone)]
struct TopK {
    k: usize,
    heap: Vec<(u32, f32)>, // (id, dist); farthest at index 0 (max-heap)
}

impl TopK {
    fn new(k: usize) -> Self {
        Self {
            k,
            heap: Vec::with_capacity(k + 1),
        }
    }
    fn consider(&mut self, id: u32, d: f32) {
        if self.heap.len() < self.k {
            self.heap.push((id, d));
            self.sift_up(self.heap.len() - 1);
        } else if d < self.heap[0].1 {
            self.heap[0] = (id, d);
            self.sift_down(0);
        }
    }
    fn worst(&self) -> f32 {
        if self.heap.len() < self.k {
            f32::INFINITY
        } else {
            self.heap[0].1
        }
    }
    fn into_sorted(self) -> Vec<(u32, f32)> {
        let mut v = self.heap;
        v.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(Ordering::Equal));
        v
    }
    fn sift_up(&mut self, mut i: usize) {
        while i > 0 {
            let parent = (i - 1) / 2;
            if self.heap[i].1 > self.heap[parent].1 {
                self.heap.swap(i, parent);
                i = parent;
            } else {
                break;
            }
        }
    }
    fn sift_down(&mut self, mut i: usize) {
        let n = self.heap.len();
        loop {
            let l = 2 * i + 1;
            let r = 2 * i + 2;
            let mut m = i;
            if l < n && self.heap[l].1 > self.heap[m].1 {
                m = l;
            }
            if r < n && self.heap[r].1 > self.heap[m].1 {
                m = r;
            }
            if m == i {
                break;
            }
            self.heap.swap(i, m);
            i = m;
        }
    }
}

/// Run an IVF search with the given scanner.
pub fn search<S: PostingScanner>(
    index: &IvfIndex,
    scanner: &S,
    query: &[f32],
    k: usize,
    nprobe: usize,
) -> (Vec<(u32, f32)>, usize) {
    let probes = index.probe_order(query);
    let mut top = TopK::new(k);
    let mut scanned = 0usize;
    for pi in probes.into_iter().take(nprobe) {
        let p = &index.postings[pi as usize];
        let to_scan = scanner.scan_count(pi as usize, p.items.len(), query);
        for (vid, _dc) in &p.items[..to_scan] {
            let d = l2_sq(query, &index.vectors[*vid as usize]);
            top.consider(*vid, d);
            scanned += 1;
        }
    }
    (top.into_sorted(), scanned)
}

/// Exhaustive top-K for ground truth.
pub fn brute_force(vectors: &[Vector], query: &[f32], k: usize) -> Vec<(u32, f32)> {
    let mut all: Vec<(u32, f32)> = vectors
        .iter()
        .enumerate()
        .map(|(i, v)| (i as u32, l2_sq(query, v)))
        .collect();
    all.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(Ordering::Equal));
    all.truncate(k);
    all
}

/// Train per-posting alpha for LPPS-IVF.
///
/// For each training query, determine the probed postings (nprobe
/// nearest centroids) and the ground-truth top-K globally. For each
/// probed posting that contributes any ground-truth hit, record the
/// minimum prefix fraction needed to cover that posting's contribution
/// (i.e. (max_rank + 1) / posting_len where rank is the 0-indexed
/// position of the farthest GT hit of that posting in the sorted
/// posting).
///
/// Then alpha_p is set to the `quantile` of recorded minima for that
/// posting, clamped to `[min_alpha, 1.0]`. Postings with no observed
/// contribution keep `default_alpha`.
pub fn train_alphas(
    index: &IvfIndex,
    train_queries: &[Vector],
    k: usize,
    nprobe: usize,
    quantile: f32,
    default_alpha: f32,
    min_alpha: f32,
) -> Vec<f32> {
    let nlist = index.postings.len();
    let mut records: Vec<Vec<f32>> = (0..nlist).map(|_| Vec::new()).collect();

    for q in train_queries {
        let gt = brute_force(&index.vectors, q, k);
        let gt_ids: std::collections::HashSet<u32> = gt.iter().map(|(id, _)| *id).collect();
        let probes: Vec<u32> = index.probe_order(q).into_iter().take(nprobe).collect();
        for pi in probes {
            let p = &index.postings[pi as usize];
            let mut max_rank: Option<usize> = None;
            for (rank, (vid, _)) in p.items.iter().enumerate() {
                if gt_ids.contains(vid) {
                    max_rank = Some(rank);
                }
            }
            if let Some(r) = max_rank {
                let frac = (r + 1) as f32 / p.items.len().max(1) as f32;
                records[pi as usize].push(frac);
            }
        }
    }

    let mut alphas = vec![default_alpha; nlist];
    for p in 0..nlist {
        if !records[p].is_empty() {
            let mut r = records[p].clone();
            r.sort_by(|a, b| a.partial_cmp(b).unwrap_or(Ordering::Equal));
            let idx = ((r.len() as f32 - 1.0) * quantile).round() as usize;
            let v = r[idx.min(r.len() - 1)];
            alphas[p] = v.max(min_alpha).min(1.0);
        }
    }
    alphas
}

/// Recall@K between a predicted and ground-truth list.
pub fn recall(predicted: &[(u32, f32)], truth: &[(u32, f32)]) -> f32 {
    if truth.is_empty() {
        return 1.0;
    }
    let gt: std::collections::HashSet<u32> = truth.iter().map(|(i, _)| *i).collect();
    let hit = predicted.iter().filter(|(i, _)| gt.contains(i)).count();
    hit as f32 / truth.len() as f32
}

/// Draw `n` d-dim gaussian vectors with given seed.
pub fn gauss_dataset(n: usize, dim: usize, seed: u64) -> Vec<Vector> {
    let mut rng = StdRng::seed_from_u64(seed);
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        let mut v = Vec::with_capacity(dim);
        for _ in 0..dim {
            // Box-Muller.
            let u1: f32 = rng.gen_range(1e-7f32..1.0);
            let u2: f32 = rng.gen_range(0.0f32..1.0);
            let z = (-2.0 * u1.ln()).sqrt() * (2.0 * std::f32::consts::PI * u2).cos();
            v.push(z);
        }
        out.push(v);
    }
    out
}

/// Clustered dataset: 32 gaussian blobs in d dim. More realistic.
pub fn clustered_dataset(n: usize, dim: usize, nclusters: usize, seed: u64) -> Vec<Vector> {
    let mut rng = StdRng::seed_from_u64(seed);
    let centers: Vec<Vector> = (0..nclusters)
        .map(|_| {
            (0..dim)
                .map(|_| rng.gen_range(-10.0f32..10.0f32))
                .collect()
        })
        .collect();
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        let c = &centers[rng.gen_range(0..nclusters)];
        let mut v = Vec::with_capacity(dim);
        for d in 0..dim {
            let u1: f32 = rng.gen_range(1e-7f32..1.0);
            let u2: f32 = rng.gen_range(0.0f32..1.0);
            let z = (-2.0 * u1.ln()).sqrt() * (2.0 * std::f32::consts::PI * u2).cos();
            v.push(c[d] + z);
        }
        out.push(v);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn build_and_full_search_matches_brute_force_at_large_nprobe() {
        let n = 2000;
        let d = 16;
        let vecs = clustered_dataset(n, d, 8, 42);
        let index = IvfIndex::build(vecs.clone(), d, 32, 6, 7);
        let queries = clustered_dataset(10, d, 8, 99);
        let full = FullScanner;
        for q in &queries {
            let (got, _) = search(&index, &full, q, 10, index.postings.len());
            let gt = brute_force(&index.vectors, q, 10);
            // Full IVF with nprobe = nlist must equal brute force exactly.
            assert_eq!(got.len(), gt.len());
            for (a, b) in got.iter().zip(gt.iter()) {
                assert_eq!(a.0, b.0, "id mismatch");
                assert!((a.1 - b.1).abs() < 1e-4, "dist mismatch");
            }
        }
    }

    #[test]
    fn learned_prefix_beats_fixed_at_same_scan_cost() {
        // Enough data for the training signal to differentiate postings.
        let n = 4000;
        let d = 16;
        let k = 10;
        let nprobe = 8;
        let vecs = clustered_dataset(n, d, 24, 123);
        let index = IvfIndex::build(vecs.clone(), d, 64, 8, 456);
        let train = clustered_dataset(200, d, 24, 789);
        let test = clustered_dataset(100, d, 24, 1011);

        let alphas = train_alphas(&index, &train, k, nprobe, 0.95, 0.5, 0.05);
        let avg_alpha = alphas.iter().sum::<f32>() / alphas.len() as f32;
        let fixed = FixedPrefix { alpha: avg_alpha };
        let learned = LearnedPrefix { alphas };

        let mut r_fixed = 0.0;
        let mut r_learned = 0.0;
        let mut s_fixed = 0usize;
        let mut s_learned = 0usize;
        for q in &test {
            let gt = brute_force(&index.vectors, q, k);
            let (p1, sc1) = search(&index, &fixed, q, k, nprobe);
            let (p2, sc2) = search(&index, &learned, q, k, nprobe);
            r_fixed += recall(&p1, &gt);
            r_learned += recall(&p2, &gt);
            s_fixed += sc1;
            s_learned += sc2;
        }
        r_fixed /= test.len() as f32;
        r_learned /= test.len() as f32;

        // Hard acceptance: learned recall >= fixed recall AND scan cost
        // within 20% of fixed (budget-neutral comparison).
        assert!(
            r_learned + 1e-4 >= r_fixed,
            "learned recall {} < fixed recall {}",
            r_learned,
            r_fixed
        );
        // Learned should spend roughly the same or less scan to reach
        // this recall. Allow some slack.
        let ratio = s_learned as f32 / s_fixed.max(1) as f32;
        assert!(ratio < 1.25, "learned scan ratio {} too high", ratio);
    }
}
