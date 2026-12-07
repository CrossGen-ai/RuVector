//! Multi-pivot (LAESA-style) lower-bound reranking for ANN shortlists.
//!
//! Each indexed vector precomputes its L2 distance to `P` global pivots.
//! At query time we compute `P` query-to-pivot distances and use the
//! triangle inequality as a cheap lower bound:
//!
//!   lb(q, v) = max_i | d(q, p_i) - d(v, p_i) |
//!
//! If `lb(q, v) >= tau_k` (the current k-th best exact distance) we can
//! skip the full re-computation. The core trait lets backends swap
//! pivot selection and bound-computation strategies.

#![forbid(unsafe_code)]

use std::cmp::Ordering;

pub type Dim = usize;

#[inline]
pub fn l2sq(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let mut s = 0.0f32;
    for i in 0..a.len() {
        let d = a[i] - b[i];
        s += d * d;
    }
    s
}

#[inline]
pub fn l2(a: &[f32], b: &[f32]) -> f32 {
    l2sq(a, b).sqrt()
}

/// Strategy for picking `p` pivots from a sample of vectors.
pub trait PivotSelector {
    fn select(&self, vectors: &[Vec<f32>], p: usize) -> Vec<Vec<f32>>;
}

/// Pick the first `p` vectors as pivots (baseline).
pub struct FirstKPivots;
impl PivotSelector for FirstKPivots {
    fn select(&self, vectors: &[Vec<f32>], p: usize) -> Vec<Vec<f32>> {
        vectors.iter().take(p).cloned().collect()
    }
}

/// Farthest-first traversal (Gonzalez 1985). Each next pivot maximises
/// its minimum distance to pivots already chosen. Good coverage, O(p·n·d).
pub struct FarthestFirstPivots {
    pub seed_idx: usize,
}
impl PivotSelector for FarthestFirstPivots {
    fn select(&self, vectors: &[Vec<f32>], p: usize) -> Vec<Vec<f32>> {
        assert!(!vectors.is_empty() && p > 0);
        let seed = self.seed_idx.min(vectors.len() - 1);
        let mut chosen: Vec<Vec<f32>> = vec![vectors[seed].clone()];
        let mut min_d: Vec<f32> = vectors
            .iter()
            .map(|v| l2(v, &chosen[0]))
            .collect();
        for _ in 1..p {
            let mut best = 0usize;
            let mut best_d = f32::MIN;
            for (i, d) in min_d.iter().enumerate() {
                if *d > best_d {
                    best_d = *d;
                    best = i;
                }
            }
            chosen.push(vectors[best].clone());
            let last = chosen.last().unwrap();
            for (i, v) in vectors.iter().enumerate() {
                let dn = l2(v, last);
                if dn < min_d[i] {
                    min_d[i] = dn;
                }
            }
        }
        chosen
    }
}

/// Maximum-variance pivots: choose vectors whose pivot-distance vector
/// has highest sample variance across the dataset. Encourages pivots
/// that discriminate many points. Iterative greedy.
pub struct MaxVariancePivots {
    pub candidate_cap: usize,
}
impl PivotSelector for MaxVariancePivots {
    fn select(&self, vectors: &[Vec<f32>], p: usize) -> Vec<Vec<f32>> {
        let cap = self.candidate_cap.min(vectors.len()).max(p);
        let cand: Vec<&Vec<f32>> = vectors.iter().take(cap).collect();
        let mut chosen_idx: Vec<usize> = Vec::with_capacity(p);
        // Seed with the vector of highest norm (proxy for discriminative).
        let mut best = 0usize;
        let mut best_n = f32::MIN;
        for (i, v) in cand.iter().enumerate() {
            let n: f32 = v.iter().map(|x| x * x).sum();
            if n > best_n {
                best_n = n;
                best = i;
            }
        }
        chosen_idx.push(best);
        while chosen_idx.len() < p {
            let mut best_i = usize::MAX;
            let mut best_var = f32::MIN;
            for (i, v) in cand.iter().enumerate() {
                if chosen_idx.contains(&i) {
                    continue;
                }
                let mean: f32 = cand.iter().map(|w| l2(w, v)).sum::<f32>() / cand.len() as f32;
                let var: f32 = cand
                    .iter()
                    .map(|w| {
                        let x = l2(w, v) - mean;
                        x * x
                    })
                    .sum::<f32>()
                    / cand.len() as f32;
                if var > best_var {
                    best_var = var;
                    best_i = i;
                }
            }
            if best_i == usize::MAX {
                break;
            }
            chosen_idx.push(best_i);
        }
        chosen_idx.into_iter().map(|i| cand[i].clone()).collect()
    }
}

/// A built multi-pivot index. Stores pivot-distance rows (p·n floats).
pub struct PivotIndex {
    pub pivots: Vec<Vec<f32>>,
    pub dists: Vec<Vec<f32>>, // per vector: distance to each pivot
    pub dim: Dim,
}

impl PivotIndex {
    pub fn build<S: PivotSelector>(vectors: &[Vec<f32>], p: usize, sel: &S) -> Self {
        assert!(!vectors.is_empty() && p > 0);
        let dim = vectors[0].len();
        let pivots = sel.select(vectors, p);
        let dists: Vec<Vec<f32>> = vectors
            .iter()
            .map(|v| pivots.iter().map(|pv| l2(v, pv)).collect())
            .collect();
        Self { pivots, dists, dim }
    }

    /// Memory overhead, bytes, excluding pivot vectors themselves.
    pub fn table_bytes(&self) -> usize {
        self.dists.len() * self.pivots.len() * std::mem::size_of::<f32>()
    }

    /// Precompute q-to-pivot distances for a query.
    pub fn query_pivot_dists(&self, q: &[f32]) -> Vec<f32> {
        self.pivots.iter().map(|pv| l2(q, pv)).collect()
    }

    /// Lower bound on d(q, v_i) using the precomputed pivot distances.
    #[inline]
    pub fn lower_bound(&self, qd: &[f32], i: usize) -> f32 {
        let row = &self.dists[i];
        let mut b = 0.0f32;
        for k in 0..qd.len() {
            let d = (qd[k] - row[k]).abs();
            if d > b {
                b = d;
            }
        }
        b
    }
}

/// Top-k record.
#[derive(Clone, Copy, Debug)]
pub struct Hit {
    pub id: u32,
    pub dist: f32,
}

#[derive(Default, Clone, Copy, Debug)]
pub struct RerankStats {
    pub shortlist: usize,
    pub pruned_by_lb: usize,
    pub full_eval: usize,
}

/// Result of a rerank pass: top-k and counters.
pub struct RerankResult {
    pub top: Vec<Hit>,
    pub stats: RerankStats,
}

/// Rerank a candidate shortlist using multi-pivot lower bounds.
///
/// `candidates` is the ANN shortlist (ids into `vectors`). The caller
/// supplies `vectors` so backends stay decoupled from storage.
pub fn rerank(
    idx: &PivotIndex,
    query: &[f32],
    candidates: &[u32],
    vectors: &[Vec<f32>],
    k: usize,
) -> RerankResult {
    let qd = idx.query_pivot_dists(query);
    let mut heap: Vec<Hit> = Vec::with_capacity(k + 1);
    let mut tau = f32::INFINITY;
    let mut stats = RerankStats {
        shortlist: candidates.len(),
        ..Default::default()
    };
    for &id in candidates {
        let i = id as usize;
        let lb_l2 = idx.lower_bound(&qd, i);
        // Compare on squared distance to avoid sqrt in hot path.
        let lb_sq = lb_l2 * lb_l2;
        if lb_sq >= tau {
            stats.pruned_by_lb += 1;
            continue;
        }
        let exact = l2sq(query, &vectors[i]);
        stats.full_eval += 1;
        push_heap(&mut heap, Hit { id, dist: exact }, k);
        if heap.len() == k {
            tau = heap[0].dist;
        }
    }
    heap.sort_by(|a, b| a.dist.partial_cmp(&b.dist).unwrap_or(Ordering::Equal));
    RerankResult { top: heap, stats }
}

fn push_heap(heap: &mut Vec<Hit>, hit: Hit, k: usize) {
    if heap.len() < k {
        heap.push(hit);
        sift_up(heap);
    } else if hit.dist < heap[0].dist {
        heap[0] = hit;
        sift_down(heap);
    }
}

fn sift_up(heap: &mut Vec<Hit>) {
    let mut i = heap.len() - 1;
    while i > 0 {
        let p = (i - 1) / 2;
        if heap[p].dist < heap[i].dist {
            heap.swap(p, i);
            i = p;
        } else {
            break;
        }
    }
}

fn sift_down(heap: &mut [Hit]) {
    let n = heap.len();
    let mut i = 0usize;
    loop {
        let l = 2 * i + 1;
        let r = 2 * i + 2;
        let mut big = i;
        if l < n && heap[l].dist > heap[big].dist {
            big = l;
        }
        if r < n && heap[r].dist > heap[big].dist {
            big = r;
        }
        if big == i {
            break;
        }
        heap.swap(big, i);
        i = big;
    }
}

/// Baseline: brute-force rerank with no pruning. Used as the correctness
/// oracle and as a benchmark reference point.
pub fn rerank_baseline(
    query: &[f32],
    candidates: &[u32],
    vectors: &[Vec<f32>],
    k: usize,
) -> RerankResult {
    let mut heap: Vec<Hit> = Vec::with_capacity(k + 1);
    let stats = RerankStats {
        shortlist: candidates.len(),
        full_eval: candidates.len(),
        pruned_by_lb: 0,
    };
    for &id in candidates {
        let i = id as usize;
        let exact = l2sq(query, &vectors[i]);
        push_heap(&mut heap, Hit { id, dist: exact }, k);
    }
    heap.sort_by(|a, b| a.dist.partial_cmp(&b.dist).unwrap_or(Ordering::Equal));
    RerankResult { top: heap, stats }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make(n: usize, d: usize, seed: u64) -> Vec<Vec<f32>> {
        let mut s = seed;
        let mut rng = || {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((s >> 33) as u32) as f32 / u32::MAX as f32 - 0.5
        };
        (0..n).map(|_| (0..d).map(|_| rng()).collect()).collect()
    }

    #[test]
    fn farthest_first_differs_from_first_k() {
        let v = make(64, 8, 42);
        let a = FirstKPivots.select(&v, 4);
        let b = FarthestFirstPivots { seed_idx: 0 }.select(&v, 4);
        // Both have 4 pivots, but at least one pivot should differ because
        // farthest-first picks by spread not by position.
        assert_eq!(a.len(), 4);
        assert_eq!(b.len(), 4);
        let mut same = 0;
        for x in &a {
            if b.iter().any(|y| y == x) {
                same += 1;
            }
        }
        assert!(same < 4);
    }

    #[test]
    fn rerank_matches_baseline_topk() {
        let v = make(200, 16, 7);
        let idx = PivotIndex::build(&v, 6, &FarthestFirstPivots { seed_idx: 0 });
        let q = make(1, 16, 99).remove(0);
        let cand: Vec<u32> = (0..v.len() as u32).collect();
        let a = rerank(&idx, &q, &cand, &v, 10);
        let b = rerank_baseline(&q, &cand, &v, 10);
        let ids_a: Vec<u32> = a.top.iter().map(|h| h.id).collect();
        let ids_b: Vec<u32> = b.top.iter().map(|h| h.id).collect();
        assert_eq!(ids_a, ids_b, "top-k ids must agree exactly (lb is admissible)");
        assert!(a.stats.pruned_by_lb + a.stats.full_eval == a.stats.shortlist);
    }

    #[test]
    fn lower_bound_is_admissible() {
        let v = make(100, 12, 3);
        let idx = PivotIndex::build(&v, 5, &FarthestFirstPivots { seed_idx: 0 });
        let q = make(1, 12, 4).remove(0);
        let qd = idx.query_pivot_dists(&q);
        for i in 0..v.len() {
            let lb = idx.lower_bound(&qd, i);
            let exact = l2(&q, &v[i]);
            assert!(
                lb <= exact + 1e-5,
                "lb {} must not exceed exact {}",
                lb,
                exact
            );
        }
    }

    #[test]
    fn table_bytes_scales_linearly() {
        let v = make(50, 8, 1);
        let idx = PivotIndex::build(&v, 4, &FirstKPivots);
        assert_eq!(idx.table_bytes(), 50 * 4 * 4);
    }

    #[test]
    fn max_variance_picks_p_distinct_pivots() {
        let v = make(80, 10, 9);
        let p = MaxVariancePivots { candidate_cap: 40 }.select(&v, 5);
        assert_eq!(p.len(), 5);
        for i in 0..p.len() {
            for j in (i + 1)..p.len() {
                assert!(p[i] != p[j]);
            }
        }
    }
}
