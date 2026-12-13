//! NSG builder and searcher.
//!
//! Construction (one pass over the dataset):
//!
//! 1. For every node `p`, brute-force a candidate pool of size `l_build`
//!    nearest neighbours (this is the seed k-NN graph).
//! 2. Pick the **navigator** as the node whose vector is closest to the
//!    centroid of the whole set. Every query starts there, so a short,
//!    predictable entry point matters more than it does for HNSW.
//! 3. For every node `p`, walk the pool in ascending-distance order and
//!    keep candidate `q` only if **no already-kept neighbour `r`** has
//!    `d(p,r) < d(p,q)` AND `d(r,q) < d(p,q)` — this is the Monotonic
//!    Relative Neighbourhood Graph (MRNG) condition. Stop once `r_max`
//!    neighbours are kept.
//!
//! Search is a plain beam best-first walk from the navigator with a
//! candidate list of size `l_search`.

use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashSet};

use crate::graph::{AnnIndex, BuildParams, Candidate, Point};
use crate::l2_sq;

/// Public re-export of builder params.
pub type NsgParams = BuildParams;

pub struct NsgGraph {
    points: Vec<Point>,
    adj: Vec<Vec<u32>>,
    navigator: u32,
    l_search: usize,
    tag: &'static str,
}

impl NsgGraph {
    pub fn navigator(&self) -> u32 {
        self.navigator
    }

    pub fn adjacency(&self) -> &[Vec<u32>] {
        &self.adj
    }

    /// Build with an explicit tag. Useful for benchmarks that run two
    /// configurations side-by-side.
    pub fn build_tagged(points: Vec<Point>, params: BuildParams, tag: &'static str) -> Self {
        let n = points.len();
        assert!(n > 0, "NsgGraph needs at least one point");
        assert!(
            params.l_build >= params.r_max,
            "l_build must be >= r_max (candidate pool must exceed kept degree)"
        );

        // 1. k-NN candidate pool for every node, size = l_build.
        let pool = build_knn_pool(&points, params.l_build);

        // 2. navigator = node closest to centroid.
        let navigator = pick_navigator(&points);

        // 3. MRNG prune to r_max neighbours per node.
        let adj = mrng_prune(&points, &pool, params.r_max);

        Self {
            points,
            adj,
            navigator,
            l_search: params.l_search,
            tag,
        }
    }
}

impl AnnIndex for NsgGraph {
    fn build(points: Vec<Point>, params: BuildParams) -> Self {
        Self::build_tagged(points, params, "nsg")
    }

    fn search(&self, query: &[f32], k: usize) -> Vec<u32> {
        let l = self.l_search.max(k);
        let mut visited: HashSet<u32> = HashSet::with_capacity(l * 2);

        // Max-heap on distance (so .pop() gives farthest in beam).
        let mut beam: BinaryHeap<ReverseCand> = BinaryHeap::with_capacity(l + 1);
        // Min-heap (via Candidate's own ordering) for the frontier.
        let mut frontier: BinaryHeap<Candidate> = BinaryHeap::with_capacity(l * 2);

        let nav = self.navigator;
        let d0 = l2_sq(&self.points[nav as usize].vec, query);
        visited.insert(nav);
        beam.push(ReverseCand(Candidate { dist: d0, id: nav }));
        frontier.push(Candidate { dist: d0, id: nav });

        while let Some(best) = frontier.pop() {
            // Stop once the closest unexplored is farther than our beam's worst.
            if let Some(worst) = beam.peek() {
                if beam.len() >= l && best.dist > worst.0.dist {
                    break;
                }
            }
            for &nb in &self.adj[best.id as usize] {
                if !visited.insert(nb) {
                    continue;
                }
                let d = l2_sq(&self.points[nb as usize].vec, query);
                let cand = Candidate { dist: d, id: nb };
                if beam.len() < l {
                    beam.push(ReverseCand(cand));
                    frontier.push(cand);
                } else if d < beam.peek().unwrap().0.dist {
                    beam.pop();
                    beam.push(ReverseCand(cand));
                    frontier.push(cand);
                }
            }
        }

        let mut out: Vec<Candidate> = beam.into_iter().map(|r| r.0).collect();
        out.sort_by(|a, b| a.dist.partial_cmp(&b.dist).unwrap_or(Ordering::Equal));
        out.into_iter().take(k).map(|c| c.id).collect()
    }

    fn tag(&self) -> &'static str {
        self.tag
    }
}

/// Adapter so the beam heap orders by *largest* distance at the top
/// (standard trick for bounded best-of-k buffers).
#[derive(Copy, Clone)]
struct ReverseCand(Candidate);
impl PartialEq for ReverseCand {
    fn eq(&self, o: &Self) -> bool {
        self.0.dist == o.0.dist && self.0.id == o.0.id
    }
}
impl Eq for ReverseCand {}
impl PartialOrd for ReverseCand {
    fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
        Some(self.cmp(o))
    }
}
impl Ord for ReverseCand {
    fn cmp(&self, o: &Self) -> Ordering {
        self.0
            .dist
            .partial_cmp(&o.0.dist)
            .unwrap_or(Ordering::Equal)
            .then(self.0.id.cmp(&o.0.id))
    }
}

fn build_knn_pool(points: &[Point], l_build: usize) -> Vec<Vec<Candidate>> {
    let n = points.len();
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let mut row: Vec<Candidate> = (0..n)
            .filter(|&j| j != i)
            .map(|j| Candidate {
                dist: l2_sq(&points[i].vec, &points[j].vec),
                id: j as u32,
            })
            .collect();
        row.sort_by(|a, b| a.dist.partial_cmp(&b.dist).unwrap_or(Ordering::Equal));
        row.truncate(l_build);
        out.push(row);
    }
    out
}

fn pick_navigator(points: &[Point]) -> u32 {
    let d = points[0].vec.len();
    let mut centroid = vec![0.0f64; d];
    for p in points {
        for i in 0..d {
            centroid[i] += p.vec[i] as f64;
        }
    }
    let inv = 1.0 / points.len() as f64;
    let centroid: Vec<f32> = centroid.into_iter().map(|x| (x * inv) as f32).collect();

    let mut best = 0u32;
    let mut best_d = f32::INFINITY;
    for p in points {
        let d = l2_sq(&p.vec, &centroid);
        if d < best_d {
            best_d = d;
            best = p.id;
        }
    }
    best
}

fn mrng_prune(points: &[Point], pool: &[Vec<Candidate>], r_max: usize) -> Vec<Vec<u32>> {
    let n = points.len();
    let mut adj: Vec<Vec<u32>> = vec![Vec::with_capacity(r_max); n];
    for p in 0..n {
        let kept = &mut adj[p];
        for cand in &pool[p] {
            if kept.len() >= r_max {
                break;
            }
            // MRNG: keep q iff no kept r has d(p,r) < d(p,q) AND d(r,q) < d(p,q).
            let d_pq = cand.dist;
            let mut occluded = false;
            for &r in kept.iter() {
                // d(p,r) is the distance already recorded for r in the pool.
                // Since kept is populated in ascending d(p,*) order, every
                // existing r satisfies d(p,r) < d(p,q) by construction.
                let d_rq = l2_sq(&points[r as usize].vec, &points[cand.id as usize].vec);
                if d_rq < d_pq {
                    occluded = true;
                    break;
                }
            }
            if !occluded {
                kept.push(cand.id);
            }
        }
    }
    adj
}
