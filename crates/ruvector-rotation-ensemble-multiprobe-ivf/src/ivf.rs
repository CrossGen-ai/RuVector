//! Minimal IVF index: flat centroid list + per-centroid posting list of
//! vector ids. Owns a reference-free copy of data so searches can be run
//! without lifetime gymnastics in benches.

use crate::l2_sq;

/// A posting list: vector ids assigned to a single centroid.
pub type Posting = Vec<usize>;

/// Owned IVF index with centroids, postings, and a dense vector store.
///
/// Distances use squared L2. For cosine-similar workloads pass L2-normalized
/// vectors to `IvfIndex::build` (the test suite does exactly this).
#[derive(Clone)]
pub struct IvfIndex {
    pub dim: usize,
    pub nlist: usize,
    pub centroids: Vec<Vec<f32>>,
    pub postings: Vec<Posting>,
    pub data: Vec<Vec<f32>>,
}

impl IvfIndex {
    /// Build from pre-computed centroids. Each vector in `data` is assigned
    /// to the nearest centroid by L2 distance.
    pub fn build(data: Vec<Vec<f32>>, centroids: Vec<Vec<f32>>) -> Self {
        assert!(!data.is_empty());
        assert!(!centroids.is_empty());
        let dim = data[0].len();
        let nlist = centroids.len();
        let mut postings: Vec<Posting> = vec![Vec::new(); nlist];
        for (i, v) in data.iter().enumerate() {
            let mut best = 0usize;
            let mut best_d = f32::INFINITY;
            for (ci, c) in centroids.iter().enumerate() {
                let d = l2_sq(v, c);
                if d < best_d {
                    best_d = d;
                    best = ci;
                }
            }
            postings[best].push(i);
        }
        Self { dim, nlist, centroids, postings, data }
    }

    /// Search the given set of centroid ids ("probes") for the top-k nearest
    /// vectors to `query`. Returns (vector_id, squared_distance) pairs, sorted
    /// ascending by distance. Also records the number of full-vector distance
    /// evaluations performed (= sum of probed posting-list sizes).
    pub fn search_probes(
        &self,
        query: &[f32],
        probes: &[usize],
        k: usize,
    ) -> (Vec<(usize, f32)>, usize) {
        let mut heap: Vec<(f32, usize)> = Vec::with_capacity(k + 1);
        let mut evals = 0usize;
        for &cid in probes {
            for &vid in &self.postings[cid] {
                let d = l2_sq(query, &self.data[vid]);
                evals += 1;
                if heap.len() < k {
                    heap.push((d, vid));
                    heap.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
                } else if d < heap.last().unwrap().0 {
                    heap.pop();
                    heap.push((d, vid));
                    heap.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
                }
            }
        }
        (heap.into_iter().map(|(d, i)| (i, d)).collect(), evals)
    }

    /// Return centroid ids ranked by ascending distance to `query`.
    pub fn centroids_ranked(&self, query: &[f32]) -> Vec<(usize, f32)> {
        let mut dists: Vec<(usize, f32)> = self
            .centroids
            .iter()
            .enumerate()
            .map(|(i, c)| (i, l2_sq(query, c)))
            .collect();
        dists.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap());
        dists
    }
}
