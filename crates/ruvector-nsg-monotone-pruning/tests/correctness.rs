//! Sanity + recall tests. Every number is computed from the flat baseline
//! so there's no hard-coded expected value that could rot.

use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use ruvector_nsg_monotone_pruning::{AnnIndex, BuildParams, Flat, NsgGraph, Point};

fn gaussian_dataset(n: usize, d: usize, seed: u64) -> Vec<Point> {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    (0..n)
        .map(|id| Point {
            id: id as u32,
            vec: (0..d).map(|_| rng.gen::<f32>() * 2.0 - 1.0).collect(),
        })
        .collect()
}

fn recall_at_k(got: &[u32], truth: &[u32], k: usize) -> f32 {
    let got: std::collections::HashSet<u32> = got.iter().copied().take(k).collect();
    let hit = truth.iter().take(k).filter(|id| got.contains(id)).count();
    hit as f32 / k as f32
}

#[test]
fn flat_is_identity() {
    let pts = gaussian_dataset(200, 16, 1);
    let flat = Flat::build(pts.clone(), BuildParams::default());
    for q in pts.iter().take(5) {
        let res = flat.search(&q.vec, 1);
        assert_eq!(res[0], q.id, "flat failed to return self for id {}", q.id);
    }
}

#[test]
fn nsg_recall_matches_flat_on_small_gaussian() {
    let pts = gaussian_dataset(500, 32, 7);
    let flat = Flat::build(pts.clone(), BuildParams::default());
    let nsg = NsgGraph::build(
        pts.clone(),
        BuildParams {
            l_build: 60,
            r_max: 20,
            l_search: 50,
        },
    );
    let queries = gaussian_dataset(20, 32, 42);
    let mut acc = 0.0f32;
    for q in &queries {
        let truth = flat.search(&q.vec, 10);
        let got = nsg.search(&q.vec, 10);
        acc += recall_at_k(&got, &truth, 10);
    }
    acc /= queries.len() as f32;
    // On 500 pts with tight NSG params we expect essentially perfect recall.
    assert!(acc >= 0.90, "recall@10 was {acc}, expected >= 0.90");
}

#[test]
fn nsg_degree_respected() {
    let pts = gaussian_dataset(300, 16, 11);
    let r_max = 12;
    let nsg = NsgGraph::build(
        pts,
        BuildParams {
            l_build: 40,
            r_max,
            l_search: 32,
        },
    );
    for row in nsg.adjacency() {
        assert!(row.len() <= r_max);
    }
}

#[test]
fn navigator_is_valid_index() {
    let pts = gaussian_dataset(200, 8, 2);
    let n = pts.len() as u32;
    let nsg = NsgGraph::build(pts, BuildParams::default());
    assert!(nsg.navigator() < n);
}

#[test]
fn search_returns_exactly_k() {
    let pts = gaussian_dataset(300, 16, 3);
    let nsg = NsgGraph::build(pts, BuildParams::default());
    let q = gaussian_dataset(1, 16, 99).remove(0);
    for k in [1, 5, 10, 20] {
        let res = nsg.search(&q.vec, k);
        assert_eq!(res.len(), k);
    }
}
