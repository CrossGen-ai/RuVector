//! Tiny end-to-end demo: build NSG on 1k Gaussians, search, print recall.

use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use ruvector_nsg_monotone_pruning::{AnnIndex, BuildParams, Flat, NsgGraph, Point};

fn main() {
    let n = 1_000usize;
    let d = 64usize;
    let k = 10usize;
    let mut rng = ChaCha8Rng::seed_from_u64(0);
    let pts: Vec<Point> = (0..n)
        .map(|id| Point {
            id: id as u32,
            vec: (0..d).map(|_| rng.gen::<f32>() * 2.0 - 1.0).collect(),
        })
        .collect();

    let params = BuildParams {
        l_build: 80,
        r_max: 24,
        l_search: 48,
    };
    let flat = Flat::build(pts.clone(), params);
    let nsg = NsgGraph::build(pts.clone(), params);

    let queries: Vec<Point> = (0..30)
        .map(|id| Point {
            id: id as u32,
            vec: (0..d).map(|_| rng.gen::<f32>() * 2.0 - 1.0).collect(),
        })
        .collect();

    let mut recall = 0.0f32;
    for q in &queries {
        let truth: std::collections::HashSet<u32> =
            flat.search(&q.vec, k).into_iter().collect();
        let got = nsg.search(&q.vec, k);
        let hit = got.iter().filter(|id| truth.contains(id)).count();
        recall += hit as f32 / k as f32;
    }
    recall /= queries.len() as f32;

    let total_edges: usize = nsg.adjacency().iter().map(|r| r.len()).sum();
    let avg_deg = total_edges as f32 / n as f32;

    println!("NSG demo (n={n}, d={d}, R={}, L={})", params.r_max, params.l_search);
    println!("  navigator id     : {}", nsg.navigator());
    println!("  avg out-degree   : {avg_deg:.2}");
    println!("  total edges      : {total_edges}");
    println!("  recall@{k}        : {recall:.4}");
}
