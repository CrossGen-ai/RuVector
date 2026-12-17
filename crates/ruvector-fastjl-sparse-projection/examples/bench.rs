//! Real benchmark: build each projector, measure
//!   (a) build time,
//!   (b) per-vector projection time,
//!   (c) pairwise-distance preservation (RMSE of sq-distance ratio),
//!   (d) top-k nearest-neighbour recall vs full-d brute force.
//!
//! Runnable with:  cargo run --release --example bench

use ruvector_fastjl_sparse_projection::{
    sq_dist, DenseGaussianJL, FastJL, JLProjector, SparseAchlioptasJL,
};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha20Rng;
use std::time::Instant;

fn gen_dataset(n: usize, d: usize, seed: u64) -> Vec<Vec<f32>> {
    let mut rng = ChaCha20Rng::seed_from_u64(seed);
    (0..n).map(|_| {
        let mut v: Vec<f32> = (0..d).map(|_| rng.gen_range(-1.0f32..1.0)).collect();
        let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-12);
        for x in &mut v { *x /= norm; }
        v
    }).collect()
}

fn brute_topk(base: &[Vec<f32>], q: &[f32], k: usize) -> Vec<u32> {
    let mut scored: Vec<(f32, u32)> = base.iter().enumerate()
        .map(|(i, v)| (sq_dist(q, v), i as u32)).collect();
    scored.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
    scored.into_iter().take(k).map(|(_, i)| i).collect()
}

fn recall(gold: &[u32], candidate: &[u32]) -> f32 {
    let gset: std::collections::HashSet<u32> = gold.iter().copied().collect();
    let hit = candidate.iter().filter(|c| gset.contains(c)).count();
    hit as f32 / gold.len() as f32
}

struct Result {
    name: String,
    build_ms: f32,
    proj_us_per_vec: f32,
    rmse_ratio: f32,
    recall_at_10: f32,
    out_bytes_per_vec: usize,
}

fn eval(
    name: &str,
    projector: &dyn JLProjector,
    base: &[Vec<f32>],
    queries: &[Vec<f32>],
    gold: &[Vec<u32>],
    k: usize,
    build_ms: f32,
) -> Result {
    let _d = base[0].len();
    let out_d = projector.out_dim();

    // (b) projection time: project the whole base and measure.
    let t0 = Instant::now();
    let base_proj: Vec<Vec<f32>> = base.iter().map(|v| projector.project(v)).collect();
    let elapsed = t0.elapsed();
    let proj_us_per_vec = elapsed.as_nanos() as f32 / base.len() as f32 / 1000.0;

    // Project queries.
    let q_proj: Vec<Vec<f32>> = queries.iter().map(|v| projector.project(v)).collect();

    // (c) pairwise-distance preservation on 500 random pairs.
    let mut rng = ChaCha20Rng::seed_from_u64(0xC0FFEE);
    let mut err_sum = 0.0f64;
    let mut n_pairs = 0usize;
    for _ in 0..500 {
        let i = rng.gen_range(0..base.len());
        let j = rng.gen_range(0..base.len());
        if i == j { continue; }
        let d_orig = sq_dist(&base[i], &base[j]).max(1e-12);
        let d_proj = sq_dist(&base_proj[i], &base_proj[j]);
        let ratio = (d_proj / d_orig) - 1.0;
        err_sum += (ratio as f64) * (ratio as f64);
        n_pairs += 1;
    }
    let rmse_ratio = (err_sum / n_pairs as f64).sqrt() as f32;

    // (d) recall@10 against ground truth (brute-force on projected base).
    let mut hits = 0.0f32;
    for (qi, q) in q_proj.iter().enumerate() {
        let cand = brute_topk(&base_proj, q, k);
        hits += recall(&gold[qi], &cand);
    }
    let recall_at_10 = hits / queries.len() as f32;

    Result {
        name: name.to_string(),
        build_ms,
        proj_us_per_vec,
        rmse_ratio,
        recall_at_10,
        out_bytes_per_vec: out_d * 4,
    }
}

fn run(d: usize, k_dim: usize, n: usize, n_queries: usize) {
    println!("\n=== d={}  k={}  n={}  queries={}  ===", d, k_dim, n, n_queries);
    let base = gen_dataset(n, d, 1);
    let queries = gen_dataset(n_queries, d, 2);
    // Ground truth: top-10 on full d.
    let gold: Vec<Vec<u32>> = queries.iter().map(|q| brute_topk(&base, q, 10)).collect();

    let projectors: Vec<(&str, Box<dyn JLProjector>, f32)> = {
        let t0 = Instant::now();
        let p1 = DenseGaussianJL::new(d, k_dim, 101);
        let t1 = t0.elapsed().as_secs_f32() * 1000.0;

        let t0 = Instant::now();
        let p2 = SparseAchlioptasJL::new(d, k_dim, 102);
        let t2 = t0.elapsed().as_secs_f32() * 1000.0;

        let t0 = Instant::now();
        let p3 = FastJL::new(d, k_dim, 0.1, 103);
        let t3 = t0.elapsed().as_secs_f32() * 1000.0;

        vec![
            ("dense-gaussian", Box::new(p1), t1),
            ("sparse-achlioptas", Box::new(p2), t2),
            ("fastjl(q=0.10)", Box::new(p3), t3),
        ]
    };

    let mut rows = Vec::new();
    for (name, p, build_ms) in &projectors {
        let r = eval(name, p.as_ref(), &base, &queries, &gold, 10, *build_ms);
        rows.push(r);
    }

    println!("{:<20} {:>10} {:>14} {:>14} {:>14} {:>14}",
        "variant", "build_ms", "proj_us/vec", "dist_RMSE", "recall@10", "bytes/vec");
    for r in &rows {
        println!("{:<20} {:>10.2} {:>14.3} {:>14.4} {:>14.3} {:>14}",
            r.name, r.build_ms, r.proj_us_per_vec, r.rmse_ratio,
            r.recall_at_10, r.out_bytes_per_vec);
    }
}

fn main() {
    // Representative ANN workloads — medium (OpenAI-style 1536→128) and
    // small (SIFT1M-style 128→32) plus a mid-size (768→96, BERT-ish).
    run(128,  32,  5_000, 100);
    run(768,  96,  5_000, 100);
    run(1536, 128, 2_000, 100);
}
