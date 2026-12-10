//! Benchmark harness: Count-Sketch vs Sparse Rademacher vs Gaussian JL
//! on a synthetic workload. Prints real wall-clock numbers plus recall.
//!
//! Run with: cargo run --release -p ruvector-count-sketch-ip --example demo

use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha12Rng;
use ruvector_count_sketch_ip::*;
use std::time::Instant;

fn gen(n: usize, d: usize, seed: u64) -> Vec<f32> {
    let mut rng = ChaCha12Rng::seed_from_u64(seed);
    (0..n * d).map(|_| rng.gen::<f32>() * 2.0 - 1.0).collect()
}

fn l2_normalize(v: &mut [f32]) {
    let n = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-12);
    for x in v.iter_mut() { *x /= n; }
}

fn normalize_rows(x: &mut [f32], d: usize) {
    for row in x.chunks_mut(d) { l2_normalize(row); }
}

fn time_project(p: &dyn Projector, db: &[f32], n: usize) -> (Vec<f32>, f64) {
    let t = Instant::now();
    let tbl = build_table(p, db, n);
    (tbl, t.elapsed().as_secs_f64())
}

fn eval(
    name: &str,
    p: &dyn Projector,
    db: &[f32], d: usize, n: usize,
    queries: &[f32], nq: usize,
    k: usize, shortlist: usize,
    ground_truth: &[Vec<(usize, f32)>],
) {
    let m = p.output_dim();
    let (table, build_s) = time_project(p, db, n);

    // Per-query: project query + score shortlist + rerank exact.
    let t0 = Instant::now();
    let mut recalls = Vec::with_capacity(nq);
    let mut qsketch = vec![0.0f32; m];
    for qi in 0..nq {
        let q = &queries[qi * d..(qi + 1) * d];
        p.project(q, &mut qsketch);
        let approx = topk_approx(&table, m, &qsketch, shortlist);
        // Rerank: exact IP on the shortlisted candidates only.
        let mut reranked: Vec<(usize, f32)> = approx.iter()
            .map(|&(i, _)| (i, dot(&db[i * d..(i + 1) * d], q)))
            .collect();
        reranked.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
        reranked.truncate(k);
        recalls.push(recall_at_k(&reranked, &ground_truth[qi], k));
    }
    let query_s = t0.elapsed().as_secs_f64();

    let mean_r = recalls.iter().sum::<f32>() / recalls.len() as f32;
    let avg_us = (query_s / nq as f64) * 1e6;
    let table_mb = (table.len() * 4) as f64 / (1024.0 * 1024.0);
    println!(
        "{name:28} m={m:4}  build={build_s:7.3}s  table={table_mb:7.2}MB  query={avg_us:8.1}us  recall@{k}={mean_r:.3}"
    );
}

fn main() {
    let d = 256;
    let n = 20_000;
    let nq = 200;
    let k = 10;
    let shortlist = 100;

    println!("=== Count-Sketch IP prefilter: n={n} d={d} nq={nq} k={k} shortlist={shortlist} ===");

    let mut db = gen(n, d, 42);
    let mut queries = gen(nq, d, 43);
    normalize_rows(&mut db, d);
    normalize_rows(&mut queries, d);

    // Ground-truth exact top-k per query.
    let t0 = Instant::now();
    let mut gt = Vec::with_capacity(nq);
    for qi in 0..nq {
        gt.push(topk_exact(&db, d, &queries[qi * d..(qi + 1) * d], k));
    }
    let gt_us = (t0.elapsed().as_secs_f64() / nq as f64) * 1e6;
    println!("baseline exact top-{k} per query: {gt_us:.1}us\n");

    for &m in &[64usize, 128, 256] {
        println!("--- sketch width m={m} ---");
        let cs = CountSketch::new(d, m, 7);
        eval("CountSketch", &cs, &db, d, n, &queries, nq, k, shortlist, &gt);

        let sr = SparseRademacher::new(d, m, 8);
        eval("SparseRademacher (1/3)", &sr, &db, d, n, &queries, nq, k, shortlist, &gt);

        let gj = GaussianJL::new(d, m, 9);
        eval("GaussianJL", &gj, &db, d, n, &queries, nq, k, shortlist, &gt);
        println!();
    }

    println!("done.");
}
