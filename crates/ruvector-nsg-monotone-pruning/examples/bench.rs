//! Runnable benchmark used by the research doc. All numbers in the paper
//! come from a single invocation of:
//!
//!   cargo run --release --example bench -p ruvector-nsg-monotone-pruning
//!
//! No mocks, no synthetic timings — every row is a measured wall-clock.

use std::time::Instant;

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

#[derive(Clone, Copy)]
struct Config {
    tag: &'static str,
    l_build: usize,
    r_max: usize,
    l_search: usize,
}

fn main() {
    let n = 10_000usize;
    let d = 64usize;
    let n_queries = 200usize;
    let k = 10usize;

    println!("# NSG MRNG benchmark");
    println!("# dataset: Gaussian U[-1,1], n={n}, d={d}, k={k}, queries={n_queries}");

    let pts = gaussian_dataset(n, d, 2026);
    let queries = gaussian_dataset(n_queries, d, 777);

    // Build & evaluate the flat baseline once; it supplies ground truth.
    let t0 = Instant::now();
    let flat = Flat::build(pts.clone(), BuildParams::default());
    let flat_build_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let truths: Vec<Vec<u32>> = queries.iter().map(|q| flat.search(&q.vec, k)).collect();
    let t0 = Instant::now();
    for q in &queries {
        let _ = flat.search(&q.vec, k);
    }
    let flat_query_us = t0.elapsed().as_secs_f64() * 1e6 / n_queries as f64;

    println!();
    println!("| backend          | R  | L_build | L_search | build_s | avg_deg | q_us   | recall@10 |");
    println!("|------------------|----|---------|----------|---------|---------|--------|-----------|");
    println!(
        "| flat (baseline)  |  - |       - |        - | {:>5.3}   |       - | {:>5.1} |   1.0000  |",
        flat_build_ms / 1000.0,
        flat_query_us
    );

    let configs = [
        Config {
            tag: "nsg-r16",
            l_build: 60,
            r_max: 16,
            l_search: 40,
        },
        Config {
            tag: "nsg-r32",
            l_build: 100,
            r_max: 32,
            l_search: 64,
        },
        Config {
            tag: "nsg-r48",
            l_build: 150,
            r_max: 48,
            l_search: 96,
        },
    ];

    for cfg in configs {
        let params = BuildParams {
            l_build: cfg.l_build,
            r_max: cfg.r_max,
            l_search: cfg.l_search,
        };
        let t0 = Instant::now();
        let idx = NsgGraph::build_tagged(pts.clone(), params, cfg.tag);
        let build_s = t0.elapsed().as_secs_f64();

        let total_edges: usize = idx.adjacency().iter().map(|r| r.len()).sum();
        let avg_deg = total_edges as f32 / n as f32;

        let t0 = Instant::now();
        let mut recall = 0.0f32;
        for (q, truth) in queries.iter().zip(&truths) {
            let got = idx.search(&q.vec, k);
            let truth_set: std::collections::HashSet<u32> = truth.iter().copied().collect();
            let hit = got.iter().filter(|id| truth_set.contains(id)).count();
            recall += hit as f32 / k as f32;
        }
        let q_us = t0.elapsed().as_secs_f64() * 1e6 / n_queries as f64;
        recall /= n_queries as f32;

        println!(
            "| {:<16} | {:>2} | {:>7} | {:>8} | {:>5.3}   | {:>7.2} | {:>5.1} |  {:.4}   |",
            cfg.tag, cfg.r_max, cfg.l_build, cfg.l_search, build_s, avg_deg, q_us, recall
        );
    }

    let speedup_hint = "# speedup = flat_q_us / nsg_q_us (per config, use last column)";
    println!();
    println!("{speedup_hint}");
}
