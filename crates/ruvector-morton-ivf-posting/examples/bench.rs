//! Real benchmark: compare Random vs CentroidDistance vs Morton posting
//! layouts for both full-L2 and early-abandon scans. Prints wall-time
//! per scan, prefetch-adjacency metric, and recall@k agreement.
//!
//! Usage: `cargo run --example bench --release -- <n> <d> <k> <queries>`
//! Defaults: n=200_000 d=64 k=10 queries=200

use rand::{Rng, SeedableRng};
use rand_pcg::Pcg64Mcg;
use ruvector_morton_ivf_posting::{
    scan_topk, scan_topk_early_abandon, Layout, MortonConfig, Posting,
};
use std::time::Instant;

fn parse_arg<T: std::str::FromStr>(args: &[String], i: usize, default: T) -> T {
    args.get(i).and_then(|s| s.parse().ok()).unwrap_or(default)
}

fn adjacency_score(posting: &Posting) -> f64 {
    // Mean L2 between consecutive rows (lower = more spatially coherent).
    let n = posting.len();
    if n < 2 {
        return 0.0;
    }
    let mut s = 0.0_f64;
    for i in 0..n - 1 {
        let a = posting.row(i);
        let b = posting.row(i + 1);
        let mut d = 0.0_f64;
        for j in 0..a.len() {
            let x = (a[j] - b[j]) as f64;
            d += x * x;
        }
        s += d.sqrt();
    }
    s / (n - 1) as f64
}

fn bench_layout(
    label: &str,
    posting: &Posting,
    queries: &[Vec<f32>],
    k: usize,
    reference: Option<&[Vec<u32>]>,
) -> (Vec<Vec<u32>>, f64, f64) {
    // Full scan
    let t0 = Instant::now();
    let mut full_results: Vec<Vec<u32>> = Vec::with_capacity(queries.len());
    for q in queries {
        let hits = scan_topk(posting, q, k);
        full_results.push(hits.iter().map(|h| h.id).collect());
    }
    let full_ms = t0.elapsed().as_secs_f64() * 1000.0;

    // Early-abandon scan
    let t0 = Instant::now();
    let mut ea_results: Vec<Vec<u32>> = Vec::with_capacity(queries.len());
    for q in queries {
        let hits = scan_topk_early_abandon(posting, q, k);
        ea_results.push(hits.iter().map(|h| h.id).collect());
    }
    let ea_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let full_per_q = full_ms / queries.len() as f64;
    let ea_per_q = ea_ms / queries.len() as f64;

    // Correctness vs reference (random layout, full scan).
    let agree = if let Some(r) = reference {
        let mut match_count = 0usize;
        for (a, b) in full_results.iter().zip(r.iter()) {
            let sa: std::collections::BTreeSet<u32> = a.iter().copied().collect();
            let sb: std::collections::BTreeSet<u32> = b.iter().copied().collect();
            if sa == sb {
                match_count += 1;
            }
        }
        100.0 * match_count as f64 / queries.len() as f64
    } else {
        100.0
    };
    let adj = adjacency_score(posting);

    println!(
        "{:<22} full {:>7.3} ms/q  early-abandon {:>7.3} ms/q  speedup {:>5.2}x  adjacency {:>8.4}  agree {:>6.2}%",
        label,
        full_per_q,
        ea_per_q,
        full_per_q / ea_per_q,
        adj,
        agree
    );

    (full_results, full_per_q, ea_per_q)
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let n: usize = parse_arg(&args, 1, 200_000);
    let d: usize = parse_arg(&args, 2, 64);
    let k: usize = parse_arg(&args, 3, 10);
    let n_q: usize = parse_arg(&args, 4, 200);

    println!(
        "bench ruvector-morton-ivf-posting  n={} d={} k={} queries={}",
        n, d, k, n_q
    );

    let mut rng = Pcg64Mcg::seed_from_u64(0xC0FFEE);
    // Centroid near origin, posting vectors drawn from a 3-mode Gaussian
    // mixture to mimic real IVF posting structure (not uniform).
    let centroid: Vec<f32> = vec![0.0; d];
    let modes: Vec<Vec<f32>> = (0..3)
        .map(|_| (0..d).map(|_| rng.gen_range(-2.0_f32..2.0)).collect())
        .collect();
    let ids: Vec<u32> = (0..n as u32).collect();
    let vectors: Vec<Vec<f32>> = (0..n)
        .map(|_| {
            let m = &modes[rng.gen_range(0..modes.len())];
            (0..d).map(|j| m[j] + rng.gen_range(-0.7_f32..0.7)).collect()
        })
        .collect();

    let queries: Vec<Vec<f32>> = (0..n_q)
        .map(|_| {
            let m = &modes[rng.gen_range(0..modes.len())];
            (0..d).map(|j| m[j] + rng.gen_range(-0.7_f32..0.7)).collect()
        })
        .collect();

    // Build three layouts
    let p_rand = Posting::build(
        centroid.clone(),
        ids.clone(),
        vectors.clone(),
        Layout::Random,
        None,
    );
    let p_cd = Posting::build(
        centroid.clone(),
        ids.clone(),
        vectors.clone(),
        Layout::CentroidDistance,
        None,
    );
    // Use first min(d, 16) dims at 4 bits for 64-bit Morton code.
    let dims_used = d.min(16);
    let cfg = MortonConfig::new(4, dims_used);
    let p_morton = Posting::build(
        centroid,
        ids,
        vectors,
        Layout::Morton,
        Some(cfg),
    );

    // Warm pass
    let _ = scan_topk(&p_rand, &queries[0], k);
    let _ = scan_topk(&p_morton, &queries[0], k);

    println!("\n{:-<110}", "");
    let (ref_rand, _full_rand, _ea_rand) = bench_layout("random", &p_rand, &queries, k, None);
    let _ = bench_layout(
        "centroid-distance",
        &p_cd,
        &queries,
        k,
        Some(&ref_rand),
    );
    let _ = bench_layout("morton (z-order)", &p_morton, &queries, k, Some(&ref_rand));
    println!("{:-<110}", "");

    // Adjacency breakdown (what we expect: morton << cd < random in L2 adjacency).
    println!(
        "\nadjacency (mean L2 between consecutive rows, lower = more coherent):"
    );
    println!("  random              : {:.4}", adjacency_score(&p_rand));
    println!("  centroid-distance   : {:.4}", adjacency_score(&p_cd));
    println!("  morton (z-order)    : {:.4}", adjacency_score(&p_morton));

    println!("\nnote: numbers vary by CPU/OS; captured sample in the research doc.");
}
