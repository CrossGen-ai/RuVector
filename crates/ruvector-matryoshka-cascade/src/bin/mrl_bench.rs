//! Benchmark binary: measures latency and recall for FullScan,
//! PrefixOnlyScan, and MrlCascade across several prefix widths.
//!
//! Emits a single Markdown table to stdout. Pure `cargo run --release`
//! driven — no external harness.

use std::time::Instant;

use ruvector_matryoshka_cascade::{
    FullScan, MrlCascade, PrefixOnlyScan, VectorSearch, generate_mrl_dataset, recall_at_k,
};

fn main() {
    let n: usize = 20_000;
    let d: usize = 768;
    let k: usize = 10;
    let n_queries: usize = 200;

    eprintln!("# matryoshka-cascade benchmark");
    eprintln!("# building corpus n={n} d={d}");
    let corpus = generate_mrl_dataset(n, d, 0.05, 42);
    let queries = generate_mrl_dataset(n_queries, d, 0.05, 777);
    eprintln!(
        "# prefix_energy(p=128)={:.3}  prefix_energy(p=64)={:.3}",
        corpus.prefix_energy(128),
        corpus.prefix_energy(64)
    );

    // --- gold top-k via full scan ---
    let full = FullScan { ds: &corpus };
    let (gold, full_ns) = time_search(&full, &queries, k);
    let full_recall = 1.0;

    println!();
    println!(
        "| variant                              | p   | mult | latency/query (µs) | recall@{k} |"
    );
    println!("|--------------------------------------|-----|------|--------------------|-----------|");
    print_row("full-scan (baseline)", d, 1, full_ns, full_recall, k);

    // --- prefix-only baselines ---
    for &p in &[64usize, 128, 256] {
        let scan = PrefixOnlyScan { ds: &corpus, p };
        let (out, ns) = time_search(&scan, &queries, k);
        let r = avg_recall(&out, &gold, k);
        print_row("prefix-only", p, 1, ns, r, k);
    }

    // --- cascade variants: sweep prefix width and shortlist multiplier ---
    for &p in &[64usize, 128, 256] {
        for &mult in &[2usize, 4, 10] {
            let cas = MrlCascade {
                ds: &corpus,
                p,
                mult,
            };
            let (out, ns) = time_search(&cas, &queries, k);
            let r = avg_recall(&out, &gold, k);
            print_row("mrl-cascade", p, mult, ns, r, k);
        }
    }

    println!();
    println!("Notes:");
    println!(
        "- corpus size n={} full_dim d={} queries={} top-k={}",
        n, d, n_queries, k
    );
    println!("- variance_base=0.05 (prefix-energy-at-128 reported above)");
    println!(
        "- vectors are unit-normalized; cosine == dot product; scalar scan, no SIMD intrinsics"
    );
}

fn time_search<S: VectorSearch>(
    scan: &S,
    queries: &ruvector_matryoshka_cascade::MrlDataset,
    k: usize,
) -> (Vec<Vec<(u32, f32)>>, u128) {
    // Warmup pass: run a single query so caches are warm before timing.
    let _ = scan.search(queries.row(0), k);

    let mut out = Vec::with_capacity(queries.n);
    let t0 = Instant::now();
    for i in 0..queries.n {
        let hits = scan.search(queries.row(i), k);
        out.push(hits);
    }
    let ns = t0.elapsed().as_nanos() / queries.n as u128;
    (out, ns)
}

fn avg_recall(got: &[Vec<(u32, f32)>], gold: &[Vec<(u32, f32)>], k: usize) -> f32 {
    let mut acc = 0.0f32;
    for (g, gd) in got.iter().zip(gold.iter()) {
        acc += recall_at_k(g, gd, k);
    }
    acc / got.len() as f32
}

fn print_row(name: &str, p: usize, mult: usize, ns: u128, r: f32, _k: usize) {
    let us = ns as f64 / 1000.0;
    println!(
        "| {:36} | {:3} | {:4} | {:18.2} | {:>8.3} |",
        name, p, mult, us, r
    );
}
