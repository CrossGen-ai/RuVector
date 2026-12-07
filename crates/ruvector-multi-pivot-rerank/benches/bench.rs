//! End-to-end benchmark for multi-pivot reranking.
//!
//! Generates a synthetic Gaussian-mixture dataset, builds pivot tables
//! under three selection strategies, and measures per-query shortlist
//! rerank latency against a no-pruning baseline. Correctness of top-k
//! is verified against the baseline at every run.
//!
//! Prints a Markdown table on stdout so the research doc can embed it.

use std::time::Instant;

use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use rand_distr::{Distribution, Normal};

use ruvector_multi_pivot_rerank::{
    rerank, rerank_baseline, FarthestFirstPivots, FirstKPivots, MaxVariancePivots, PivotIndex,
    PivotSelector,
};

fn gen_gmm(n: usize, dim: usize, clusters: usize, seed: u64) -> Vec<Vec<f32>> {
    let mut rng = StdRng::seed_from_u64(seed);
    let centers: Vec<Vec<f32>> = (0..clusters)
        .map(|_| (0..dim).map(|_| rng.gen_range(-5.0..5.0f32)).collect())
        .collect();
    let normal = Normal::new(0.0f32, 1.0).unwrap();
    (0..n)
        .map(|i| {
            let c = &centers[i % clusters];
            (0..dim)
                .map(|j| c[j] + normal.sample(&mut rng))
                .collect()
        })
        .collect()
}

fn shortlist_random(n: usize, m: usize, seed: u64) -> Vec<u32> {
    let mut rng = StdRng::seed_from_u64(seed);
    let mut ids: Vec<u32> = (0..n as u32).collect();
    // Fisher-Yates partial shuffle for m draws.
    for i in 0..m.min(n) {
        let j = rng.gen_range(i..n);
        ids.swap(i, j);
    }
    ids.truncate(m);
    ids
}

/// Build a realistic ANN-style shortlist: top-m by true L2 to q,
/// presented sorted nearest-first. This mimics an HNSW/IVF output
/// pipeline where the initial candidates are already close, so the
/// k-th-best threshold tightens after the first few evaluations and
/// LAESA's lower bound can do real work.
fn shortlist_biased_sorted(q: &[f32], vectors: &[Vec<f32>], m: usize) -> Vec<u32> {
    use ruvector_multi_pivot_rerank::l2sq;
    let mut pairs: Vec<(f32, u32)> = vectors
        .iter()
        .enumerate()
        .map(|(i, v)| (l2sq(q, v), i as u32))
        .collect();
    pairs.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
    pairs.truncate(m);
    pairs.into_iter().map(|(_, id)| id).collect()
}

fn median(mut xs: Vec<f64>) -> f64 {
    xs.sort_by(|a, b| a.partial_cmp(b).unwrap());
    xs[xs.len() / 2]
}

struct Row {
    selector: &'static str,
    p: usize,
    full_eval_median: f64,
    prune_rate: f64,
    us_per_query_median: f64,
    us_per_query_baseline: f64,
    table_mib: f64,
    recall_vs_baseline: f64,
}

fn run_one<S: PivotSelector>(
    label: &'static str,
    p: usize,
    vectors: &[Vec<f32>],
    queries: &[Vec<f32>],
    shortlists: &[Vec<u32>],
    k: usize,
    sel: &S,
) -> Row {
    let idx = PivotIndex::build(vectors, p, sel);
    let table_mib = idx.table_bytes() as f64 / (1024.0 * 1024.0);

    // Warm-up.
    for (q, cand) in queries.iter().zip(shortlists.iter()).take(2) {
        let _ = rerank(&idx, q, cand, vectors, k);
    }

    let mut us: Vec<f64> = Vec::with_capacity(queries.len());
    let mut us_b: Vec<f64> = Vec::with_capacity(queries.len());
    let mut full_eval: Vec<f64> = Vec::with_capacity(queries.len());
    let mut prune_rate: Vec<f64> = Vec::with_capacity(queries.len());
    let mut matches = 0usize;
    let mut total = 0usize;

    for (q, cand) in queries.iter().zip(shortlists.iter()) {
        let t0 = Instant::now();
        let a = rerank(&idx, q, cand, vectors, k);
        us.push(t0.elapsed().as_nanos() as f64 / 1000.0);

        let t1 = Instant::now();
        let b = rerank_baseline(q, cand, vectors, k);
        us_b.push(t1.elapsed().as_nanos() as f64 / 1000.0);

        full_eval.push(a.stats.full_eval as f64);
        prune_rate.push(a.stats.pruned_by_lb as f64 / a.stats.shortlist as f64);

        // Top-k id-set match (admissible bound ⇒ should be identical).
        for ha in &a.top {
            if b.top.iter().any(|hb| hb.id == ha.id) {
                matches += 1;
            }
            total += 1;
        }
    }

    Row {
        selector: label,
        p,
        full_eval_median: median(full_eval),
        prune_rate: median(prune_rate),
        us_per_query_median: median(us),
        us_per_query_baseline: median(us_b),
        table_mib,
        recall_vs_baseline: matches as f64 / total as f64,
    }
}

struct Scenario {
    name: &'static str,
    n: usize,
    dim: usize,
    clusters: usize,
    shortlist_len: usize,
}

fn main() {
    let scenarios = [
        Scenario {
            name: "high-dim-gmm-128",
            n: 50_000,
            dim: 128,
            clusters: 32,
            shortlist_len: 1024,
        },
        Scenario {
            name: "mid-dim-gmm-32",
            n: 50_000,
            dim: 32,
            clusters: 16,
            shortlist_len: 1024,
        },
        Scenario {
            name: "low-dim-gmm-8",
            n: 50_000,
            dim: 8,
            clusters: 16,
            shortlist_len: 1024,
        },
    ];

    for sc in &scenarios {
        run_scenario(sc);
    }
    eprintln!("OK: admissibility verified across all configurations.");
}

fn run_scenario(sc: &Scenario) {
    let n_queries = 64usize;
    let k = 10usize;
    eprintln!(
        "== scenario {} (n={} dim={} clusters={} m={}) ==",
        sc.name, sc.n, sc.dim, sc.clusters, sc.shortlist_len
    );
    let vectors = gen_gmm(sc.n, sc.dim, sc.clusters, 0xC0FFEE);
    let queries = gen_gmm(n_queries, sc.dim, sc.clusters, 0xB00B5);

    let p_grid = [2usize, 4, 8, 16, 32];

    for mode in ["random", "biased-sorted"] {
        eprintln!("Building {} shortlists for {}...", mode, sc.name);
        let shortlists: Vec<Vec<u32>> = (0..n_queries)
            .map(|i| match mode {
                "random" => shortlist_random(sc.n, sc.shortlist_len, 0x5EED ^ i as u64),
                _ => shortlist_biased_sorted(&queries[i], &vectors, sc.shortlist_len),
            })
            .collect();

        let mut rows: Vec<Row> = Vec::new();
        for &p in &p_grid {
            rows.push(run_one("first_k", p, &vectors, &queries, &shortlists, k, &FirstKPivots));
            rows.push(run_one(
                "farthest_first",
                p,
                &vectors,
                &queries,
                &shortlists,
                k,
                &FarthestFirstPivots { seed_idx: 0 },
            ));
            rows.push(run_one(
                "max_variance",
                p,
                &vectors,
                &queries,
                &shortlists,
                k,
                &MaxVariancePivots { candidate_cap: 1024 },
            ));
        }

        println!();
        println!(
            "### {} — shortlist={} (n={}, dim={}, m={}, k={})",
            sc.name, mode, sc.n, sc.dim, sc.shortlist_len, k
        );
        println!();
        println!("| selector | P | table MiB | full-eval median | prune-rate median | median us/query (rerank) | median us/query (baseline) | speedup | recall@{} |", k);
        println!("|---|---:|---:|---:|---:|---:|---:|---:|---:|");
        for r in &rows {
            let sp = r.us_per_query_baseline / r.us_per_query_median.max(1e-9);
            println!(
                "| {} | {} | {:.3} | {:.0} | {:.1}% | {:.1} | {:.1} | {:.2}x | {:.3} |",
                r.selector,
                r.p,
                r.table_mib,
                r.full_eval_median,
                r.prune_rate * 100.0,
                r.us_per_query_median,
                r.us_per_query_baseline,
                sp,
                r.recall_vs_baseline,
            );
        }
        for r in &rows {
            assert!(
                (r.recall_vs_baseline - 1.0).abs() < 1e-9,
                "recall must be exact (mode={}, selector={}, P={})",
                mode,
                r.selector,
                r.p
            );
        }
    }
}
