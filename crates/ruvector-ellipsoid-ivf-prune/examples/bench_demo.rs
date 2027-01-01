//! End-to-end benchmark that produces the numbers quoted in the research doc.
//!
//! Run with:  cargo run --release -p ruvector-ellipsoid-ivf-prune --example bench_demo

use std::time::Instant;

use ruvector_ellipsoid_ivf_prune::data::{anisotropic_gmm, make_queries};
use ruvector_ellipsoid_ivf_prune::index::{
    exact_topk, BoundKind, IvfEllipsoidIndex, SearchConfig,
};

fn main() {
    // Two scenarios:
    //  A) many small cells (nlist=64 on n=20k) — bound-eval overhead competes
    //     with saved per-cell scans (hostile regime for ellipsoid).
    //  B) few big  cells (nlist=16 on n=20k) — each pruned cell saves ~1250
    //     full distance computations, so tighter pruning pays off.
    for &nlist in &[64usize, 16usize] {
        run_scenario(nlist);
    }
}

fn run_scenario(nlist: usize) {
    let n = 20_000usize;
    let d = 64usize;
    let k_clusters = 64usize;
    let seed_data = 2027;
    let seed_q = 9111;
    let k = 10usize;
    let nprobes = [2usize, 4, 8, 16];

    println!("\n\n== ruvector-ellipsoid-ivf-prune / bench_demo / nlist={nlist} ==");
    println!("n={n}  d={d}  clusters={k_clusters}  nlist={nlist}  k={k}");
    println!(
        "bound models: Spherical (baseline), Ellipsoid(rank=4), Ellipsoid(rank=8)"
    );

    println!("\n-- Data generation --");
    let t = Instant::now();
    let (pts, _labels) = anisotropic_gmm(n, d, k_clusters, seed_data);
    let queries = make_queries(500, d, k_clusters, seed_q);
    println!(
        "  generated {n} anisotropic points and {} queries in {:.2?}",
        queries.len(),
        t.elapsed()
    );

    // Build ground truth.
    println!("\n-- Ground-truth exact top-k --");
    let t = Instant::now();
    let gt: Vec<Vec<usize>> = queries
        .iter()
        .map(|q| {
            exact_topk(q, &pts, k)
                .into_iter()
                .map(|(i, _)| i)
                .collect()
        })
        .collect();
    println!(
        "  brute-force ground truth for {} queries in {:.2?}",
        queries.len(),
        t.elapsed()
    );

    // Build three indexes.
    println!("\n-- Index build --");
    let tb = Instant::now();
    let sph = IvfEllipsoidIndex::build(pts.clone(), nlist, BoundKind::Spherical, 12, 7);
    let t_sph = tb.elapsed();
    let tb = Instant::now();
    let ell4 =
        IvfEllipsoidIndex::build(pts.clone(), nlist, BoundKind::Ellipsoid { rank: 4 }, 12, 7);
    let t_ell4 = tb.elapsed();
    let tb = Instant::now();
    let ell8 =
        IvfEllipsoidIndex::build(pts.clone(), nlist, BoundKind::Ellipsoid { rank: 8 }, 12, 7);
    let t_ell8 = tb.elapsed();

    let bound_bytes = |idx: &IvfEllipsoidIndex| -> usize {
        match idx.bound_kind {
            BoundKind::Spherical => idx.postings.len() * std::mem::size_of::<f32>(),
            BoundKind::Ellipsoid { rank } => idx.postings.len() * (rank * d * 4 + rank * 4 + 4),
        }
    };

    println!("  build times:");
    println!("    spherical       : {:.2?}   bound bytes total: {}", t_sph, bound_bytes(&sph));
    println!("    ellipsoid rank=4: {:.2?}   bound bytes total: {}", t_ell4, bound_bytes(&ell4));
    println!("    ellipsoid rank=8: {:.2?}   bound bytes total: {}", t_ell8, bound_bytes(&ell8));

    // Sweep nprobe across all three.
    println!("\n-- Search (sweeping nprobe) --");
    println!(
        "{:<10} {:<10} {:>8} {:>8} {:>10} {:>10} {:>10} {:>9}",
        "bound", "rank", "nprobe", "recall", "fullDist", "pruned%", "us/query", "speedup"
    );

    for &nprobe in &nprobes {
        let cfg = SearchConfig { k, nprobe };

        let (r_sph, fd_sph, pr_sph, us_sph) = run_bench(&sph, &queries, &gt, &cfg);
        let (r_e4, fd_e4, pr_e4, us_e4) = run_bench(&ell4, &queries, &gt, &cfg);
        let (r_e8, fd_e8, pr_e8, us_e8) = run_bench(&ell8, &queries, &gt, &cfg);

        println!(
            "{:<10} {:<10} {:>8} {:>8.3} {:>10.1} {:>9.1}% {:>9.1}us {:>8.2}x",
            "spherical", "--", nprobe, r_sph, fd_sph, pr_sph, us_sph, 1.0
        );
        println!(
            "{:<10} {:<10} {:>8} {:>8.3} {:>10.1} {:>9.1}% {:>9.1}us {:>8.2}x",
            "ellipsoid", "rank=4", nprobe, r_e4, fd_e4, pr_e4, us_e4, us_sph / us_e4.max(1e-6)
        );
        println!(
            "{:<10} {:<10} {:>8} {:>8.3} {:>10.1} {:>9.1}% {:>9.1}us {:>8.2}x",
            "ellipsoid", "rank=8", nprobe, r_e8, fd_e8, pr_e8, us_e8, us_sph / us_e8.max(1e-6)
        );
    }

    println!("\n-- Notes --");
    println!("  recall = |IVF_topk ∩ exact_topk| / k, averaged over queries.");
    println!("  fullDist = avg #full distance computations per query.");
    println!("  pruned%  = avg % of probed cells fully skipped by the bound.");
    println!("  us/query = wall clock per query (includes bound eval, no multi-threading).");
}

fn run_bench(
    idx: &IvfEllipsoidIndex,
    queries: &[Vec<f32>],
    gt: &[Vec<usize>],
    cfg: &SearchConfig,
) -> (f32, f32, f32, f32) {
    let k = cfg.k as f32;
    let mut recall_sum = 0.0f32;
    let mut full_sum = 0u64;
    let mut pruned_sum = 0u64;
    let mut cells_total = 0u64;

    // Warmup.
    for q in queries.iter().take(20.min(queries.len())) {
        let _ = idx.search(q, cfg);
    }

    let t = Instant::now();
    for (qi, q) in queries.iter().enumerate() {
        let (res, stats) = idx.search(q, cfg);
        let got: std::collections::BTreeSet<usize> = res.iter().map(|(i, _)| *i).collect();
        let truth: &[usize] = &gt[qi];
        let hit = truth.iter().filter(|i| got.contains(i)).count() as f32;
        recall_sum += hit / k;
        full_sum += stats.full_distances as u64;
        pruned_sum += stats.cells_pruned as u64;
        cells_total += (stats.cells_pruned + stats.cells_scanned) as u64;
    }
    let elapsed = t.elapsed();
    let nq = queries.len() as f32;
    let per_q_us = elapsed.as_secs_f64() * 1e6 / nq as f64;
    let pruned_pct = if cells_total == 0 {
        0.0
    } else {
        100.0 * pruned_sum as f32 / cells_total as f32
    };
    (
        recall_sum / nq,
        full_sum as f32 / nq,
        pruned_pct,
        per_q_us as f32,
    )
}
