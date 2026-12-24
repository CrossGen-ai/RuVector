//! End-to-end benchmark: builds a synthetic IVF corpus and measures recall@10
//! and work (full-vector evals + centroid comparisons) for three probe
//! strategies at a matched probe budget.
//!
//! Workload: Gaussian mixture, 20k vectors, dim=128, 200 queries. All numbers
//! reported here come from `cargo run --release --bin rotation-ensemble-bench`.

use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha12Rng;
use ruvector_rotation_ensemble_multiprobe_ivf::{
    brute_force_topk, kmeans, GaussianJitterProbe, IvfIndex, MultiProbeStrategy,
    RotationEnsembleProbe, TopKProbe,
};
use std::time::Instant;

fn make_dataset(
    n: usize,
    dim: usize,
    n_clusters: usize,
    seed: u64,
) -> (Vec<Vec<f32>>, Vec<Vec<f32>>) {
    let mut rng = ChaCha12Rng::seed_from_u64(seed);
    // Cluster centers.
    let centers: Vec<Vec<f32>> = (0..n_clusters)
        .map(|_| (0..dim).map(|_| (rng.gen::<f32>() - 0.5) * 10.0).collect())
        .collect();
    let mut data = Vec::with_capacity(n);
    for _ in 0..n {
        let c = &centers[rng.gen_range(0..n_clusters)];
        let v: Vec<f32> = c.iter().map(|x| x + 0.9 * (rng.gen::<f32>() - 0.5)).collect();
        data.push(v);
    }
    // Build 200 queries drawn near cluster boundaries: mix two random centers.
    let n_queries = 200;
    let mut queries = Vec::with_capacity(n_queries);
    for _ in 0..n_queries {
        let a = rng.gen_range(0..n_clusters);
        let mut b = rng.gen_range(0..n_clusters);
        while b == a {
            b = rng.gen_range(0..n_clusters);
        }
        let t: f32 = 0.35 + 0.30 * rng.gen::<f32>();
        let q: Vec<f32> = centers[a]
            .iter()
            .zip(centers[b].iter())
            .map(|(x, y)| t * x + (1.0 - t) * y + 0.6 * (rng.gen::<f32>() - 0.5))
            .collect();
        queries.push(q);
    }
    (data, queries)
}

#[derive(Default, Clone, Copy)]
struct Agg {
    recall_sum: f32,
    probe_cells_sum: usize,
    vector_evals_sum: usize,
    centroid_cmp_sum: usize,
    query_us_sum: u128,
    n: usize,
}

fn eval<S: MultiProbeStrategy>(
    name: &str,
    index: &IvfIndex,
    queries: &[Vec<f32>],
    truth: &[Vec<usize>],
    k: usize,
    strat: &S,
) -> Agg {
    let mut a = Agg::default();
    for (qi, q) in queries.iter().enumerate() {
        let t0 = Instant::now();
        let (probes, stats) = strat.probe(index, q);
        let (hits, evals) = index.search_probes(q, &probes, k);
        let dt_us = t0.elapsed().as_micros();
        let gt: &[usize] = &truth[qi];
        let got: Vec<usize> = hits.iter().map(|(i, _)| *i).collect();
        let hit_count = got.iter().filter(|x| gt.contains(x)).count();
        a.recall_sum += hit_count as f32 / k as f32;
        a.probe_cells_sum += probes.len();
        a.vector_evals_sum += evals;
        a.centroid_cmp_sum += stats.centroid_comparisons;
        a.query_us_sum += dt_us;
        a.n += 1;
    }
    let recall = a.recall_sum / a.n as f32;
    let probe_cells = a.probe_cells_sum as f32 / a.n as f32;
    let evals = a.vector_evals_sum as f32 / a.n as f32;
    let cmp = a.centroid_cmp_sum as f32 / a.n as f32;
    let us = a.query_us_sum as f32 / a.n as f32;
    println!(
        "  {:<22}  recall@10 = {:.3}   probes = {:5.1}   vec_evals = {:7.1}   centroid_cmps = {:6.0}   avg_us = {:6.1}",
        name, recall, probe_cells, evals, cmp, us
    );
    a
}

fn main() {
    let n = 20_000usize;
    let dim = 128usize;
    let n_clusters = 32usize;
    let nlist = 128usize;
    let k = 10usize;
    let seed = 20261224u64;

    println!("# Rotation-Ensemble Multi-Probe IVF (RE-MP-IVF) bench");
    println!(
        "# N={}  dim={}  gaussian_mixture_clusters={}  nlist={}  k={}  seed={}",
        n, dim, n_clusters, nlist, k, seed
    );

    let (data, queries) = make_dataset(n, dim, n_clusters, seed);
    println!("## building: kmeans({} iters) + IVF assign ...", 15);
    let t0 = Instant::now();
    let centroids = kmeans(&data, nlist, 15, seed);
    let index = IvfIndex::build(data.clone(), centroids);
    let build_ms = t0.elapsed().as_millis();
    println!("   build_ms = {}", build_ms);

    // Posting-size distribution.
    let mut sizes: Vec<usize> = index.postings.iter().map(|p| p.len()).collect();
    sizes.sort_unstable();
    println!(
        "   posting_sizes:  min={} p50={} p95={} max={}",
        sizes[0],
        sizes[sizes.len() / 2],
        sizes[(sizes.len() * 95) / 100],
        sizes[sizes.len() - 1],
    );

    println!("## computing brute-force ground truth ...");
    let t0 = Instant::now();
    let truth: Vec<Vec<usize>> = queries.iter().map(|q| brute_force_topk(q, &data, k)).collect();
    println!("   gt_ms = {}", t0.elapsed().as_millis());

    // Choose probe budgets. For each K_total (ensemble union size target),
    // compare the three strategies at a comparable union size.
    for &k_total in &[1usize, 2, 4, 8, 16, 32] {
        println!("### target union size ≈ {}", k_total);

        // Baseline: TopK with k = k_total.
        eval(
            &format!("TopK(k={})", k_total),
            &index,
            &queries,
            &truth,
            k,
            &TopKProbe { k: k_total },
        );

        // Gaussian jitter: n_jitters * top_p chosen so expected union ≈ k_total.
        let n_jit = ((k_total as f32).sqrt().ceil() as usize).max(2);
        let top_p_j = ((k_total + n_jit - 1) / n_jit).max(1);
        eval(
            &format!("Jitter(J={} p={} s=0.30)", n_jit, top_p_j),
            &index,
            &queries,
            &truth,
            k,
            &GaussianJitterProbe {
                n_jitters: n_jit,
                top_p: top_p_j,
                sigma: 0.30,
                base_seed: seed,
            },
        );

        // Rotation ensemble.
        let n_sk = n_jit;
        let top_p_r = top_p_j;
        let target_dim = (dim / 4).max(16);
        let re =
            RotationEnsembleProbe::build(&index, n_sk, target_dim, top_p_r, seed.wrapping_mul(7));
        eval(
            &format!("RotEns(K={} p={} m={})", n_sk, top_p_r, target_dim),
            &index,
            &queries,
            &truth,
            k,
            &re,
        );
    }
}
