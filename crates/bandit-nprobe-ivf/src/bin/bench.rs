//! Benchmark: fixed nprobe vs Thompson bandit nprobe on an IVF index over
//! a synthetic Gaussian mixture. Numbers in the README/gist are produced
//! by running this binary in `--release`.

use bandit_nprobe_ivf::{gaussian_mixture, recall, Bandit, IvfIndex};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use std::time::Instant;

fn warm_queries(n: usize, dim: usize, clusters: usize, seed: u64) -> Vec<Vec<f32>> {
    // Queries come from the same mixture (just a different seed) so that
    // "hard" vs "easy" queries both occur naturally.
    gaussian_mixture(clusters, n / clusters + 1, dim, 10.0, seed)
        .into_iter()
        .take(n)
        .collect()
}

#[derive(Clone)]
struct Metrics {
    label: String,
    recall: f32,
    avg_nprobe: f32,
    ns_per_query: f32,
}

fn run_fixed(
    idx: &IvfIndex,
    queries: &[Vec<f32>],
    truths: &[Vec<u32>],
    nprobe: usize,
    k: usize,
) -> Metrics {
    let mut sum_recall = 0.0f32;
    let start = Instant::now();
    for (q, t) in queries.iter().zip(truths.iter()) {
        let (order, _) = idx.rank_centroids(q);
        let got = idx.search_with_order(q, &order, nprobe, k);
        sum_recall += recall(&got, t);
    }
    let elapsed = start.elapsed().as_nanos() as f32;
    Metrics {
        label: format!("fixed/nprobe={}", nprobe),
        recall: sum_recall / queries.len() as f32,
        avg_nprobe: nprobe as f32,
        ns_per_query: elapsed / queries.len() as f32,
    }
}

fn run_bandit(
    idx: &IvfIndex,
    queries: &[Vec<f32>],
    truths: &[Vec<u32>],
    arms: Vec<usize>,
    buckets: usize,
    target_recall: f32,
    cost_lambda: f32,
    gap_max: f32,
    seed: u64,
    k: usize,
) -> Metrics {
    let max_arm = *arms.iter().max().unwrap() as f32;
    let min_arm = *arms.iter().min().unwrap() as f32;
    let mut bandit = Bandit::new(arms.clone(), buckets, seed, gap_max);
    let mut reward_rng = StdRng::seed_from_u64(seed ^ 0xA5A5A5A5);
    let mut sum_recall = 0.0f32;
    let mut sum_nprobe = 0.0f32;
    let start = Instant::now();
    for (q, t) in queries.iter().zip(truths.iter()) {
        let (order, cdists) = idx.rank_centroids(q);
        let bucket = bandit.bucket(&cdists);
        let arm_idx = bandit.choose(bucket);
        let nprobe = arms[arm_idx];
        let got = idx.search_with_order(q, &order, nprobe, k);
        let r = recall(&got, t);
        sum_recall += r;
        sum_nprobe += nprobe as f32;

        // Cost-aware continuous reward in [0, 1]:
        //   - if recall meets target, reward favors cheaper arms via a
        //     linear penalty on nprobe.
        //   - if recall misses target, reward is 0.
        // Bernoulli trick: convert to 0/1 by a biased coin flip so we can
        // keep using Beta posteriors (standard Thompson sampling for
        // bounded continuous rewards; see Agrawal & Goyal 2012).
        let cost = (nprobe as f32 - min_arm) / (max_arm - min_arm).max(1e-6);
        let continuous = if r >= target_recall {
            1.0 - cost_lambda * cost
        } else {
            0.0
        }
        .clamp(0.0, 1.0);
        let reward = if reward_rng.gen::<f32>() < continuous { 1.0 } else { 0.0 };
        bandit.update(bucket, arm_idx, reward);
    }
    let elapsed = start.elapsed().as_nanos() as f32;
    Metrics {
        label: format!(
            "bandit/arms={:?}/b={}/t={}/λ={}",
            arms, buckets, target_recall, cost_lambda
        ),
        recall: sum_recall / queries.len() as f32,
        avg_nprobe: sum_nprobe / queries.len() as f32,
        ns_per_query: elapsed / queries.len() as f32,
    }
}

fn run_oracle_minimum(
    idx: &IvfIndex,
    queries: &[Vec<f32>],
    truths: &[Vec<u32>],
    arms: &[usize],
    target_recall: f32,
    k: usize,
) -> Metrics {
    // "Clairvoyant" baseline: for each query, pick the smallest arm that
    // meets target_recall. This lower-bounds nprobe cost without failing
    // target.
    let mut sum_recall = 0.0f32;
    let mut sum_nprobe = 0.0f32;
    let start = Instant::now();
    for (q, t) in queries.iter().zip(truths.iter()) {
        let (order, _) = idx.rank_centroids(q);
        let mut picked = *arms.last().unwrap();
        for &np in arms {
            let got = idx.search_with_order(q, &order, np, k);
            let r = recall(&got, t);
            if r >= target_recall {
                picked = np;
                sum_recall += r;
                break;
            }
            if np == *arms.last().unwrap() {
                sum_recall += r;
            }
        }
        sum_nprobe += picked as f32;
    }
    let elapsed = start.elapsed().as_nanos() as f32;
    Metrics {
        label: format!("oracle-min/arms={:?}/target={}", arms, target_recall),
        recall: sum_recall / queries.len() as f32,
        avg_nprobe: sum_nprobe / queries.len() as f32,
        ns_per_query: elapsed / queries.len() as f32,
    }
}

fn main() {
    // --- scenario parameters (all in-release, deterministic seeds) ---
    let dim = 64;
    let clusters = 16;
    let n_per_cluster = 625; // 10,000 vectors total
    let num_centroids = 64;
    let num_queries = 1000;
    let k = 10;
    let target = 0.90;
    let arms = vec![4usize, 8, 16, 32, 64];
    let buckets = 4;

    println!("# bandit-nprobe-ivf — benchmark ({}d, N={}, k={})",
        dim, clusters * n_per_cluster, k);
    println!("# centroids={} arms={:?} buckets={} target_recall={}",
        num_centroids, arms, buckets, target);

    let t0 = Instant::now();
    let data = gaussian_mixture(clusters, n_per_cluster, dim, 10.0, 11);
    let idx = IvfIndex::build(data, num_centroids, 22);
    let build_ms = t0.elapsed().as_millis();

    let queries = warm_queries(num_queries, dim, clusters, 33);
    // Oracle ground truth once.
    let truths: Vec<Vec<u32>> = {
        let t = Instant::now();
        let v: Vec<Vec<u32>> = queries.iter().map(|q| idx.brute_force(q, k)).collect();
        println!("# brute-force oracle: {} queries in {} ms",
            queries.len(), t.elapsed().as_millis());
        v
    };
    println!("# build={} ms  lists_mean={:.1}  lists_max={}",
        build_ms,
        idx.lists.iter().map(|l| l.len()).sum::<usize>() as f32
            / idx.lists.len() as f32,
        idx.lists.iter().map(|l| l.len()).max().unwrap());

    let mut rows: Vec<Metrics> = Vec::new();
    for &np in &arms {
        rows.push(run_fixed(&idx, &queries, &truths, np, k));
    }
    rows.push(run_oracle_minimum(&idx, &queries, &truths, &arms, target, k));
    for &lam in &[0.3f32, 0.6, 0.85] {
        rows.push(run_bandit(
            &idx, &queries, &truths, arms.clone(), buckets, target, lam, 10.0, 7777, k,
        ));
    }

    println!(
        "\n{:<42} {:>8} {:>12} {:>14}",
        "variant", "recall", "avg_nprobe", "ns/query"
    );
    println!("{}", "-".repeat(80));
    for m in &rows {
        println!(
            "{:<42} {:>8.3} {:>12.2} {:>14.0}",
            m.label, m.recall, m.avg_nprobe, m.ns_per_query
        );
    }

    // "Efficiency" = recall / avg_nprobe, scaled for readability.
    println!(
        "\n{:<42} {:>12}",
        "efficiency = recall / avg_nprobe", "x1000"
    );
    println!("{}", "-".repeat(60));
    for m in &rows {
        println!(
            "{:<42} {:>12.3}",
            m.label,
            1000.0 * m.recall / m.avg_nprobe.max(1e-6)
        );
    }

    // Also sanity: dummy RNG so Clippy stays happy about unused imports
    // if we ever drop the bandit arm.
    let mut rng = StdRng::seed_from_u64(0);
    let _ = rng.gen::<u32>();
}
