//! Compare Identity vs Hadamard vs Butterfly rotations before PQ encoding.
//!
//! Runs on two synthetic datasets:
//!   (A) variance evenly spread across subspaces  — rotation should NOT help
//!   (B) variance concentrated in first d/8 dims  — rotation SHOULD help
//!
//! Reports recall@10 against exact brute-force, memory use, and wall time.

use std::time::Instant;

use ruvector_butterfly_rotation_pq::{
    dataset::{exact_topk, recall_at_k, synthetic_with_variance, VariancePattern},
    Butterfly, PqConfig, ProductQuantizer, RotationKind,
};

struct EvalParams {
    dim: usize,
    n: usize,
    n_train: usize,
    nq: usize,
    m: usize,
    k_cb: usize,
}

fn eval_variant(
    name: &str,
    kind: RotationKind,
    train: &[f32],
    data: &[f32],
    queries: &[f32],
    truth: &[Vec<usize>],
    p: &EvalParams,
) -> (f32, std::time::Duration, std::time::Duration) {
    let rot = Butterfly::new(p.dim, kind, 42);
    let cfg = PqConfig { dim: p.dim, m: p.m, k: p.k_cb, iters: 25, seed: 7 };
    let t_tr = Instant::now();
    let pq = ProductQuantizer::train(train, p.n_train, cfg, rot);
    let train_time = t_tr.elapsed();

    let t_enc = Instant::now();
    let codes = pq.encode_batch(data, p.n);
    let encode_time = t_enc.elapsed();

    let mut preds: Vec<Vec<usize>> = Vec::with_capacity(p.nq);
    for qi in 0..p.nq {
        let q = &queries[qi * p.dim..(qi + 1) * p.dim];
        let lut = pq.compute_lut(q);
        let mut dists: Vec<(usize, f32)> = (0..p.n)
            .map(|i| {
                let c = &codes[i * p.m..(i + 1) * p.m];
                (i, pq.adc(&lut, c))
            })
            .collect();
        dists.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));
        preds.push(dists.into_iter().take(10).map(|p| p.0).collect());
    }
    let r = recall_at_k(&preds, truth, 10);
    println!(
        "  {:<10} recall@10 = {:.4}   bytes/vec = {}   train = {:?}   encode = {:?}",
        name, r, pq.bytes_per_vec(), train_time, encode_time
    );
    (r, train_time, encode_time)
}

fn run_pattern(label: &str, pat: VariancePattern, p: &EvalParams) {
    println!("\n[{}] variance pattern = {:?}", label, pat);
    let (data, queries) = synthetic_with_variance(p.n, p.nq, p.dim, 2026, pat);
    let (train, _) = synthetic_with_variance(p.n_train, 0, p.dim, 9999, pat);

    let t0 = Instant::now();
    let truth: Vec<Vec<usize>> = (0..p.nq)
        .map(|qi| {
            let q = &queries[qi * p.dim..(qi + 1) * p.dim];
            exact_topk(&data, p.n, p.dim, q, 10)
        })
        .collect();
    println!("  ground truth top-10 computed in {:?}", t0.elapsed());

    eval_variant("identity", RotationKind::Identity, &train, &data, &queries, &truth, p);
    eval_variant("hadamard", RotationKind::Hadamard, &train, &data, &queries, &truth, p);
    eval_variant("butterfly", RotationKind::Butterfly, &train, &data, &queries, &truth, p);
}

fn main() {
    let p = EvalParams { dim: 256, n: 10_000, n_train: 5_000, nq: 200, m: 32, k_cb: 256 };
    println!(
        "butterfly-rotation-pq demo: dim={}  n={}  n_train={}  nq={}  m={}  k={}",
        p.dim, p.n, p.n_train, p.nq, p.m, p.k_cb
    );

    run_pattern("A", VariancePattern::EvenlySpread, &p);
    run_pattern("B", VariancePattern::Concentrated, &p);
}
