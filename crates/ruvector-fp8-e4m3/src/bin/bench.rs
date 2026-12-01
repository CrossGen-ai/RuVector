//! Real benchmark: generate a synthetic normalized-embedding dataset,
//! measure recall@10 vs f32 ground truth for SQ8 and FP8-E4M3, and
//! time the dot-product kernel for each backend.

use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use ruvector_fp8_e4m3::{
    recall_at_k, topk_by_dot, F32Flat, Fp8E4m3, Sq8, VectorQuantizer,
};
use std::time::Instant;

const N: usize = 50_000;
const D: usize = 256;
const NQ: usize = 500;
const K: usize = 10;

/// Heavy-tailed embedding-like generator: mix of Gaussian body + Laplacian tails,
/// then L2-normalise. This makes SQ8 look as good as it can (max-abs scale) while
/// stressing the small-value regime where FP8 E4M3's floating-point mantissa helps.
fn gen_embedding(d: usize, rng: &mut StdRng) -> Vec<f32> {
    let mut v: Vec<f32> = (0..d)
        .map(|_| {
            if rng.gen_bool(0.1) {
                // heavy tail
                let u: f32 = rng.gen_range(1e-6..1.0);
                let s = if rng.gen_bool(0.5) { 1.0 } else { -1.0 };
                s * (-u.ln()) * 0.8
            } else {
                // gaussian-ish body (Box-Muller light)
                let u1: f32 = rng.gen_range(1e-6..1.0);
                let u2: f32 = rng.gen_range(0.0..1.0);
                (-2.0 * u1.ln()).sqrt() * (2.0 * std::f32::consts::PI * u2).cos() * 0.3
            }
        })
        .collect();
    let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-20);
    for x in &mut v {
        *x /= norm;
    }
    v
}

fn eval_backend<B: VectorQuantizer>(
    mut b: B,
    corpus: &[f32],
    queries: &[f32],
    gt: &[Vec<usize>],
) -> (f32, f64, usize) {
    b.encode(corpus, D);
    let n = corpus.len() / D;
    // Recall
    let mut total = 0f32;
    for qi in 0..NQ {
        let q = &queries[qi * D..(qi + 1) * D];
        let scores: Vec<f32> = (0..n).map(|i| b.dot(q, i)).collect();
        let topk = topk_by_dot(&scores, K);
        total += recall_at_k(&topk, &gt[qi]);
    }
    let recall = total / NQ as f32;
    // Timing: score 50 queries against the full corpus.
    const TIMED_Q: usize = 50;
    let t0 = Instant::now();
    let mut sink = 0f32;
    for qi in 0..TIMED_Q {
        let q = &queries[qi * D..(qi + 1) * D];
        for i in 0..n {
            sink += b.dot(q, i);
        }
    }
    let dt = t0.elapsed().as_secs_f64();
    std::hint::black_box(sink);
    let bpv = b.bytes_per_vector(D);
    (recall, dt, bpv)
}

fn main() {
    let mut rng = StdRng::seed_from_u64(0xC0FFEE);
    println!("== ruvector-fp8-e4m3 bench ==");
    println!("n={N}  d={D}  nq={NQ}  k={K}");

    // Build corpus & queries
    let t0 = Instant::now();
    let mut corpus = Vec::with_capacity(N * D);
    for _ in 0..N {
        corpus.extend(gen_embedding(D, &mut rng));
    }
    let mut queries = Vec::with_capacity(NQ * D);
    for _ in 0..NQ {
        queries.extend(gen_embedding(D, &mut rng));
    }
    println!("data gen: {:.2}s", t0.elapsed().as_secs_f64());

    // Ground truth with f32
    let t0 = Instant::now();
    let mut gt = Vec::with_capacity(NQ);
    for qi in 0..NQ {
        let q = &queries[qi * D..(qi + 1) * D];
        let mut scores = Vec::with_capacity(N);
        for i in 0..N {
            let v = &corpus[i * D..(i + 1) * D];
            scores.push(q.iter().zip(v).map(|(a, b)| a * b).sum::<f32>());
        }
        gt.push(topk_by_dot(&scores, K));
    }
    println!("gt build: {:.2}s", t0.elapsed().as_secs_f64());

    println!("\n{:<10} {:>10} {:>12} {:>12} {:>10}", "backend", "recall@10", "scan ms/q", "MB total", "B/vec");
    println!("{}", "-".repeat(60));
    let runs: Vec<(&str, Box<dyn Fn() -> (f32, f64, usize)>)> = vec![
        ("f32-flat", Box::new(|| eval_backend(F32Flat::new(), &corpus, &queries, &gt))),
        ("sq8-int8", Box::new(|| eval_backend(Sq8::new(), &corpus, &queries, &gt))),
        ("fp8-e4m3", Box::new(|| eval_backend(Fp8E4m3::new(), &corpus, &queries, &gt))),
    ];
    for (label, run) in runs {
        let (recall, dt, bpv) = run();
        let per_q_ms = dt * 1000.0 / 50.0;
        let mb_total = (bpv * N) as f64 / (1024.0 * 1024.0);
        println!(
            "{:<10} {:>10.4} {:>12.2} {:>12.2} {:>10}",
            label, recall, per_q_ms, mb_total, bpv
        );
    }
}
