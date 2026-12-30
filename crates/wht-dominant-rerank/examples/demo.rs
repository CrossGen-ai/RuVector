//! End-to-end measurement: dense-IP topK vs WHT dominant-code topK on
//! synthetic Gaussian data. Prints recall@10 and relative speed estimate
//! based on actual elapsed time.

use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use std::time::Instant;
use wht_dominant_rerank::{footprint_ratio, ip_dense, DominantCode};

fn gauss(rng: &mut ChaCha8Rng, d: usize) -> Vec<f32> {
    (0..d).map(|_| rng.gen::<f32>() - 0.5).collect()
}

fn topk(scores: &[f32], k: usize) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..scores.len()).collect();
    idx.sort_unstable_by(|&a, &b| scores[b].partial_cmp(&scores[a]).unwrap());
    idx.truncate(k);
    idx
}

fn recall_at(gold: &[usize], guess: &[usize]) -> f32 {
    let g: std::collections::HashSet<_> = gold.iter().collect();
    let hits = guess.iter().filter(|x| g.contains(x)).count();
    hits as f32 / gold.len() as f32
}

fn run(d: usize, n: usize, nq: usize, k_vals: &[usize]) {
    println!("\n== d={d}, n={n}, nq={nq} ==");
    let mut rng = ChaCha8Rng::seed_from_u64(0xBEEF);
    let db: Vec<Vec<f32>> = (0..n).map(|_| gauss(&mut rng, d)).collect();
    let queries: Vec<Vec<f32>> = (0..nq).map(|_| gauss(&mut rng, d)).collect();

    // Ground truth: dense top-10
    let t0 = Instant::now();
    let gold: Vec<Vec<usize>> = queries
        .iter()
        .map(|q| {
            let s: Vec<f32> = db.iter().map(|v| ip_dense(q, v)).collect();
            topk(&s, 10)
        })
        .collect();
    let gold_ms = t0.elapsed().as_secs_f64() * 1000.0;
    println!(
        "  dense_f32_topK: {:.2} ms total, {:.3} ms/query",
        gold_ms,
        gold_ms / nq as f64
    );

    for &k in k_vals {
        let t_enc = Instant::now();
        let db_codes: Vec<DominantCode> = db.iter().map(|v| DominantCode::encode(v, k)).collect();
        let q_codes: Vec<DominantCode> = queries.iter().map(|v| DominantCode::encode(v, k)).collect();
        let enc_ms = t_enc.elapsed().as_secs_f64() * 1000.0;

        let t_q = Instant::now();
        let mut recalls = Vec::with_capacity(nq);
        for (qi, qc) in q_codes.iter().enumerate() {
            let s: Vec<f32> = db_codes.iter().map(|c| qc.approx_ip(c, d)).collect();
            let guess = topk(&s, 10);
            recalls.push(recall_at(&gold[qi], &guess));
        }
        let q_ms = t_q.elapsed().as_secs_f64() * 1000.0;
        let r10: f32 = recalls.iter().sum::<f32>() / recalls.len() as f32;
        let ratio = footprint_ratio(d, k);
        println!(
            "  k={k:3}: enc={:.1}ms, query={:.2}ms ({:.3}ms/q), recall@10={:.3}, bytes/vec_ratio={:.3}",
            enc_ms,
            q_ms,
            q_ms / nq as f64,
            r10,
            ratio
        );
    }
}

fn main() {
    run(128, 2000, 100, &[16, 32, 64, 128]);
    run(256, 2000, 100, &[16, 32, 64, 128, 256]);
}
