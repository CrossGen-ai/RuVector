//! SR-SQ benchmark.
//!
//! Generates a synthetic dataset (correlated Gaussian mixture so distribution
//! is not uniform), quantizes with deterministic vs stochastic rounding at
//! several bit depths, and reports:
//!   * mean signed L2^2 estimation bias
//!   * mean absolute L2^2 estimation error
//!   * recall@10 vs exact float k-NN
//!   * encode throughput
//!
//! Runs end to end with `cargo run --release -p ruvector-stochastic-rounding-sq --bin sr-sq-bench`.

use rand::SeedableRng;
use rand_chacha::ChaCha20Rng;
use ruvector_stochastic_rounding_sq::{
    Bits, Codebook, NearestEncoder, QuantizedSet, Range, SqEncoder, StochasticEncoder, exact_knn,
    l2_estimation_bias, recall_at_k,
};
use std::time::Instant;

fn gen_mixture(n: usize, d: usize, components: usize, seed: u64) -> Vec<Vec<f32>> {
    // Gaussian mixture so per-dim distributions have heavy tails and the
    // quantizer's deterministic bias is more visible (near-uniform data
    // under-sells the effect).
    let mut rng = ChaCha20Rng::seed_from_u64(seed);
    let mut centers: Vec<Vec<f32>> = Vec::with_capacity(components);
    for _ in 0..components {
        centers.push(
            (0..d)
                .map(|_| (rand::Rng::r#gen::<f32>(&mut rng) * 2.0 - 1.0) * 3.0)
                .collect(),
        );
    }
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        let c = rand::Rng::gen_range(&mut rng, 0..components);
        let mut v = centers[c].clone();
        for di in 0..d {
            // Box-Muller via two uniforms
            let u1: f32 = rand::Rng::r#gen::<f32>(&mut rng).max(1e-7);
            let u2: f32 = rand::Rng::r#gen::<f32>(&mut rng);
            let z = (-2.0_f32 * u1.ln()).sqrt() * (2.0_f32 * std::f32::consts::PI * u2).cos();
            v[di] += 0.5 * z;
        }
        out.push(v);
    }
    out
}

fn time_encode<E: ruvector_stochastic_rounding_sq::SqEncoder>(
    data: &[Vec<f32>],
    mut enc: E,
) -> f64 {
    let d = data[0].len();
    let mut buf = vec![0u32; d];
    let t0 = Instant::now();
    for v in data {
        enc.encode(v, &mut buf);
    }
    let dt = t0.elapsed().as_secs_f64();
    (data.len() as f64) / dt
}

/// Build an "SR ensemble" quantized set: encode each vector M times with SR,
/// average the dequantized values dimension-wise, then quantize back to SQ8.
/// The averaged value is much closer to the true float (variance / M), so the
/// stored codes now carry mostly the raw signal plus a tiny residual noise.
fn build_sr_ensemble(cb: &Codebook, data: &[Vec<f32>], m: usize, seed_base: u64) -> QuantizedSet {
    let d = cb.dim();
    let mut avg_data: Vec<Vec<f32>> = Vec::with_capacity(data.len());
    for v in data {
        let mut sum = vec![0.0f32; d];
        for s in 0..m {
            let mut enc = StochasticEncoder::new(cb, seed_base + s as u64);
            let codes = enc.encode_vec(v);
            for i in 0..d {
                sum[i] += cb.dequant_one(i, codes[i]);
            }
        }
        for i in 0..d {
            sum[i] /= m as f32;
        }
        avg_data.push(sum);
    }
    // Re-quantize deterministically — the averaged floats are what we'll store.
    QuantizedSet::encode_with(&avg_data, cb.clone(), NearestEncoder::new(cb))
}

fn run_variant(label: &str, cb: &Codebook, data: &[Vec<f32>], queries: &[Vec<f32>], k: usize, seed: u64) {
    // Deterministic
    let det = QuantizedSet::encode_with(data, cb.clone(), NearestEncoder::new(cb));
    let (det_signed, det_abs) = l2_estimation_bias(&det, data, queries);
    let mut det_recall = 0.0f32;
    for q in queries {
        let gt = exact_knn(data, q, k);
        let got = det.knn(q, k);
        det_recall += recall_at_k(&gt, &got, k);
    }
    det_recall /= queries.len() as f32;
    let det_rate = time_encode(data, NearestEncoder::new(cb));

    // Stochastic
    let sr = QuantizedSet::encode_with(data, cb.clone(), StochasticEncoder::new(cb, seed));
    let (sr_signed, sr_abs) = l2_estimation_bias(&sr, data, queries);
    let mut sr_recall = 0.0f32;
    for q in queries {
        let gt = exact_knn(data, q, k);
        let got = sr.knn(q, k);
        sr_recall += recall_at_k(&gt, &got, k);
    }
    sr_recall /= queries.len() as f32;
    let sr_rate = time_encode(data, StochasticEncoder::new(cb, seed));

    println!(
        "{:<18} | DET bias {:>+10.5}  |abs| {:>8.5}  r@{} {:>5.3}  enc {:>7.2} Mvec/s \
         | SR  bias {:>+10.5}  |abs| {:>8.5}  r@{} {:>5.3}  enc {:>7.2} Mvec/s",
        label,
        det_signed,
        det_abs,
        k,
        det_recall,
        det_rate / 1e6,
        sr_signed,
        sr_abs,
        k,
        sr_recall,
        sr_rate / 1e6,
    );
}

fn main() {
    let n = 2_000usize;
    let d = 64usize;
    let k = 10usize;
    let n_queries = 128usize;

    println!("SR-SQ benchmark");
    println!(
        "n={}  d={}  k={}  queries={}  dataset=GMM(4 components)",
        n, d, k, n_queries
    );
    println!("{}", "-".repeat(170));

    let data = gen_mixture(n, d, 4, 11);
    let queries = gen_mixture(n_queries, d, 4, 12);
    let range = Range::fit(&data);

    // 4-bit
    let cb4 = Codebook::new(range.clone(), Bits::Four);
    run_variant("SQ4  (4 bit)", &cb4, &data, &queries, k, 101);

    // 8-bit
    let cb8 = Codebook::new(range.clone(), Bits::Eight);
    run_variant("SQ8  (8 bit)", &cb8, &data, &queries, k, 202);

    // SR-ensemble (M=8) at 8-bit: average 8 SR encodings then re-quantize.
    // Storage footprint is still SQ8 (one code per dim); only encode time rises.
    let ens = build_sr_ensemble(&cb8, &data, 8, 500);
    let (ens_signed, ens_abs) = l2_estimation_bias(&ens, &data, &queries);
    let mut ens_recall = 0.0f32;
    for q in &queries {
        let gt = exact_knn(&data, q, k);
        let got = ens.knn(q, k);
        ens_recall += recall_at_k(&gt, &got, k);
    }
    ens_recall /= queries.len() as f32;
    println!(
        "{:<18} | ENS bias {:>+10.5}  |abs| {:>8.5}  r@{} {:>5.3}  (M=8 SR encodes averaged then re-quantized at 8-bit; same storage cost as SQ8)",
        "SQ8 + SR-ensemble", ens_signed, ens_abs, k, ens_recall
    );

    println!("{}", "-".repeat(170));
    println!("bias column: mean signed L2^2 estimation error vs float truth (closer to 0 is better; SR is unbiased in expectation)");
    println!("|abs|       : mean absolute L2^2 estimation error (lower is better)");
    println!("r@k         : brute-force recall@{} vs exact float k-NN", k);
    println!("enc         : encode throughput in Mvec/s (single thread)");
}
