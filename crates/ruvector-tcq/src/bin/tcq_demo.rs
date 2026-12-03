//! TCQ reconstruction demo: synthetic gaussian vectors, compare MSE and
//! recall@10 against uncoded 1-bit binary SQ and uncoded 4-level uniform SQ.

use rand::prelude::*;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use ruvector_tcq::{mse, snr_db, BinarySq, TcqCodec, UniformSq};

const D: usize = 256;
const N: usize = 4_000;
const Q: usize = 500;
const K: usize = 10;

fn make_dataset(n: usize, d: usize, seed: u64) -> Vec<Vec<f32>> {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        let mut v = vec![0.0f32; d];
        for x in v.iter_mut() {
            *x = sample_gauss(&mut rng) as f32;
        }
        out.push(v);
    }
    out
}

fn sample_gauss(rng: &mut ChaCha8Rng) -> f64 {
    // Box-Muller
    let u1: f64 = rng.gen_range(1e-12..1.0);
    let u2: f64 = rng.gen_range(0.0..1.0);
    (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut s = 0.0f32;
    for i in 0..a.len() {
        s += a[i] * b[i];
    }
    s
}

fn top_k_ids(scores: &[f32], k: usize) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..scores.len()).collect();
    idx.sort_by(|&a, &b| scores[b].partial_cmp(&scores[a]).unwrap());
    idx.truncate(k);
    idx.sort();
    idx
}

fn recall(gt: &[usize], got: &[usize]) -> f32 {
    let mut hit = 0usize;
    for id in got {
        if gt.binary_search(id).is_ok() {
            hit += 1;
        }
    }
    hit as f32 / gt.len() as f32
}

fn main() {
    println!("== TCQ demo (D={D}, N={N}, Q={Q}, top-k={K}) ==");

    let base = make_dataset(N, D, 42);
    let queries = make_dataset(Q, D, 1337);

    // Fit codecs on a sample of the base.
    let fit_sample: Vec<Vec<f32>> = base.iter().take(400).cloned().collect();
    let flat_sample: Vec<f32> = fit_sample.iter().flatten().copied().collect();

    let tcq = TcqCodec::fit(&fit_sample);
    let bsq = BinarySq::fit(&flat_sample);
    let u4 = UniformSq::fit(4, &flat_sample);
    println!("  TCQ δ={:.4}   BinarySQ δ={:.4}   Uniform-4 range={:.4}",
             tcq.delta, bsq.delta, u4.range);

    // ---------- Encode base ----------
    let t0 = std::time::Instant::now();
    let tcq_codes: Vec<_> = base.iter().map(|v| tcq.encode(v)).collect();
    let tcq_enc_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let t0 = std::time::Instant::now();
    let bsq_codes: Vec<Vec<u8>> = base.iter()
        .map(|v| v.iter().map(|&x| bsq.encode(x)).collect())
        .collect();
    let bsq_enc_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let t0 = std::time::Instant::now();
    let u4_codes: Vec<Vec<u32>> = base.iter()
        .map(|v| v.iter().map(|&x| u4.quantize(x)).collect())
        .collect();
    let u4_enc_ms = t0.elapsed().as_secs_f64() * 1000.0;

    // ---------- Reconstruction accuracy ----------
    let mut mse_tcq = 0.0f64;
    let mut mse_bsq = 0.0f64;
    let mut mse_u4 = 0.0f64;
    for i in 0..N {
        let r_tcq = tcq.decode(&tcq_codes[i]);
        let r_bsq: Vec<f32> = bsq_codes[i].iter().map(|b| bsq.decode(*b)).collect();
        let r_u4: Vec<f32> = u4_codes[i].iter().map(|c| u4.reconstruct(*c)).collect();
        mse_tcq += mse(&base[i], &r_tcq);
        mse_bsq += mse(&base[i], &r_bsq);
        mse_u4 += mse(&base[i], &r_u4);
    }
    mse_tcq /= N as f64;
    mse_bsq /= N as f64;
    mse_u4 /= N as f64;

    // SNR sample on first vector.
    let r0_tcq = tcq.decode(&tcq_codes[0]);
    let r0_bsq: Vec<f32> = bsq_codes[0].iter().map(|b| bsq.decode(*b)).collect();
    let r0_u4: Vec<f32> = u4_codes[0].iter().map(|c| u4.reconstruct(*c)).collect();

    println!();
    println!("== Reconstruction (mean MSE across {N} vectors) ==");
    println!("  Binary SQ  (1 bit/dim):  MSE={:.6}   SNR[0]={:+.2} dB",
             mse_bsq, snr_db(&base[0], &r0_bsq));
    println!("  Uniform-4  (2 bit/dim):  MSE={:.6}   SNR[0]={:+.2} dB",
             mse_u4, snr_db(&base[0], &r0_u4));
    println!("  TCQ        (1 bit/dim + 4 header): MSE={:.6}   SNR[0]={:+.2} dB",
             mse_tcq, snr_db(&base[0], &r0_tcq));
    let gain_db = 10.0 * (mse_bsq / mse_tcq).log10();
    println!("  TCQ vs Binary SQ coding gain: {:+.2} dB (same 1 bit/dim rate)", gain_db);

    // ---------- Retrieval quality ----------
    // Ground truth = exact dot top-K on full-precision vectors.
    let mut gt: Vec<Vec<usize>> = Vec::with_capacity(Q);
    let t0 = std::time::Instant::now();
    for q in &queries {
        let scores: Vec<f32> = base.iter().map(|v| dot(q, v)).collect();
        gt.push(top_k_ids(&scores, K));
    }
    let gt_ms = t0.elapsed().as_secs_f64() * 1000.0;

    // TCQ scoring: dot(q, decoded(code)) via trellis walk.
    let t0 = std::time::Instant::now();
    let mut r_tcq = 0.0f32;
    for (qi, q) in queries.iter().enumerate() {
        let scores: Vec<f32> = tcq_codes.iter().map(|c| tcq.dot_with_query(c, q)).collect();
        let got = top_k_ids(&scores, K);
        r_tcq += recall(&gt[qi], &got);
    }
    let tcq_ms = t0.elapsed().as_secs_f64() * 1000.0;
    r_tcq /= Q as f32;

    // Binary SQ scoring.
    let t0 = std::time::Instant::now();
    let mut r_bsq = 0.0f32;
    for (qi, q) in queries.iter().enumerate() {
        let scores: Vec<f32> = bsq_codes.iter().map(|code| {
            let mut s = 0.0f32;
            for (i, &b) in code.iter().enumerate() {
                s += q[i] * bsq.decode(b);
            }
            s
        }).collect();
        let got = top_k_ids(&scores, K);
        r_bsq += recall(&gt[qi], &got);
    }
    let bsq_ms = t0.elapsed().as_secs_f64() * 1000.0;
    r_bsq /= Q as f32;

    // Uniform-4 scoring.
    let t0 = std::time::Instant::now();
    let mut r_u4 = 0.0f32;
    for (qi, q) in queries.iter().enumerate() {
        let scores: Vec<f32> = u4_codes.iter().map(|code| {
            let mut s = 0.0f32;
            for (i, &c) in code.iter().enumerate() {
                s += q[i] * u4.reconstruct(c);
            }
            s
        }).collect();
        let got = top_k_ids(&scores, K);
        r_u4 += recall(&gt[qi], &got);
    }
    let u4_ms = t0.elapsed().as_secs_f64() * 1000.0;
    r_u4 /= Q as f32;

    println!();
    println!("== Retrieval (recall@{K}, {Q} queries over {N} vectors) ==");
    println!("  Full precision (f32): recall=1.000 (reference)");
    println!("  Binary SQ:            recall={:.3}   scan={:>7.2} ms", r_bsq, bsq_ms);
    println!("  Uniform-4 (2 bit):    recall={:.3}   scan={:>7.2} ms", r_u4, u4_ms);
    println!("  TCQ (1 bit):          recall={:.3}   scan={:>7.2} ms", r_tcq, tcq_ms);
    println!("  Exact f32 reference scan: {:>7.2} ms", gt_ms);

    println!();
    println!("== Encoder throughput ==");
    println!("  Binary SQ encode: {:>6.1} ms  ({:>7.0} vec/s)",
             bsq_enc_ms, N as f64 / (bsq_enc_ms / 1000.0));
    println!("  Uniform-4 encode: {:>6.1} ms  ({:>7.0} vec/s)",
             u4_enc_ms, N as f64 / (u4_enc_ms / 1000.0));
    println!("  TCQ Viterbi enc:  {:>6.1} ms  ({:>7.0} vec/s)",
             tcq_enc_ms, N as f64 / (tcq_enc_ms / 1000.0));

    println!();
    println!("== Storage per vector ==");
    println!("  Binary SQ:  {} bits  ({:.2} bytes)", D, D as f64 / 8.0);
    println!("  Uniform-4:  {} bits  ({:.2} bytes)", 2 * D, 2.0 * D as f64 / 8.0);
    println!("  TCQ:        {} bits  ({:.2} bytes)  [D payload + 4 header]",
             D + 4, (D + 4) as f64 / 8.0);
    println!("  f32 raw:    {} bits  ({} bytes)", 32 * D, 4 * D);
}
