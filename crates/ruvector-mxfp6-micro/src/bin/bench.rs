//! Real benchmarks for ruvector-mxfp6-micro.
//!
//! Compares four codecs (fp32, mxfp6, int8_sq, int6_sq) on a synthetic dataset
//! drawn from a mixture of Gaussians (approximating embedding-like distributions).
//!
//! Metrics: encoded size per vector, encode throughput, L2-distance evaluation
//! throughput, recall@10 vs FP32 ground truth.

use std::time::Instant;

use ruvector_mxfp6_micro::{
    fp6_table, Fp32Store, Int6Store, Int8Store, MxFp6Store, MxFp6Vector, VectorCodec,
};

const N: usize = 10_000;
const Q: usize = 500;
const DIM: usize = 128;
const K: usize = 10;

// Mulberry32 PRNG — deterministic across runs, no external crate.
fn mulberry(seed: u32) -> impl FnMut() -> f32 {
    let mut s = seed;
    move || {
        s = s.wrapping_add(0x6D2B79F5);
        let mut t = s;
        t = (t ^ (t >> 15)).wrapping_mul(t | 1);
        t ^= t.wrapping_add((t ^ (t >> 7)).wrapping_mul(t | 61));
        (((t ^ (t >> 14)) as f32) / (u32::MAX as f32)) * 2.0 - 1.0
    }
}

fn gauss(r: &mut impl FnMut() -> f32) -> f32 {
    // Box-Muller
    let u1 = (r() + 1.0) / 2.0 + 1e-6;
    let u2 = (r() + 1.0) / 2.0;
    (-2.0_f32 * u1.ln()).sqrt() * (2.0 * std::f32::consts::PI * u2).cos()
}

fn make_dataset() -> (Vec<Vec<f32>>, Vec<Vec<f32>>) {
    let mut r = mulberry(0xC0FFEE);
    // 8 cluster centres in [-2, 2]^dim, then draw from each.
    let n_clusters = 8;
    let centres: Vec<Vec<f32>> = (0..n_clusters)
        .map(|_| (0..DIM).map(|_| r() * 2.0).collect())
        .collect();
    let base: Vec<Vec<f32>> = (0..N)
        .map(|i| {
            let c = &centres[i % n_clusters];
            (0..DIM).map(|k| c[k] + 0.4 * gauss(&mut r)).collect()
        })
        .collect();
    let queries: Vec<Vec<f32>> = (0..Q)
        .map(|i| {
            let c = &centres[i % n_clusters];
            (0..DIM).map(|k| c[k] + 0.5 * gauss(&mut r)).collect()
        })
        .collect();
    (base, queries)
}

fn top_k(scores: &[(usize, f32)], k: usize) -> Vec<usize> {
    let mut v = scores.to_vec();
    v.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap());
    v.into_iter().take(k).map(|(i, _)| i).collect()
}

fn recall_at_k(ground: &[Vec<usize>], got: &[Vec<usize>], k: usize) -> f32 {
    let mut hits = 0_usize;
    for (g, h) in ground.iter().zip(got.iter()) {
        let gs: std::collections::HashSet<_> = g.iter().take(k).collect();
        for x in h.iter().take(k) {
            if gs.contains(x) { hits += 1; }
        }
    }
    (hits as f32) / ((ground.len() * k) as f32)
}

fn benchmark(codec: &dyn VectorCodec, queries: &[Vec<f32>], ground: &[Vec<usize>]) -> (f32, f32) {
    let t0 = Instant::now();
    let mut results: Vec<Vec<usize>> = Vec::with_capacity(queries.len());
    for q in queries {
        let scores: Vec<(usize, f32)> = (0..codec.len()).map(|i| (i, codec.l2_sq(i, q))).collect();
        results.push(top_k(&scores, K));
    }
    let elapsed = t0.elapsed().as_secs_f64();
    let qps = queries.len() as f64 / elapsed;
    let r = recall_at_k(ground, &results, K);
    (r, qps as f32)
}

fn encode_mxfp6_timing(base: &[Vec<f32>]) -> f64 {
    let table = fp6_table();
    let t0 = Instant::now();
    let total: usize = base.iter().map(|v| MxFp6Vector::encode(v, &table).blocks.len()).sum();
    // Prevent optimiser from dropping the work.
    std::hint::black_box(total);
    t0.elapsed().as_secs_f64()
}

fn main() {
    println!("=== ruvector MX-FP6 Block Microscaling — Real Benchmark ===");
    println!("N={N}  DIM={DIM}  Q={Q}  K={K}  block=32\n");

    let (base, queries) = make_dataset();

    // Build FP32 ground truth.
    let fp32 = Fp32Store { vectors: base.clone() };
    println!("Building ground-truth top-{K} (FP32)...");
    let t0 = Instant::now();
    let ground: Vec<Vec<usize>> = queries
        .iter()
        .map(|q| {
            let scores: Vec<(usize, f32)> = (0..fp32.len()).map(|i| (i, fp32.l2_sq(i, q))).collect();
            top_k(&scores, K)
        })
        .collect();
    let gt_secs = t0.elapsed().as_secs_f64();
    println!("  ground truth built in {:.2}s ({:.0} q/s)\n", gt_secs, Q as f64 / gt_secs);

    // Encode time: MX-FP6
    let enc_secs = encode_mxfp6_timing(&base);
    let total_elems = (N * DIM) as f64;
    let enc_mbps = total_elems * 4.0 / (1024.0 * 1024.0) / enc_secs;
    println!("MX-FP6 encode: {:.2}s for {N} vectors × {DIM} dim ({:.1} MB/s input)\n",
        enc_secs, enc_mbps);

    // Build stores
    let mxfp6 = MxFp6Store::from_f32(&base);
    let int8 = Int8Store::from_f32(&base);
    let int6 = Int6Store::from_f32(&base);

    println!("{:<10} {:>10} {:>10} {:>12} {:>10}", "codec", "bits/elt", "bytes/vec", "recall@10", "q/s");
    println!("{:-<60}", "");

    let fp32_bytes = fp32.encoded_bytes(DIM);
    let mxfp6_bytes = mxfp6.encoded_bytes(DIM);
    let int8_bytes = int8.encoded_bytes(DIM);
    let int6_bytes = int6.encoded_bytes(DIM);

    // FP32 reference metrics
    let (r_fp32, qps_fp32) = benchmark(&fp32, &queries, &ground);
    println!("{:<10} {:>10.2} {:>10} {:>12.4} {:>10.0}", fp32.name(), fp32.bits_per_element(), fp32_bytes, r_fp32, qps_fp32);
    let (r_mx, qps_mx) = benchmark(&mxfp6, &queries, &ground);
    println!("{:<10} {:>10.2} {:>10} {:>12.4} {:>10.0}", mxfp6.name(), mxfp6.bits_per_element(), mxfp6_bytes, r_mx, qps_mx);
    let (r_i8, qps_i8) = benchmark(&int8, &queries, &ground);
    println!("{:<10} {:>10.2} {:>10} {:>12.4} {:>10.0}", int8.name(), int8.bits_per_element(), int8_bytes, r_i8, qps_i8);
    let (r_i6, qps_i6) = benchmark(&int6, &queries, &ground);
    println!("{:<10} {:>10.2} {:>10} {:>12.4} {:>10.0}", int6.name(), int6.bits_per_element(), int6_bytes, r_i6, qps_i6);

    // Summary: compression ratio and recall-cost at matched bit budget
    println!();
    println!("Compression vs FP32:");
    println!("  mxfp6   {:.2}x", fp32_bytes as f32 / mxfp6_bytes as f32);
    println!("  int8_sq {:.2}x", fp32_bytes as f32 / int8_bytes as f32);
    println!("  int6_sq {:.2}x", fp32_bytes as f32 / int6_bytes as f32);

    println!();
    println!("Head-to-head at ~6 bit/elt budget: MX-FP6 vs INT6-SQ");
    println!("  recall@10 delta: {:+.4}", r_mx - r_i6);
}
