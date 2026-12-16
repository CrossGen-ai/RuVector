//! Real benchmark: EBSQ vs UniformSq vs LloydMax on mixed-tail Gaussian data.
//!
//! Measures: fit latency, encode throughput (MB/s), reconstruction MSE,
//! code entropy, and recall@10 of a brute-force ANN using quantized vectors
//! as the distance proxy (query set held out, ground truth = float32 L2).

use std::time::Instant;

use ruvector_entropy_balanced_sq::{EntropyBalancedSq, LloydMaxSq, Quantizer, UniformSq};

fn mixed_data(n: usize, d: usize, seed: u64, tail_prob: f64, tail_scale: f64) -> Vec<f32> {
    let mut v = Vec::with_capacity(n * d);
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    let mut nxt = || {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((s >> 32) as u32 as f64) / (u32::MAX as f64 + 1.0)
    };
    for _ in 0..(n * d / 2) {
        let u1 = (nxt()).max(1e-12);
        let u2 = nxt();
        let r = (-2.0 * u1.ln()).sqrt();
        let th = 2.0 * std::f64::consts::PI * u2;
        let is_tail = nxt() < tail_prob;
        let scale = if is_tail { tail_scale } else { 1.0 };
        v.push((scale * r * th.cos()) as f32);
        v.push((scale * r * th.sin()) as f32);
    }
    v
}

fn l2_sq_f32(a: &[f32], b: &[f32]) -> f32 {
    let mut s = 0f32;
    for i in 0..a.len() {
        let d = a[i] - b[i];
        s += d * d;
    }
    s
}

fn topk_indices(dists: &[f32], k: usize) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..dists.len()).collect();
    idx.sort_by(|&a, &b| dists[a].partial_cmp(&dists[b]).unwrap_or(std::cmp::Ordering::Equal));
    idx.truncate(k);
    idx.sort();
    idx
}

fn recall(gt: &[Vec<usize>], got: &[Vec<usize>], k: usize) -> f64 {
    let mut hits = 0usize;
    for i in 0..gt.len() {
        let g: std::collections::HashSet<usize> = gt[i].iter().copied().collect();
        for x in &got[i] {
            if g.contains(x) {
                hits += 1;
            }
        }
    }
    hits as f64 / (gt.len() * k) as f64
}

fn encode_all<Q: Quantizer>(q: &Q, data: &[f32], d: usize) -> (Vec<u8>, f64) {
    let per = q.encoded_len();
    let n = data.len() / d;
    let mut out = vec![0u8; n * per];
    let t0 = Instant::now();
    for row in 0..n {
        q.encode(&data[row * d..(row + 1) * d], &mut out[row * per..(row + 1) * per]);
    }
    let dt = t0.elapsed().as_secs_f64();
    let bytes = (n * d * 4) as f64;
    (out, bytes / dt / (1024.0 * 1024.0))
}

fn decode_search<Q: Quantizer>(
    q: &Q,
    codes: &[u8],
    n: usize,
    d: usize,
    queries: &[f32],
    k: usize,
) -> (Vec<Vec<usize>>, f64) {
    let per = q.encoded_len();
    let nq = queries.len() / d;
    let mut rec = vec![0f32; d];
    let mut out = Vec::with_capacity(nq);
    let t0 = Instant::now();
    for qi in 0..nq {
        let qv = &queries[qi * d..(qi + 1) * d];
        let mut dists = Vec::with_capacity(n);
        for i in 0..n {
            q.decode(&codes[i * per..(i + 1) * per], &mut rec);
            dists.push(l2_sq_f32(qv, &rec));
        }
        out.push(topk_indices(&dists, k));
    }
    let dt = t0.elapsed().as_secs_f64();
    (out, dt)
}

fn main() {
    let d = 64;
    let n = 20_000;
    let nq = 200;
    let k = 10;

    println!("[dataset] n={} d={} nq={} k={} mixed-tail Gaussian (10% @ 5x scale)", n, d, nq, k);

    let data = mixed_data(n, d, 7, 0.10, 5.0);
    let queries = mixed_data(nq, d, 1337, 0.10, 5.0);

    // Ground truth brute force f32.
    let t0 = Instant::now();
    let mut gt = Vec::with_capacity(nq);
    for qi in 0..nq {
        let qv = &queries[qi * d..(qi + 1) * d];
        let mut dists = Vec::with_capacity(n);
        for i in 0..n {
            dists.push(l2_sq_f32(qv, &data[i * d..(i + 1) * d]));
        }
        gt.push(topk_indices(&dists, k));
    }
    let gt_dt = t0.elapsed().as_secs_f64();
    println!("[baseline] f32 brute-force full search: {:.2}s ({:.1} μs/query)", gt_dt, gt_dt * 1e6 / nq as f64);

    for &lvl in &[4usize, 16, 256] {
        println!("\n--- levels={} (bits per dim = {}) ---", lvl, (lvl as f64).log2() as u32);

        // EBSQ
        let t0 = Instant::now();
        let eb = EntropyBalancedSq::fit(d, &data, lvl);
        let eb_fit = t0.elapsed().as_secs_f64();
        let (eb_codes, eb_mb) = encode_all(&eb, &data, d);
        let eb_mse = eb.reconstruction_mse(&data);
        let eb_h = eb.code_entropy(&data);
        let (eb_res, eb_srch) = decode_search(&eb, &eb_codes, n, d, &queries, k);
        let eb_rec = recall(&gt, &eb_res, k);

        // Uniform
        let t0 = Instant::now();
        let un = UniformSq::fit(d, &data, lvl);
        let un_fit = t0.elapsed().as_secs_f64();
        let (un_codes, un_mb) = encode_all(&un, &data, d);
        let un_mse = un.reconstruction_mse(&data);
        let (un_res, un_srch) = decode_search(&un, &un_codes, n, d, &queries, k);
        let un_rec = recall(&gt, &un_res, k);

        // Lloyd-Max
        let t0 = Instant::now();
        let ll = LloydMaxSq::fit(d, &data, lvl);
        let ll_fit = t0.elapsed().as_secs_f64();
        let (ll_codes, ll_mb) = encode_all(&ll, &data, d);
        let ll_mse = ll.reconstruction_mse(&data);
        let (ll_res, ll_srch) = decode_search(&ll, &ll_codes, n, d, &queries, k);
        let ll_rec = recall(&gt, &ll_res, k);

        println!(
            "  EBSQ     fit={:7.3}s  enc={:7.1} MB/s  mse={:.5}  H={:.3}/{}  recall@{}={:.3}  search={:.2}s",
            eb_fit, eb_mb, eb_mse, eb_h, (lvl as f64).log2(), k, eb_rec, eb_srch
        );
        println!(
            "  Uniform  fit={:7.3}s  enc={:7.1} MB/s  mse={:.5}                       recall@{}={:.3}  search={:.2}s",
            un_fit, un_mb, un_mse, k, un_rec, un_srch
        );
        println!(
            "  LloydMax fit={:7.3}s  enc={:7.1} MB/s  mse={:.5}                       recall@{}={:.3}  search={:.2}s",
            ll_fit, ll_mb, ll_mse, k, ll_rec, ll_srch
        );

        // Memory
        let eb_bytes = eb_codes.len();
        let un_bytes = un_codes.len();
        let f32_bytes = n * d * 4;
        println!(
            "  sizes: f32={}B  EBSQ={}B ({:.1}x)  Uniform={}B ({:.1}x)",
            f32_bytes,
            eb_bytes, f32_bytes as f64 / eb_bytes as f64,
            un_bytes, f32_bytes as f64 / un_bytes as f64,
        );
    }
}
