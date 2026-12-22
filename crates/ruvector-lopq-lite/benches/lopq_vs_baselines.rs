//! Real benchmark: compare recall@10, build time, memory, and search latency
//! for Baseline, OPQ-NP-Global, LOPQ-lite-Permute, LOPQ-lite-Jacobi.
//! No criterion dependency — plain `std::time::Instant` to keep it hermetic.

use ruvector_lopq_lite::{BuildParams, IndexVariant, LopqLiteIndex};
use std::time::Instant;

fn rng_u64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}
fn f32x(state: &mut u64) -> f32 {
    ((rng_u64(state) >> 40) as f32) / (1u64 << 24) as f32
}
fn gauss(state: &mut u64) -> f32 {
    let u1 = f32x(state).max(1e-9);
    let u2 = f32x(state);
    (-2.0 * u1.ln()).sqrt() * (2.0 * std::f32::consts::PI * u2).cos()
}

fn brute_topk(data: &[f32], n: usize, d: usize, q: &[f32], k: usize) -> Vec<u32> {
    let mut dists: Vec<(u32, f32)> = (0..n as u32)
        .map(|i| {
            let mut s = 0.0f32;
            for j in 0..d {
                let e = data[i as usize * d + j] - q[j];
                s += e * e;
            }
            (i, s)
        })
        .collect();
    dists.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap());
    dists.iter().take(k).map(|p| p.0).collect()
}

fn recall(gold: &[u32], got: &[(u32, f32)], k: usize) -> f32 {
    let set: std::collections::HashSet<u32> = gold.iter().copied().take(k).collect();
    let hits = got.iter().take(k).filter(|p| set.contains(&p.0)).count();
    hits as f32 / k as f32
}

fn main() {
    let d = 64;
    let n = 50_000;
    let q_count = 500;
    let n_clusters = 48;
    let mut state: u64 = 2026_12_22;

    println!("# ruvector-lopq-lite benchmark");
    println!("# n={}, d={}, queries={}, synthetic clusters={}", n, d, q_count, n_clusters);

    let centers: Vec<Vec<f32>> = (0..n_clusters)
        .map(|_| (0..d).map(|_| gauss(&mut state) * 6.0).collect())
        .collect();
    let scales: Vec<Vec<f32>> = (0..n_clusters)
        .map(|_| (0..d).map(|_| 0.2 + f32x(&mut state) * 2.5).collect())
        .collect();
    let mut data = vec![0.0f32; n * d];
    for i in 0..n {
        let c = (rng_u64(&mut state) as usize) % n_clusters;
        for j in 0..d {
            data[i * d + j] = centers[c][j] + scales[c][j] * gauss(&mut state);
        }
    }
    let mut queries = vec![0.0f32; q_count * d];
    for i in 0..q_count {
        let c = (rng_u64(&mut state) as usize) % n_clusters;
        for j in 0..d {
            queries[i * d + j] = centers[c][j] + scales[c][j] * gauss(&mut state) * 0.9;
        }
    }

    // Precompute gold once.
    let t0 = Instant::now();
    let golds: Vec<Vec<u32>> = (0..q_count)
        .map(|i| brute_topk(&data, n, d, &queries[i * d..(i + 1) * d], 10))
        .collect();
    let gold_ms = t0.elapsed().as_millis();
    println!("# brute-force gold computed in {} ms\n", gold_ms);

    let p = BuildParams {
        d,
        k: 128,
        m: 8,
        ks: 256,
        kmeans_iters: 10,
        pq_iters: 10,
        seed: 1337,
    };

    let variants = [
        ("baseline", IndexVariant::Baseline),
        ("opq-np-global", IndexVariant::OpqNpGlobal),
        ("lopq-lite-permute", IndexVariant::LopqLitePermute),
        ("lopq-lite-jacobi", IndexVariant::LopqLiteJacobi),
    ];

    let probe_sweep = [1usize, 2, 4, 8, 16, 32];

    println!(
        "{:<20} {:>10} {:>10} {:>10} {:>10} {:>10} {:>8} {:>10} {:>12}",
        "variant", "build_ms", "ivf_B", "pq_cb_B", "xform_B", "codes_B", "nprobe", "recall@10", "q_us"
    );
    for (name, variant) in variants {
        let t0 = Instant::now();
        let idx = LopqLiteIndex::build(variant, &data, n, p.clone());
        let build_ms = t0.elapsed().as_millis();
        let (ivf_b, pq_b, xform_b, codes_b) = idx.memory_breakdown();
        for &nprobe in &probe_sweep {
            let t0 = Instant::now();
            let mut r = 0.0f32;
            for q in 0..q_count {
                let qv = &queries[q * d..(q + 1) * d];
                let (res, _) = idx.search(qv, 10, nprobe);
                r += recall(&golds[q], &res, 10);
            }
            let elapsed = t0.elapsed();
            r /= q_count as f32;
            let q_us = elapsed.as_micros() as f32 / q_count as f32;
            println!(
                "{:<20} {:>10} {:>10} {:>10} {:>10} {:>10} {:>8} {:>10.3} {:>12.1}",
                name, build_ms, ivf_b, pq_b, xform_b, codes_b, nprobe, r, q_us
            );
        }
    }
}
