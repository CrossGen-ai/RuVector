//! Demo: train on 8-cluster synthetic data and compare recall@10 of all variants.

use ruvector_lopq_lite::{BuildParams, IndexVariant, LopqLiteIndex};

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
    let n = 20_000;
    let q_count = 200;
    let n_clusters = 32;
    let mut state: u64 = 7;

    // Build synthetic clustery data with anisotropic variance per cluster.
    let centers: Vec<Vec<f32>> = (0..n_clusters)
        .map(|_| (0..d).map(|_| gauss(&mut state) * 6.0).collect())
        .collect();
    let scales: Vec<Vec<f32>> = (0..n_clusters)
        .map(|_| (0..d).map(|_| 0.2 + f32x(&mut state) * 2.0).collect())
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

    let p = BuildParams {
        d,
        k: 64,
        m: 8,
        ks: 128,
        kmeans_iters: 10,
        pq_iters: 10,
        seed: 42,
    };

    let variants = [
        ("baseline", IndexVariant::Baseline),
        ("opq-np-global", IndexVariant::OpqNpGlobal),
        ("lopq-lite-permute", IndexVariant::LopqLitePermute),
        ("lopq-lite-jacobi", IndexVariant::LopqLiteJacobi),
    ];

    println!("# LOPQ-lite demo: n={}, d={}, K={}, M={}, ks={}", n, d, p.k, p.m, p.ks);
    println!("{:<20} {:>12} {:>12} {:>12} {:>10}", "variant", "build_ms", "mem_bytes", "recall@10", "nprobe");
    for (name, variant) in variants {
        let t0 = std::time::Instant::now();
        let idx = LopqLiteIndex::build(variant, &data, n, p.clone());
        let build_ms = t0.elapsed().as_millis();
        let mem = idx.memory_bytes();
        let nprobe = 8;
        let mut r = 0.0f32;
        for q in 0..q_count {
            let qv = &queries[q * d..(q + 1) * d];
            let gold = brute_topk(&data, n, d, qv, 10);
            let (res, _) = idx.search(qv, 10, nprobe);
            r += recall(&gold, &res, 10);
        }
        r /= q_count as f32;
        println!("{:<20} {:>12} {:>12} {:>12.3} {:>10}", name, build_ms, mem, r, nprobe);
    }
}
