// Real benchmark: synthetic d=64 Gaussian corpus, 20k vectors, 500 queries,
// top-k=10. Measures build time (train+add), codebook bytes/vector,
// query time, and recall@10 vs flat-f32 truth.
use ruvector_kpq::*;
use std::time::Instant;

fn bench_backend(
    name: &str,
    mut idx: Box<dyn VectorQuantizer>,
    base: &[f32],
    queries: &[f32],
    dim: usize,
    truth: &[Vec<u32>],
    k: usize,
) {
    let t0 = Instant::now();
    idx.add(base);
    let build_ms = t0.elapsed().as_secs_f64() * 1e3;

    let mut recalls = 0.0;
    let nq = queries.len() / dim;
    let t0 = Instant::now();
    for i in 0..nq {
        let q = &queries[i * dim..(i + 1) * dim];
        let got = idx.search(q, k);
        recalls += recall(&truth[i], &got);
    }
    let total_ms = t0.elapsed().as_secs_f64() * 1e3;
    let r = recalls / nq as f32;
    println!(
        "{:<12} recall@{} {:.4}   build {:>7.1} ms   query {:>6.3} ms/q   bytes/vec {:>5}   codebook {:>8} B",
        name,
        k,
        r,
        build_ms,
        total_ms / nq as f64,
        idx.bytes_per_vector(),
        idx.codebook_bytes()
    );
}

fn main() {
    let n: usize = std::env::var("N").ok().and_then(|s| s.parse().ok()).unwrap_or(20_000);
    let nq: usize = std::env::var("NQ").ok().and_then(|s| s.parse().ok()).unwrap_or(500);
    let dim: usize = 64;
    let m: usize = 8; // subspaces → sub_dim = 8
    let k_pq: usize = 256;
    let k1 = 16;
    let k2 = 16; // 16*16 = 256 codes per subspace
    let d1 = 4;
    let d2 = 2; // 4 * 2 = 8 = sub_dim ✓
    let topk = 10;

    println!("ruvector-kpq bench  n={} nq={} dim={} m={} K={} (K1xK2 = {}x{})", n, nq, dim, m, k_pq, k1, k2);
    let base = gen_gaussian(n, dim, 1);
    let queries = gen_gaussian(nq, dim, 2);

    // Ground truth from flat.
    let mut flat_truth = Flat::new(dim);
    flat_truth.add(&base);
    let truth: Vec<Vec<u32>> = (0..nq)
        .map(|i| flat_truth.search(&queries[i * dim..(i + 1) * dim], topk))
        .collect();

    // Backends.
    let flat: Box<dyn VectorQuantizer> = Box::new(Flat::new(dim));
    let pq = PqM::train(dim, m, k_pq, &base[..(n.min(5000)) * dim], 12, 42);
    let kpq = KpqM::train(dim, m, k1, k2, d1, d2, &base[..(n.min(5000)) * dim], 12, 8, 42);

    bench_backend("flat-f32", flat, &base, &queries, dim, &truth, topk);
    bench_backend("pq-256", Box::new(pq), &base, &queries, dim, &truth, topk);
    bench_backend("kpq-16x16", Box::new(kpq), &base, &queries, dim, &truth, topk);

    // A smaller KPQ: K=64 (K1=8, K2=8) — more aggressive compression.
    let kpq_small = KpqM::train(dim, m, 8, 8, d1, d2, &base[..(n.min(5000)) * dim], 12, 8, 42);
    bench_backend("kpq-8x8", Box::new(kpq_small), &base, &queries, dim, &truth, topk);
}
