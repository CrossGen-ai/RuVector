//! Real benchmark for DARR-PQ versus baseline IVF-PQ-ADC on synthetic clustered
//! data.  Computes exact top-10 ground truth via brute force, then measures
//! recall@10 and per-query latency for three backends sharing identical codes.
//!
//! Run:
//!   cargo run --release -p ruvector-darr-pq --example bench

use ruvector_darr_pq::darr;
use ruvector_darr_pq::ivf::IvfIndex;
use ruvector_darr_pq::pq::PqCodebook;
use ruvector_darr_pq::search::{
    AdcCore, BaselineAdc, DarrAdc, NormAugmentedAdc, SearchBackend, SearchResult,
};
use ruvector_darr_pq::sqr_l2;
use std::time::Instant;

use rand::Rng;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

const DIM: usize = 128;
const N: usize = 50_000;
const N_QUERIES: usize = 500;
const N_COARSE: usize = 64;
const M_PQ: usize = 16; // 128 / 16 = 8 sub-dim
const K_RETURN: usize = 10;
const NPROBE: usize = 8;

fn main() {
    println!("DARR-PQ benchmark");
    println!("dim={DIM} N={N} queries={N_QUERIES} coarse={N_COARSE} m_pq={M_PQ} k={K_RETURN} nprobe={NPROBE}");

    // Synthetic clustered data: 40 anisotropic Gaussian blobs.
    let seed = 0xDA22u64;
    let (vectors, queries) = make_data(seed);
    let t_gt = Instant::now();
    let ground_truth = brute_force_topk(&vectors, &queries, K_RETURN);
    println!("brute-force GT built in {:.2?}", t_gt.elapsed());

    // Train IVF + PQ.
    let t_ivf = Instant::now();
    let (ivf, residuals) = IvfIndex::train_and_assign(&vectors, DIM, N_COARSE, 10, seed);
    println!(
        "IVF k-means trained: {:.2?}; posting sizes avg {}",
        t_ivf.elapsed(),
        N / N_COARSE
    );
    let t_pq = Instant::now();
    // Use a subsample of residuals for PQ training to keep it quick.
    let sample_n = (N / 4).min(20_000);
    let mut rng = ChaCha8Rng::seed_from_u64(seed ^ 0xA5);
    let mut sample = Vec::with_capacity(sample_n * DIM);
    for _ in 0..sample_n {
        let i = rng.gen_range(0..N);
        sample.extend_from_slice(&residuals[i * DIM..(i + 1) * DIM]);
    }
    let pq = PqCodebook::train(&sample, DIM, M_PQ, 8, seed ^ 0xB7);
    println!("PQ codebook trained: {:.2?}", t_pq.elapsed());
    let t_enc = Instant::now();
    let codes = pq.encode(&residuals);
    println!("encode {} residuals: {:.2?}", N, t_enc.elapsed());

    // DARR + norm sidecars.
    let t_darr = Instant::now();
    let (darr_postings, stats) = darr::build(&residuals, DIM, &ivf.postings, 8, seed ^ 0xC9);
    println!(
        "DARR build (power iter): {:.2?}; avg projection range {:.3}",
        t_darr.elapsed(),
        stats.avg_projection_range
    );
    let t_norm = Instant::now();
    let norm_postings = darr::build_residual_norms(&residuals, DIM, &ivf.postings);
    println!("norm sidecar build: {:.2?}", t_norm.elapsed());

    // Report sizes.
    let pq_bytes = codes.codes.len();
    let darr_byte_total: usize = darr_postings.iter().map(|p| p.quant.len()).sum::<usize>()
        + darr_postings.iter().map(|p| p.v.len() * 4).sum::<usize>();
    let norm_byte_total: usize = norm_postings.iter().map(|p| p.quant.len()).sum();
    println!("\n--- memory (vectors only, excluding coarse centroids & codebooks) ---");
    println!(
        "  baseline:          {:>10} bytes = {:.3} MiB",
        pq_bytes,
        pq_bytes as f64 / (1 << 20) as f64
    );
    println!(
        "  norm-augmented:    {:>10} bytes = {:.3} MiB (+{:.2}%)",
        pq_bytes + norm_byte_total,
        (pq_bytes + norm_byte_total) as f64 / (1 << 20) as f64,
        norm_byte_total as f64 / pq_bytes as f64 * 100.0
    );
    println!(
        "  darr-adc:          {:>10} bytes = {:.3} MiB (+{:.2}%)",
        pq_bytes + darr_byte_total,
        (pq_bytes + darr_byte_total) as f64 / (1 << 20) as f64,
        darr_byte_total as f64 / pq_bytes as f64 * 100.0
    );

    // Wire backends.
    let core = || AdcCore {
        ivf: &ivf,
        pq: &pq,
        codes: &codes,
    };
    let baseline = BaselineAdc { core: core() };
    let norm_backend = NormAugmentedAdc::build(core(), &norm_postings, 1.0);
    let darr_backend = DarrAdc {
        core: core(),
        darr: &darr_postings,
    };

    // Evaluate.
    let backends: Vec<&dyn SearchBackend> = vec![&baseline, &norm_backend, &darr_backend];
    println!("\n--- recall@{K_RETURN} and latency (nprobe={NPROBE}) ---");
    for be in backends {
        evaluate(be, &queries, &ground_truth);
    }

    // nprobe sweep for DARR vs baseline (headline table).
    println!("\n--- nprobe sweep: recall@{K_RETURN} ---");
    println!("  nprobe |  baseline  |  norm-aug  |   darr    ");
    println!("  -------+------------+------------+-----------");
    for nprobe in [2usize, 4, 8, 16, 32] {
        let r_b = recall_only(&baseline, &queries, &ground_truth, nprobe);
        let r_n = recall_only(&norm_backend, &queries, &ground_truth, nprobe);
        let r_d = recall_only(&darr_backend, &queries, &ground_truth, nprobe);
        println!(
            "    {:>3}  |   {:>6.3}   |   {:>6.3}   |   {:>6.3}",
            nprobe, r_b, r_n, r_d
        );
    }
}

fn evaluate(be: &dyn SearchBackend, queries: &[f32], gt: &[Vec<u32>]) {
    let t = Instant::now();
    let mut hits = 0usize;
    let mut total = 0usize;
    let mut all: Vec<Vec<SearchResult>> = Vec::with_capacity(queries.len() / DIM);
    for qi in 0..queries.len() / DIM {
        let q = &queries[qi * DIM..(qi + 1) * DIM];
        all.push(be.search(q, K_RETURN, NPROBE));
    }
    let elapsed = t.elapsed();
    for qi in 0..all.len() {
        let got: std::collections::HashSet<u32> = all[qi].iter().map(|r| r.id).collect();
        for &g in &gt[qi] {
            if got.contains(&g) {
                hits += 1;
            }
            total += 1;
        }
    }
    let recall = hits as f64 / total as f64;
    let per_q_us = elapsed.as_secs_f64() * 1e6 / (queries.len() / DIM) as f64;
    println!(
        "  {:<20} recall@{} = {:.4}   latency = {:.1} us/query   overhead = {} B/vec",
        be.name(),
        K_RETURN,
        recall,
        per_q_us,
        be.overhead_bytes_per_vec()
    );
}

fn recall_only(be: &dyn SearchBackend, queries: &[f32], gt: &[Vec<u32>], nprobe: usize) -> f64 {
    let mut hits = 0usize;
    let mut total = 0usize;
    for qi in 0..queries.len() / DIM {
        let q = &queries[qi * DIM..(qi + 1) * DIM];
        let got: std::collections::HashSet<u32> =
            be.search(q, K_RETURN, nprobe).into_iter().map(|r| r.id).collect();
        for &g in &gt[qi] {
            if got.contains(&g) {
                hits += 1;
            }
            total += 1;
        }
    }
    hits as f64 / total as f64
}

fn make_data(seed: u64) -> (Vec<f32>, Vec<f32>) {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let n_blobs = 40usize;
    let mut blob_centers = vec![0.0f32; n_blobs * DIM];
    for i in 0..n_blobs * DIM {
        blob_centers[i] = (rng.gen::<f32>() - 0.5) * 20.0;
    }
    // Each blob has a dominant axis (one of the coordinate directions scaled up).
    let mut blob_axis = vec![0.0f32; n_blobs * DIM];
    for b in 0..n_blobs {
        let j = rng.gen_range(0..DIM);
        blob_axis[b * DIM + j] = 1.0;
    }
    let mut vectors = vec![0.0f32; N * DIM];
    for i in 0..N {
        let b = rng.gen_range(0..n_blobs);
        let t = rng.gen::<f32>() * 4.0 - 2.0; // heavy along dominant axis
        for j in 0..DIM {
            let noise = (rng.gen::<f32>() - 0.5) * 0.5;
            vectors[i * DIM + j] =
                blob_centers[b * DIM + j] + t * blob_axis[b * DIM + j] + noise;
        }
    }
    // Queries: sample near blob centers with the same anisotropy.
    let mut queries = vec![0.0f32; N_QUERIES * DIM];
    for i in 0..N_QUERIES {
        let b = rng.gen_range(0..n_blobs);
        let t = rng.gen::<f32>() * 4.0 - 2.0;
        for j in 0..DIM {
            let noise = (rng.gen::<f32>() - 0.5) * 0.5;
            queries[i * DIM + j] =
                blob_centers[b * DIM + j] + t * blob_axis[b * DIM + j] + noise;
        }
    }
    (vectors, queries)
}

fn brute_force_topk(vectors: &[f32], queries: &[f32], k: usize) -> Vec<Vec<u32>> {
    let nq = queries.len() / DIM;
    let n = vectors.len() / DIM;
    let mut out: Vec<Vec<u32>> = Vec::with_capacity(nq);
    for qi in 0..nq {
        let q = &queries[qi * DIM..(qi + 1) * DIM];
        let mut heap: Vec<(f32, u32)> = Vec::with_capacity(k);
        for i in 0..n {
            let v = &vectors[i * DIM..(i + 1) * DIM];
            let d = sqr_l2(q, v);
            if heap.len() < k {
                heap.push((d, i as u32));
                if heap.len() == k {
                    heap.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
                }
            } else if d < heap[k - 1].0 {
                heap[k - 1] = (d, i as u32);
                heap.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
            }
        }
        out.push(heap.into_iter().map(|p| p.1).collect());
    }
    out
}
