//! End-to-end demo: train three PQ variants on anisotropic Gaussian data,
//! measure encode time, reconstruction MSE and recall@10 for each.

use std::time::Instant;

use ruvector_d4_lattice_pq::codebook::{KMeansPq, LatticeD4, ScalarZ4, SubQuantizer};
use ruvector_d4_lattice_pq::dataset::{brute_force_topk, recall_at_k, synthetic_gaussian};
use ruvector_d4_lattice_pq::pq::{ProductQuantizer, PqStats};

const D: usize = 128;
const N_TRAIN: usize = 50_000;
const N_BASE: usize = 10_000;
const N_QUERY: usize = 256;
const K: usize = 10;

fn bench<Q: SubQuantizer + Default>(
    label: &'static str,
    train: &[f32],
    base: &[f32],
    queries: &[f32],
    gts: &[Vec<u32>],
) -> PqStats {
    let mut pq: ProductQuantizer<Q> = ProductQuantizer::new(D);
    pq.fit(train);
    let encode_start = Instant::now();
    let codes = pq.encode_batch(base);
    let encode_elapsed = encode_start.elapsed();

    // Encoding time per vector.
    let encode_ns_per_vec =
        (encode_elapsed.as_nanos() as f64) / (base.len() / D) as f64;

    // Reconstruction MSE.
    let mut mse_sum = 0f64;
    let m = pq.m;
    for i in 0..(base.len() / D) {
        let recon = pq.decode(&codes[i * m..(i + 1) * m]);
        let off = i * D;
        for j in 0..D {
            let e = (base[off + j] - recon[j]) as f64;
            mse_sum += e * e;
        }
    }
    let mse_per_vec = mse_sum / (base.len() / D) as f64;

    // Recall@K via asymmetric ADC against the uncompressed queries.
    let mut recall_sum = 0f32;
    for (qi, gt) in gts.iter().enumerate() {
        let lut = pq.build_lut(&queries[qi * D..(qi + 1) * D]);
        let top = pq.search_adc(&codes, &lut, K);
        let retrieved: Vec<u32> = top.into_iter().map(|(i, _)| i).collect();
        recall_sum += recall_at_k(gt, &retrieved);
    }
    let recall = (recall_sum / gts.len() as f32) as f64;

    PqStats {
        encoder: label,
        encode_ns_per_vec,
        mse_per_vec,
        recall_at_k: recall,
        codes_per_vec: m,
        bytes_per_vec: m,
    }
}

fn main() {
    println!("D4 Lattice Product Quantization — demo\n");
    println!(
        "d={}, m={}, n_train={}, n_base={}, n_query={}, k={}\n",
        D,
        D / 4,
        N_TRAIN,
        N_BASE,
        N_QUERY,
        K
    );

    for (pattern, aniso) in [("isotropic", 0.0f32), ("mild-aniso", 0.3), ("strong-aniso", 0.8)]
    {
        println!("========== Variance pattern: {} (aniso={}) ==========", pattern, aniso);
        let train = synthetic_gaussian(N_TRAIN, D, aniso, 0xC0FFEE);
        let base = synthetic_gaussian(N_BASE, D, aniso, 0xBEEF);
        let queries = synthetic_gaussian(N_QUERY, D, aniso, 0xFACE);

        // Ground truth brute force.
        let gts: Vec<Vec<u32>> = (0..N_QUERY)
            .map(|qi| brute_force_topk(&queries[qi * D..(qi + 1) * D], &base, D, K))
            .collect();

        let a = bench::<ScalarZ4>("ScalarZ4 (cubic)", &train, &base, &queries, &gts);
        let b = bench::<LatticeD4>("LatticeD4 (Conway-Sloane)", &train, &base, &queries, &gts);
        let c = bench::<KMeansPq>("KMeansPq (Lloyd k=256)", &train, &base, &queries, &gts);

        for s in [&a, &b, &c] {
            println!(
                "  {:<32} encode={:>8.1} ns/vec  mse={:>8.4}  recall@{}={:.3}  bytes={}",
                s.encoder, s.encode_ns_per_vec, s.mse_per_vec, K, s.recall_at_k, s.bytes_per_vec
            );
        }
        println!();
    }
}
