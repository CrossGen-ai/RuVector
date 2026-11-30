//! End-to-end mixed-width ADC bench.
//!
//! Compares four configurations at matching M (and therefore roughly matched
//! byte budgets): PQ4-uniform, PQ8-uniform, PQ16-uniform, and MixedWidth. Each
//! configuration trains on the same synthetic dataset, encodes the same
//! database, and runs the same query set.

use rand::rngs::StdRng;
use rand::SeedableRng;
use ruvector_mixed_width_adc_lanes::bench_data::{brute_top_k, synth};
use ruvector_mixed_width_adc_lanes::mixed::MixedWidthPq;
use ruvector_mixed_width_adc_lanes::{recall_at_k, LaneWidth, Mode, QuantizedIndex};
use std::time::Instant;

struct Variant {
    name: &'static str,
    index: MixedWidthPq,
}

fn main() {
    let d = 128;
    let m = 16; // dsub = 8
    let n_train = 5_000;
    let n_db = 20_000;
    let n_q = 200;
    let k = 10;

    println!("ruvector-mixed-width-adc-lanes bench");
    println!(
        "D={}, M={}, dsub={}, N_db={}, N_train={}, N_q={}, k={}",
        d,
        m,
        d / m,
        n_db,
        n_train,
        n_q,
        k
    );
    let t0 = Instant::now();
    let ds = synth(d, 16, n_train, n_db, n_q, 0xC0FFEE);
    println!("dataset built in {:.2?}", t0.elapsed());

    // Ground truth.
    let t_gt = Instant::now();
    let gt: Vec<Vec<u32>> = ds
        .queries
        .iter()
        .map(|q| brute_top_k(&ds.db, q, k))
        .collect();
    println!("ground-truth brute force done in {:.2?}", t_gt.elapsed());

    let mut variants: Vec<Variant> = vec![
        Variant {
            name: "PQ4-uniform ",
            index: MixedWidthPq::uniform(d, m, LaneWidth::B4, Mode::Pq4Uniform),
        },
        Variant {
            name: "PQ8-uniform ",
            index: MixedWidthPq::uniform(d, m, LaneWidth::B8, Mode::Pq8Uniform),
        },
        Variant {
            name: "Mixed-8avg  ",
            // p16=0.125 promotes 2 lanes → +16 bits; p4=0.25 demotes 4 lanes → -16 bits;
            // mean width stays at 8 bits — a byte-for-byte swap vs. PQ8.
            index: MixedWidthPq::mixed(d, m, 0.125, 0.25),
        },
        Variant {
            name: "Mixed-9avg  ",
            index: MixedWidthPq::mixed(d, m, 0.25, 0.25),
        },
    ];

    // PQ16-uniform is included conditionally — the 65 536-entry books are
    // painfully slow on this dataset size but still useful to measure. The
    // training time blows up, so we use fewer iterations inside the lib.
    variants.push(Variant {
        name: "PQ16-uniform",
        index: MixedWidthPq::uniform(d, m, LaneWidth::B16, Mode::Pq16Uniform),
    });

    println!(
        "\n{:<13} | bytes/vec | avg bits | train(ms) | encode(ms) | query(µs/q) | recall@10",
        "variant"
    );
    println!("{}", "-".repeat(90));

    for v in variants.iter_mut() {
        let mut rng = StdRng::seed_from_u64(1234);
        let t_train = Instant::now();
        v.index.train(&ds.train, &mut rng);
        let train_ms = t_train.elapsed().as_secs_f64() * 1e3;

        let t_enc = Instant::now();
        let db = v.index.encode(&ds.db);
        let enc_ms = t_enc.elapsed().as_secs_f64() * 1e3;

        // Warmup
        let _ = v.index.search(&ds.queries[0], &db, k);

        let t_q = Instant::now();
        let mut recall_sum = 0.0f32;
        for (qi, q) in ds.queries.iter().enumerate() {
            let out = v.index.search(q, &db, k);
            let approx: Vec<u32> = out.iter().map(|(id, _)| *id).collect();
            recall_sum += recall_at_k(&gt[qi], &approx, k);
        }
        let elapsed = t_q.elapsed().as_secs_f64();
        let us_per_q = elapsed / ds.queries.len() as f64 * 1e6;

        let avg_bits = v.index.layout.average_bits();
        let bytes = v.index.bytes_per_vector();
        let recall = recall_sum / ds.queries.len() as f32;

        println!(
            "{} | {:>9} | {:>8.2} | {:>9.1} | {:>10.1} | {:>11.1} | {:>8.3}",
            v.name, bytes, avg_bits, train_ms, enc_ms, us_per_q, recall,
        );
    }

    // Report the actual lane histogram for MixedWidth for the writeup.
    let mut rng = StdRng::seed_from_u64(99);
    let mut mix = MixedWidthPq::mixed(d, m, 0.25, 0.25);
    mix.train(&ds.train, &mut rng);
    let mut c4 = 0usize;
    let mut c8 = 0usize;
    let mut c16 = 0usize;
    for &w in &mix.layout.widths {
        match w {
            LaneWidth::B4 => c4 += 1,
            LaneWidth::B8 => c8 += 1,
            LaneWidth::B16 => c16 += 1,
        }
    }
    println!(
        "\nMixedWidth lane histogram: {}× B4, {}× B8, {}× B16 (avg = {:.2} bits)",
        c4,
        c8,
        c16,
        mix.layout.average_bits()
    );
}
