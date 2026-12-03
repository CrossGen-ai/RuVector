//! Lightweight benchmark binary (no criterion dep): report encode / scan ns/dim.

use std::time::Instant;

use rand::prelude::*;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use ruvector_tcq::{BinarySq, TcqCodec};

fn make(n: usize, d: usize, seed: u64) -> Vec<Vec<f32>> {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    (0..n).map(|_| {
        (0..d).map(|_| {
            let u1: f64 = rng.gen_range(1e-12..1.0);
            let u2: f64 = rng.gen_range(0.0..1.0);
            ((-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()) as f32
        }).collect()
    }).collect()
}

fn main() {
    for &d in &[128usize, 256, 512, 1024] {
        let n = 2000;
        let data = make(n, d, 7);
        let flat: Vec<f32> = data.iter().flatten().copied().collect();
        let tcq = TcqCodec::fit(&data[..400].to_vec());
        let bsq = BinarySq::fit(&flat);

        // Encode timing.
        let t0 = Instant::now();
        let tcq_codes: Vec<_> = data.iter().map(|v| tcq.encode(v)).collect();
        let tcq_enc = t0.elapsed().as_nanos() as f64;

        let t0 = Instant::now();
        let bsq_codes: Vec<Vec<u8>> = data.iter()
            .map(|v| v.iter().map(|&x| bsq.encode(x)).collect()).collect();
        let bsq_enc = t0.elapsed().as_nanos() as f64;

        let q = &data[0];

        // Scan all n with TCQ.
        let t0 = Instant::now();
        let mut acc = 0.0f32;
        for c in &tcq_codes {
            acc += tcq.dot_with_query(c, q);
        }
        let tcq_scan = t0.elapsed().as_nanos() as f64;

        // Scan all n with binary SQ.
        let t0 = Instant::now();
        let mut acc2 = 0.0f32;
        for code in &bsq_codes {
            let mut s = 0.0f32;
            for (i, &b) in code.iter().enumerate() {
                s += q[i] * bsq.decode(b);
            }
            acc2 += s;
        }
        let bsq_scan = t0.elapsed().as_nanos() as f64;

        std::hint::black_box(acc);
        std::hint::black_box(acc2);

        println!(
            "D={d:4}  N={n}  tcq_enc={:.1} ns/dim  bsq_enc={:.1} ns/dim  tcq_scan={:.1} ns/dim  bsq_scan={:.1} ns/dim",
            tcq_enc / (n * d) as f64,
            bsq_enc / (n * d) as f64,
            tcq_scan / (n * d) as f64,
            bsq_scan / (n * d) as f64,
        );
    }
}
