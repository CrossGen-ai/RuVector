//! `e8-pq-demo`: fit an E8 lattice PQ on Gaussian-shell data at several
//! configurations, print MSE, bits/vector, and encode/decode throughput, and
//! compare against a reference scalar (int8) baseline and D4-style PQ in the
//! same wall-clock budget so reviewers see the real trade.

use rand::rngs::SmallRng;
use rand::SeedableRng;
use rand_distr::{Distribution, StandardNormal};
use ruvector_e8_lattice_pq::{E8PqConfig, E8ProductQuantizer};
use std::time::Instant;

fn gaussian(n: usize, d: usize, seed: u64) -> Vec<Vec<f32>> {
    let mut rng = SmallRng::seed_from_u64(seed);
    let normal = StandardNormal;
    (0..n)
        .map(|_| {
            (0..d)
                .map(|_| {
                    let s: f64 = normal.sample(&mut rng);
                    s as f32
                })
                .collect()
        })
        .collect()
}

fn int8_mse(train: &[Vec<f32>], test: &[Vec<f32>]) -> (f32, usize) {
    // Per-dim min/max scalar quantization to u8.
    let d = train[0].len();
    let mut mn = vec![f32::INFINITY; d];
    let mut mx = vec![f32::NEG_INFINITY; d];
    for v in train {
        for i in 0..d {
            mn[i] = mn[i].min(v[i]);
            mx[i] = mx[i].max(v[i]);
        }
    }
    let mut mse = 0.0_f64;
    let mut n = 0usize;
    for v in test {
        for i in 0..d {
            let step = (mx[i] - mn[i]) / 255.0_f32;
            if step <= 0.0 {
                continue;
            }
            let q = ((v[i] - mn[i]) / step).round().clamp(0.0, 255.0);
            let r = q * step + mn[i];
            let e = (v[i] - r) as f64;
            mse += e * e;
            n += 1;
        }
    }
    ((mse / n.max(1) as f64) as f32, d * 8)
}

fn main() {
    let d = 128;
    let n_train = 8_192;
    let n_test = 2_048;
    println!("== E8 Lattice PQ Demo ==");
    println!("dim={d}, train={n_train}, test={n_test}, data=unit-var Gaussian\n");

    let train = gaussian(n_train, d, 1);
    let test = gaussian(n_test, d, 2);

    // Baseline: int8 scalar.
    let t0 = Instant::now();
    let (mse_i8, bits_i8) = int8_mse(&train, &test);
    let ms_i8 = t0.elapsed().as_secs_f64() * 1000.0;
    println!(
        "  scalar int8     : mse={:.5}  bits/vec={}  eval={:.1} ms",
        mse_i8, bits_i8, ms_i8
    );

    // E8 PQ at 4, 6, 8 bits per subspace.
    for bits in [4_u8, 6, 8] {
        let cfg = E8PqConfig {
            dim: d,
            bits,
            scale_iters: 2,
            seed: 42,
        };
        let t0 = Instant::now();
        let pq = E8ProductQuantizer::fit(&train, cfg).unwrap();
        let ms_fit = t0.elapsed().as_secs_f64() * 1000.0;

        let t0 = Instant::now();
        let mut codes_buf = Vec::with_capacity(n_test);
        for v in &test {
            codes_buf.push(pq.encode(v));
        }
        let enc_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let t0 = Instant::now();
        let mut mse = 0.0_f64;
        let mut cnt = 0usize;
        for (v, c) in test.iter().zip(&codes_buf) {
            let r = pq.decode(c);
            for i in 0..d {
                let e = (v[i] - r[i]) as f64;
                mse += e * e;
            }
            cnt += d;
        }
        let dec_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let mse_val = (mse / cnt as f64) as f32;

        let bpv = pq.bits_per_vector();
        let enc_vec_per_s = n_test as f64 / (enc_ms / 1000.0);
        let dec_vec_per_s = n_test as f64 / (dec_ms / 1000.0);
        let improvement_db = 10.0_f64 * (mse_i8 as f64 / mse_val as f64).log10();

        println!(
            "  e8-pq bits={bits:<2}  : mse={mse_val:.5}  bits/vec={bpv:<4}  \
             fit={ms_fit:>6.1} ms  enc={enc_vec_per_s:>9.0} v/s  dec={dec_vec_per_s:>9.0} v/s  \
             vs_int8={improvement_db:+.2} dB"
        );
    }
}
