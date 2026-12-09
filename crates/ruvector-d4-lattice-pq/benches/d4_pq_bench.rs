//! Minimal custom bench harness — no criterion dep. Runs each sub-quantizer
//! many times and prints nanoseconds per full-vector encode.

use std::time::Instant;

use ruvector_d4_lattice_pq::codebook::{KMeansPq, LatticeD4, ScalarZ4, SubQuantizer};
use ruvector_d4_lattice_pq::dataset::synthetic_gaussian;
use ruvector_d4_lattice_pq::pq::ProductQuantizer;

const D: usize = 128;
const N_TRAIN: usize = 20_000;
const N_BASE: usize = 50_000;
const REPS: usize = 3;

fn run<Q: SubQuantizer + Default>(name: &str, train: &[f32], base: &[f32]) {
    let mut pq: ProductQuantizer<Q> = ProductQuantizer::new(D);
    pq.fit(train);
    let mut best = f64::INFINITY;
    for _ in 0..REPS {
        let start = Instant::now();
        let _codes = pq.encode_batch(base);
        let e = start.elapsed();
        let ns = (e.as_nanos() as f64) / (base.len() / D) as f64;
        if ns < best {
            best = ns;
        }
    }
    println!("{:<30} {:>9.1} ns/vec", name, best);
}

fn main() {
    let train = synthetic_gaussian(N_TRAIN, D, 0.3, 0xC0FFEE);
    let base = synthetic_gaussian(N_BASE, D, 0.3, 0xBEEF);
    println!("Encode time per {}-dim vector (best of {} runs, n={}):", D, REPS, N_BASE);
    run::<ScalarZ4>("ScalarZ4 (cubic)", &train, &base);
    run::<LatticeD4>("LatticeD4 (Conway-Sloane)", &train, &base);
    run::<KMeansPq>("KMeansPq (Lloyd k=256)", &train, &base);
}
