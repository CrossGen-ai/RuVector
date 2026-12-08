//! Standalone timing benchmark: rotation + PQ encode throughput at several dims.

use std::time::Instant;

use ruvector_butterfly_rotation_pq::{
    dataset::synthetic_anisotropic, Butterfly, PqConfig, ProductQuantizer, RotationKind,
};

fn bench_rotation(dim: usize, n: usize, kind: RotationKind, label: &str) {
    let (data, _) = synthetic_anisotropic(n, 0, dim, 1);
    let rot = Butterfly::new(dim, kind, 1);
    let t = Instant::now();
    let _ = rot.apply_batch(&data, n);
    let dt = t.elapsed();
    let per = dt.as_nanos() as f64 / n as f64;
    println!(
        "  rotation[{:<10}] dim={:<5} n={:<6} total={:>10?}   per-vec={:>8.1} ns   flops/vec={}",
        label, dim, n, dt, per, rot.flops_per_vec()
    );
}

fn bench_pq_encode(dim: usize, n: usize, m: usize, kind: RotationKind, label: &str) {
    let (train, _) = synthetic_anisotropic(2000, 0, dim, 5);
    let (data, _) = synthetic_anisotropic(n, 0, dim, 6);
    let rot = Butterfly::new(dim, kind, 1);
    let cfg = PqConfig { dim, m, k: 256, iters: 10, seed: 2 };
    let pq = ProductQuantizer::train(&train, 2000, cfg, rot);
    let t = Instant::now();
    let _ = pq.encode_batch(&data, n);
    let dt = t.elapsed();
    let per = dt.as_nanos() as f64 / n as f64;
    println!(
        "  pq-encode[{:<10}] dim={:<5} m={:<3} n={:<6} total={:>10?}   per-vec={:>8.1} ns",
        label, dim, m, n, dt, per
    );
}

fn main() {
    println!("=== butterfly-rotation-pq timing benchmarks ===\n");
    println!("Rotation throughput (apply only):");
    for &dim in &[64usize, 128, 256, 512, 1024] {
        bench_rotation(dim, 5000, RotationKind::Identity, "identity");
        bench_rotation(dim, 5000, RotationKind::Hadamard, "hadamard");
        bench_rotation(dim, 5000, RotationKind::Butterfly, "butterfly");
    }
    println!("\nPQ encode throughput (rotation + k-means-NN assignment):");
    for &(dim, m) in &[(128usize, 16), (256, 32), (512, 64)] {
        bench_pq_encode(dim, 2000, m, RotationKind::Identity, "identity");
        bench_pq_encode(dim, 2000, m, RotationKind::Hadamard, "hadamard");
        bench_pq_encode(dim, 2000, m, RotationKind::Butterfly, "butterfly");
    }
}
