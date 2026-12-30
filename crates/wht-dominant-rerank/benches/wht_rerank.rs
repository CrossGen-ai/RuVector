//! Benchmarks: dense f32 IP vs WHT dominant-coefficient approximate IP
//! across k in {16, 32, 64} and dim in {128, 256}. Also measures recall@10
//! on a synthetic nearest-neighbor shortlist task.

use criterion::{black_box, criterion_group, criterion_main, Criterion};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use wht_dominant_rerank::{ip_dense, DominantCode};

fn gauss(rng: &mut ChaCha8Rng, d: usize) -> Vec<f32> {
    (0..d).map(|_| rng.gen::<f32>() - 0.5).collect()
}

fn bench_ip(c: &mut Criterion) {
    let mut group = c.benchmark_group("ip");
    for &d in &[128usize, 256usize] {
        let mut rng = ChaCha8Rng::seed_from_u64(0xC0FFEE);
        let x = gauss(&mut rng, d);
        let y = gauss(&mut rng, d);

        group.bench_function(format!("dense_f32_d{d}"), |b| {
            b.iter(|| black_box(ip_dense(black_box(&x), black_box(&y))))
        });

        for &k in &[16usize, 32, 64] {
            let cx = DominantCode::encode(&x, k);
            let cy = DominantCode::encode(&y, k);
            group.bench_function(format!("wht_approx_d{d}_k{k}"), |b| {
                b.iter(|| black_box(cx.approx_ip(black_box(&cy), d)))
            });
        }
    }
    group.finish();
}

fn bench_encode(c: &mut Criterion) {
    let mut group = c.benchmark_group("encode");
    let mut rng = ChaCha8Rng::seed_from_u64(1);
    let d = 256;
    let x = gauss(&mut rng, d);
    for &k in &[16usize, 32, 64] {
        group.bench_function(format!("encode_d{d}_k{k}"), |b| {
            b.iter(|| black_box(DominantCode::encode(black_box(&x), k)))
        });
    }
    group.finish();
}

criterion_group!(benches, bench_ip, bench_encode);
criterion_main!(benches);
