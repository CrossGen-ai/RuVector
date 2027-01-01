use criterion::{criterion_group, criterion_main, Criterion};
use rand::rngs::SmallRng;
use rand::SeedableRng;
use rand_distr::{Distribution, StandardNormal};
use ruvector_e8_lattice_pq::{e8_quantize, E8PqConfig, E8ProductQuantizer};

fn make_data(n: usize, d: usize, seed: u64) -> Vec<Vec<f32>> {
    let mut rng = SmallRng::seed_from_u64(seed);
    let normal = StandardNormal;
    (0..n)
        .map(|_| (0..d).map(|_| normal.sample(&mut rng) as f32).collect())
        .collect()
}

fn bench_lattice_round(c: &mut Criterion) {
    let v = make_data(1, 8, 1);
    let x: [f32; 8] = v[0].as_slice().try_into().unwrap();
    c.bench_function("e8_quantize_single", |b| {
        b.iter(|| {
            let (_, d) = e8_quantize(&x);
            criterion::black_box(d);
        })
    });
}

fn bench_encode_128_8bit(c: &mut Criterion) {
    let train = make_data(4096, 128, 1);
    let cfg = E8PqConfig {
        dim: 128,
        bits: 8,
        scale_iters: 2,
        seed: 3,
    };
    let pq = E8ProductQuantizer::fit(&train, cfg).unwrap();
    let query = make_data(1, 128, 99)[0].clone();
    c.bench_function("e8_encode_dim128_8bit", |b| {
        b.iter(|| {
            let c = pq.encode(&query);
            criterion::black_box(c);
        })
    });
}

fn bench_decode_128_8bit(c: &mut Criterion) {
    let train = make_data(4096, 128, 1);
    let cfg = E8PqConfig {
        dim: 128,
        bits: 8,
        scale_iters: 2,
        seed: 3,
    };
    let pq = E8ProductQuantizer::fit(&train, cfg).unwrap();
    let query = make_data(1, 128, 99)[0].clone();
    let codes = pq.encode(&query);
    c.bench_function("e8_decode_dim128_8bit", |b| {
        b.iter(|| {
            let r = pq.decode(&codes);
            criterion::black_box(r);
        })
    });
}

criterion_group!(
    benches,
    bench_lattice_round,
    bench_encode_128_8bit,
    bench_decode_128_8bit
);
criterion_main!(benches);
