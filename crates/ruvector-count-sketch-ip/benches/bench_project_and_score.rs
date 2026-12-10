use criterion::{criterion_group, criterion_main, Criterion, BenchmarkId, black_box};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha12Rng;
use ruvector_count_sketch_ip::*;

fn gen(n: usize, d: usize, seed: u64) -> Vec<f32> {
    let mut rng = ChaCha12Rng::seed_from_u64(seed);
    (0..n * d).map(|_| rng.gen::<f32>() * 2.0 - 1.0).collect()
}

fn bench_project(c: &mut Criterion) {
    let d = 256;
    let x = gen(1, d, 1);
    let mut group = c.benchmark_group("project_single");
    for &m in &[64usize, 128, 256] {
        let cs = CountSketch::new(d, m, 7);
        let sr = SparseRademacher::new(d, m, 8);
        let gj = GaussianJL::new(d, m, 9);
        let mut out = vec![0.0f32; m];
        group.bench_with_input(BenchmarkId::new("count_sketch", m), &m, |b, _| {
            b.iter(|| { cs.project(black_box(&x), black_box(&mut out)); });
        });
        group.bench_with_input(BenchmarkId::new("sparse_rademacher", m), &m, |b, _| {
            b.iter(|| { sr.project(black_box(&x), black_box(&mut out)); });
        });
        group.bench_with_input(BenchmarkId::new("gaussian_jl", m), &m, |b, _| {
            b.iter(|| { gj.project(black_box(&x), black_box(&mut out)); });
        });
    }
    group.finish();
}

fn bench_scan(c: &mut Criterion) {
    let d = 256;
    let n = 10_000;
    let db = gen(n, d, 42);
    let q = gen(1, d, 43);
    let mut group = c.benchmark_group("scan_shortlist");
    for &m in &[64usize, 128, 256] {
        let cs = CountSketch::new(d, m, 7);
        let table = build_table(&cs, &db, n);
        let mut qs = vec![0.0f32; m];
        cs.project(&q, &mut qs);
        group.bench_with_input(BenchmarkId::new("count_sketch_topk100", m), &m, |b, _| {
            b.iter(|| {
                let r = topk_approx(black_box(&table), m, black_box(&qs), 100);
                black_box(r);
            });
        });
    }
    // Exact scan baseline.
    group.bench_function("exact_topk100", |b| {
        b.iter(|| {
            let r = topk_exact(black_box(&db), d, black_box(&q), 100);
            black_box(r);
        });
    });
    group.finish();
}

criterion_group!(benches, bench_project, bench_scan);
criterion_main!(benches);
