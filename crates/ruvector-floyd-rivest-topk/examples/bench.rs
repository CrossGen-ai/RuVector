//! Real-numbers benchmark.  Builds synthetic rerank shortlists of various
//! sizes, runs each top-K selector multiple times, reports wall-clock
//! time.  No criterion, no mocks — honest std::time::Instant numbers.

use std::hint::black_box;
use std::time::Instant;

use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use ruvector_floyd_rivest_topk::{
    BinaryHeapTopK, Candidate, FloydRivestTopK, QuickselectTopK, TopK,
};

fn build_shortlist(n: usize, seed: u64) -> Vec<Candidate> {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    (0..n)
        .map(|i| Candidate::new(rng.gen::<f32>(), i as u32))
        .collect()
}

fn time_selector<S: TopK>(
    mut sel: S,
    base: &[Candidate],
    k: usize,
    reps: usize,
) -> (f64, f64) {
    // Warm-up pass.
    let mut buf = base.to_vec();
    let _ = black_box(sel.select(&mut buf, k));

    let mut total_ns: u128 = 0;
    for r in 0..reps {
        let mut buf = base.to_vec();
        let start = Instant::now();
        let out = sel.select(&mut buf, k);
        let elapsed = start.elapsed().as_nanos();
        total_ns += elapsed;
        black_box(out);
        black_box(r);
    }
    let mean_us = (total_ns as f64) / (reps as f64) / 1_000.0;
    let per_item_ns = (total_ns as f64) / (reps as f64) / (base.len() as f64);
    (mean_us, per_item_ns)
}

fn run_case(n: usize, k: usize, reps: usize) {
    let base = build_shortlist(n, 0xC0FFEE_0u64 + n as u64);

    let (us_h, ppi_h) = time_selector(BinaryHeapTopK, &base, k, reps);
    let (us_q, ppi_q) = time_selector(QuickselectTopK, &base, k, reps);
    let (us_f, ppi_f) =
        time_selector(FloydRivestTopK::default(), &base, k, reps);

    let base_h = us_h;
    let speedup = |us: f64| base_h / us;

    println!(
        "n={:>8}  k={:>5}  reps={:>4}   \
         heap={:>9.2}us ({:>5.2}ns/el)   \
         qs={:>9.2}us ({:>5.2}ns/el, {:>4.2}x)   \
         fr={:>9.2}us ({:>5.2}ns/el, {:>4.2}x)",
        n,
        k,
        reps,
        us_h,
        ppi_h,
        us_q,
        ppi_q,
        speedup(us_q),
        us_f,
        ppi_f,
        speedup(us_f),
    );
}

fn main() {
    println!("ruvector-floyd-rivest-topk :: real benchmarks");
    println!(
        "candidate = (f32 score, u32 id)   size = 8 B   release build with LTO=thin"
    );
    println!("timings: wall-clock std::time::Instant, mean of `reps` runs");
    println!();

    // Shortlist sizes and k's that correspond to real ANN rerank budgets.
    let cases: &[(usize, usize, usize)] = &[
        // (n, k, reps)
        (1_000, 10, 2_000),
        (1_000, 100, 2_000),
        (10_000, 10, 500),
        (10_000, 100, 500),
        (10_000, 1_000, 500),
        (100_000, 10, 100),
        (100_000, 100, 100),
        (100_000, 1_000, 100),
        (1_000_000, 10, 20),
        (1_000_000, 100, 20),
        (1_000_000, 1_000, 20),
    ];

    for &(n, k, reps) in cases {
        run_case(n, k, reps);
    }
}
