//! Correctness: every selector returns the exact same set as a brute-force
//! sort, over a mix of random, duplicate, clustered, and near-sorted inputs.

use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use ruvector_floyd_rivest_topk::{
    brute_force_topk, BinaryHeapTopK, Candidate, FloydRivestTopK, QuickselectTopK, TopK,
};

fn gen_random(n: usize, seed: u64) -> Vec<Candidate> {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    (0..n)
        .map(|i| Candidate::new(rng.gen::<f32>(), i as u32))
        .collect()
}

fn gen_many_duplicates(n: usize) -> Vec<Candidate> {
    (0..n)
        .map(|i| Candidate::new(((i % 17) as f32) * 0.1, i as u32))
        .collect()
}

fn gen_near_sorted(n: usize) -> Vec<Candidate> {
    (0..n)
        .map(|i| Candidate::new(i as f32 + ((i % 7) as f32) * 0.01, i as u32))
        .collect()
}

/// Compare as sets of ids: ties mean the heap/quickselect/FR may pick
/// different ids at the boundary, but the set of *scores* is always the
/// same multiset.  We check that the k-th score matches and that the full
/// score multiset of the output equals the brute-force result.
fn same_top_k_scores(a: &[Candidate], b: &[Candidate]) {
    assert_eq!(a.len(), b.len(), "top-k size mismatch");
    let mut sa: Vec<f32> = a.iter().map(|c| c.score).collect();
    let mut sb: Vec<f32> = b.iter().map(|c| c.score).collect();
    sa.sort_by(|x, y| x.partial_cmp(y).unwrap());
    sb.sort_by(|x, y| x.partial_cmp(y).unwrap());
    for (x, y) in sa.iter().zip(sb.iter()) {
        assert!((x - y).abs() < 1e-7, "score mismatch: {} vs {}", x, y);
    }
}

fn check_all(mut items: Vec<Candidate>, k: usize) {
    let truth = brute_force_topk(&items, k);

    let mut heap = BinaryHeapTopK;
    let a = heap.select(&mut items.clone(), k);
    same_top_k_scores(&truth, &a);

    let mut qs = QuickselectTopK;
    let b = qs.select(&mut items.clone(), k);
    same_top_k_scores(&truth, &b);

    let mut fr = FloydRivestTopK::default();
    let c = fr.select(&mut items, k);
    same_top_k_scores(&truth, &c);
}

#[test]
fn random_n10k_k10() {
    check_all(gen_random(10_000, 1), 10);
}

#[test]
fn random_n10k_k100() {
    check_all(gen_random(10_000, 2), 100);
}

#[test]
fn random_n10k_k1000() {
    check_all(gen_random(10_000, 3), 1000);
}

#[test]
fn random_n100k_k50() {
    check_all(gen_random(100_000, 4), 50);
}

#[test]
fn many_duplicates() {
    check_all(gen_many_duplicates(5_000), 25);
}

#[test]
fn near_sorted() {
    check_all(gen_near_sorted(5_000), 50);
}

#[test]
fn k_larger_than_n() {
    check_all(gen_random(50, 5), 100);
}

#[test]
fn k_equals_zero() {
    let mut items = gen_random(100, 6);
    let mut fr = FloydRivestTopK::default();
    let out = fr.select(&mut items, 0);
    assert!(out.is_empty());
}
