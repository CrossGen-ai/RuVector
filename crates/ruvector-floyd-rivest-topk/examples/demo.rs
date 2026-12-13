//! Minimal correctness demo.
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use ruvector_floyd_rivest_topk::{
    brute_force_topk, BinaryHeapTopK, Candidate, FloydRivestTopK, QuickselectTopK, TopK,
};

fn main() {
    let n = 10_000;
    let k = 10;
    let mut rng = ChaCha8Rng::seed_from_u64(42);
    let items: Vec<Candidate> = (0..n)
        .map(|i| Candidate::new(rng.gen::<f32>(), i as u32))
        .collect();

    let truth = brute_force_topk(&items, k);

    let mut heap = BinaryHeapTopK;
    let a = heap.select(&mut items.clone(), k);

    let mut qs = QuickselectTopK;
    let b = qs.select(&mut items.clone(), k);

    let mut fr = FloydRivestTopK::default();
    let c = fr.select(&mut items.clone(), k);

    println!("brute-force top-{}:", k);
    for c in &truth {
        println!("  score={:.6}  id={}", c.score, c.id);
    }
    println!("binary-heap identical scores:   {}", scores_match(&truth, &a));
    println!("quickselect identical scores:   {}", scores_match(&truth, &b));
    println!("floyd-rivest identical scores:  {}", scores_match(&truth, &c));
}

fn scores_match(a: &[Candidate], b: &[Candidate]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    a.iter()
        .zip(b.iter())
        .all(|(x, y)| (x.score - y.score).abs() < 1e-7)
}
