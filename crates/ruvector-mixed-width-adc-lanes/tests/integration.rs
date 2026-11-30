use rand::rngs::StdRng;
use rand::SeedableRng;
use ruvector_mixed_width_adc_lanes::bench_data::{brute_top_k, synth};
use ruvector_mixed_width_adc_lanes::mixed::MixedWidthPq;
use ruvector_mixed_width_adc_lanes::{recall_at_k, LaneWidth, Mode, QuantizedIndex};

fn mean_recall(index: &mut MixedWidthPq, d: usize, k: usize) -> f32 {
    let ds = synth(d, 8, 2_000, 4_000, 60, 0xA5F00D);
    let mut rng = StdRng::seed_from_u64(7);
    index.train(&ds.train, &mut rng);
    let db = index.encode(&ds.db);
    let mut sum = 0.0;
    for q in &ds.queries {
        let gt = brute_top_k(&ds.db, q, k);
        let out = index.search(q, &db, k);
        let approx: Vec<u32> = out.iter().map(|(id, _)| *id).collect();
        sum += recall_at_k(&gt, &approx, k);
    }
    sum / ds.queries.len() as f32
}

#[test]
fn pq8_baseline_hits_reasonable_recall() {
    let d = 64;
    let mut idx = MixedWidthPq::uniform(d, 8, LaneWidth::B8, Mode::Pq8Uniform);
    let r = mean_recall(&mut idx, d, 10);
    assert!(r > 0.15, "PQ8 recall too low: {}", r);
}

#[test]
fn pq4_baseline_runs_but_lower_recall() {
    let d = 64;
    let mut idx = MixedWidthPq::uniform(d, 8, LaneWidth::B4, Mode::Pq4Uniform);
    let r = mean_recall(&mut idx, d, 10);
    // 4-bit is lossy but must still find a few neighbours.
    assert!(r > 0.01, "PQ4 recall implausibly low: {}", r);
}

#[test]
fn mixed_beats_pq4_at_similar_or_smaller_budget() {
    let d = 64;
    let mut pq4 = MixedWidthPq::uniform(d, 8, LaneWidth::B4, Mode::Pq4Uniform);
    let mut mix = MixedWidthPq::mixed(d, 8, 0.25, 0.25);
    let r_pq4 = mean_recall(&mut pq4, d, 10);
    let r_mix = mean_recall(&mut mix, d, 10);
    assert!(
        r_mix > r_pq4,
        "mixed ({:.3}) should beat PQ4 ({:.3})",
        r_mix,
        r_pq4
    );
}

#[test]
fn mixed_width_average_bits_is_near_eight() {
    let d = 64;
    let mut mix = MixedWidthPq::mixed(d, 8, 0.25, 0.25);
    let ds = synth(d, 4, 500, 500, 10, 0xDEAD);
    let mut rng = StdRng::seed_from_u64(1);
    mix.train(&ds.train, &mut rng);
    let avg = mix.layout.average_bits();
    assert!((avg - 8.0).abs() < 2.0, "avg bits = {}", avg);
}
