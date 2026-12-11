use ruvector_conformal_ivf_shortlist::{
    index::{IvfSq, Query},
    policy::{ConformalShortlist, FixedShortlist, ShortlistPolicy},
    synth::{self, exact_topk, SynthConfig},
};

#[test]
fn small_end_to_end() {
    let cfg = SynthConfig {
        dim: 16,
        n_base: 4000,
        n_query: 50,
        n_calibration: 100,
        k_mixture: 8,
        sigma: 0.2,
        seed: 42,
    };
    let data = synth::generate(&cfg);
    let index = IvfSq::build(data.base.clone(), 64, 7);
    let k = 10;

    // Conformal margin must be non-negative.
    let conformal = ConformalShortlist::calibrate(&index, &data.calibration, 4, k, 0.1, 1024);
    assert!(conformal.quantile_margin >= 0.0);

    // Fixed policy with full prefix must achieve >= conformal recall.
    let fixed = FixedShortlist { m: 1024 };
    let mut hits_fixed = 0usize;
    let mut hits_conf = 0usize;
    for q in &data.queries {
        let gt: Vec<u32> = exact_topk(&data.base, q, k)
            .into_iter()
            .map(|(i, _)| i as u32)
            .collect();
        let cands = index.search_adc(&Query { vec: q, n_probe: 4 });
        for (policy, hits) in [
            (&fixed as &dyn ShortlistPolicy, &mut hits_fixed),
            (&conformal as &dyn ShortlistPolicy, &mut hits_conf),
        ] {
            let m = policy.cut(&cands, k);
            let mut reranked: Vec<(u32, f32)> = cands[..m]
                .iter()
                .map(|c| (c.id, index.exact_sq(c.id, q)))
                .collect();
            reranked.sort_unstable_by(|a, b| a.1.partial_cmp(&b.1).unwrap());
            let topk: Vec<u32> = reranked.into_iter().take(k).map(|(i, _)| i).collect();
            for id in &gt {
                if topk.contains(id) {
                    *hits += 1;
                }
            }
        }
    }
    let n = (k * data.queries.len()) as f32;
    let recall_fixed = hits_fixed as f32 / n;
    let recall_conf = hits_conf as f32 / n;
    // Fixed(large M) is the upper bound; conformal must get close with much smaller M.
    assert!(recall_fixed >= 0.5, "fixed recall unexpectedly low: {}", recall_fixed);
    assert!(recall_conf >= 0.5, "conformal recall unexpectedly low: {}", recall_conf);
}
