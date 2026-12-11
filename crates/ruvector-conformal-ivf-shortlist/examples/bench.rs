//! Runnable benchmark — `cargo run --release --example bench -p ruvector-conformal-ivf-shortlist`.

use ruvector_conformal_ivf_shortlist::{
    index::{IvfSq, Query},
    policy::{AdaptiveMarginShortlist, ConformalShortlist, FixedShortlist, ShortlistPolicy},
    synth::{self, exact_topk, SynthConfig},
    BenchConfig, BenchOutcome,
};
use std::time::Instant;

fn main() {
    let cfg = BenchConfig {
        synth: SynthConfig {
            dim: 64,
            n_base: 50_000,
            n_query: 500,
            n_calibration: 500,
            k_mixture: 32,
            sigma: 0.25,
            seed: 0xC0FFEE,
        },
        n_centroids: 256,
        n_probe: 8,
        k: 10,
    };

    println!(
        "config: dim={} n_base={} n_query={} n_calib={} k_mix={} sigma={} \
         n_centroids={} n_probe={} k={}",
        cfg.synth.dim,
        cfg.synth.n_base,
        cfg.synth.n_query,
        cfg.synth.n_calibration,
        cfg.synth.k_mixture,
        cfg.synth.sigma,
        cfg.n_centroids,
        cfg.n_probe,
        cfg.k
    );

    let t_data = Instant::now();
    let data = synth::generate(&cfg.synth);
    println!("synth-generate: {:.2?}", t_data.elapsed());

    let t_build = Instant::now();
    let index = IvfSq::build(data.base.clone(), cfg.n_centroids, cfg.synth.seed ^ 0xBEEF);
    println!("index-build: {:.2?}", t_build.elapsed());

    // Calibrate conformal.
    let t_cal = Instant::now();
    let conformal = ConformalShortlist::calibrate(
        &index,
        &data.calibration,
        cfg.n_probe,
        cfg.k,
        0.1,
        4096,
    );
    println!(
        "conformal-calibrate: {:.2?} margin={:.6}",
        t_cal.elapsed(),
        conformal.quantile_margin
    );

    let fixed_200 = FixedShortlist { m: 200 };
    let fixed_500 = FixedShortlist { m: 500 };
    let adaptive = AdaptiveMarginShortlist {
        margin_factor: 0.5,
        m_cap: 4096,
    };

    let policies: [&dyn ShortlistPolicy; 4] =
        [&fixed_200, &fixed_500, &adaptive, &conformal];

    // Ground truth.
    let gt: Vec<Vec<u32>> = data
        .queries
        .iter()
        .map(|q| {
            exact_topk(&data.base, q, cfg.k)
                .into_iter()
                .map(|(i, _)| i as u32)
                .collect()
        })
        .collect();

    let mut outcomes: Vec<BenchOutcome> = Vec::new();
    for policy in policies.iter() {
        let mut hits = 0usize;
        let mut shortlists: Vec<usize> = Vec::with_capacity(data.queries.len());
        let t0 = Instant::now();
        for (qi, q) in data.queries.iter().enumerate() {
            let cands = index.search_adc(&Query {
                vec: q,
                n_probe: cfg.n_probe,
            });
            let m = policy.cut(&cands, cfg.k);
            shortlists.push(m);
            let mut reranked: Vec<(u32, f32)> = cands[..m]
                .iter()
                .map(|c| (c.id, index.exact_sq(c.id, q)))
                .collect();
            reranked.sort_unstable_by(|a, b| a.1.partial_cmp(&b.1).unwrap());
            let topk: Vec<u32> = reranked.into_iter().take(cfg.k).map(|(i, _)| i).collect();
            for id in &gt[qi] {
                if topk.contains(id) {
                    hits += 1;
                }
            }
        }
        let elapsed = t0.elapsed().as_secs_f64();
        shortlists.sort_unstable();
        let p50 = shortlists[shortlists.len() / 2];
        let p95 = shortlists[(shortlists.len() as f32 * 0.95).min((shortlists.len() - 1) as f32) as usize];
        let mean_m = shortlists.iter().sum::<usize>() as f32 / shortlists.len() as f32;
        outcomes.push(BenchOutcome {
            policy: policy.name().to_string(),
            recall_at_k: hits as f32 / (cfg.k * data.queries.len()) as f32,
            mean_shortlist: mean_m,
            p50_shortlist: p50,
            p95_shortlist: p95,
            mean_query_us: elapsed * 1e6 / data.queries.len() as f64,
        });
    }

    println!("\n{:<18} {:>10} {:>12} {:>8} {:>8} {:>12}",
             "policy", "recall@10", "mean_short", "p50", "p95", "query_us");
    for o in &outcomes {
        println!(
            "{:<18} {:>10.4} {:>12.1} {:>8} {:>8} {:>12.2}",
            o.policy, o.recall_at_k, o.mean_shortlist, o.p50_shortlist, o.p95_shortlist, o.mean_query_us
        );
    }
}
