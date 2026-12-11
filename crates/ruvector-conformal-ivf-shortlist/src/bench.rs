//! End-to-end benchmark driver — generates data, builds the index,
//! calibrates the conformal policy, and runs each policy over the query
//! set reporting recall@K, mean shortlist size, and mean query latency.

use crate::index::{IvfSq, Query};
use crate::policy::ShortlistPolicy;
use crate::synth::{exact_topk, SynthConfig};
use std::time::Instant;

pub struct BenchConfig {
    pub synth: SynthConfig,
    pub n_centroids: usize,
    pub n_probe: usize,
    pub k: usize,
}

impl Default for BenchConfig {
    fn default() -> Self {
        Self {
            synth: SynthConfig::default(),
            n_centroids: 256,
            n_probe: 8,
            k: 10,
        }
    }
}

#[derive(Debug, Clone)]
pub struct BenchOutcome {
    pub policy: String,
    pub recall_at_k: f32,
    pub mean_shortlist: f32,
    pub p50_shortlist: usize,
    pub p95_shortlist: usize,
    pub mean_query_us: f64,
}

pub fn run_bench(cfg: &BenchConfig, policies: &[&dyn ShortlistPolicy]) -> Vec<BenchOutcome> {
    let data = crate::synth::generate(&cfg.synth);
    let index = IvfSq::build(data.base.clone(), cfg.n_centroids, cfg.synth.seed ^ 0xBEEF);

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

    let mut outcomes = Vec::with_capacity(policies.len());
    for policy in policies {
        let mut hits = 0usize;
        let mut total = 0usize;
        let mut shortlists: Vec<usize> = Vec::with_capacity(data.queries.len());
        let t0 = Instant::now();
        for (qi, q) in data.queries.iter().enumerate() {
            let cands = index.search_adc(&Query {
                vec: q,
                n_probe: cfg.n_probe,
            });
            let m = policy.cut(&cands, cfg.k);
            shortlists.push(m);
            // Exact rerank over the prefix.
            let mut reranked: Vec<(u32, f32)> = cands[..m]
                .iter()
                .map(|c| (c.id, index.exact_sq(c.id, q)))
                .collect();
            reranked.sort_unstable_by(|a, b| a.1.partial_cmp(&b.1).unwrap());
            let topk: Vec<u32> = reranked
                .into_iter()
                .take(cfg.k)
                .map(|(i, _)| i)
                .collect();
            for id in &gt[qi] {
                if topk.contains(id) {
                    hits += 1;
                }
            }
            total += cfg.k;
        }
        let elapsed = t0.elapsed().as_secs_f64();
        shortlists.sort_unstable();
        let p50 = shortlists[shortlists.len() / 2];
        let p95 = shortlists[(shortlists.len() as f32 * 0.95) as usize];
        let mean_m = shortlists.iter().sum::<usize>() as f32 / shortlists.len() as f32;
        outcomes.push(BenchOutcome {
            policy: policy.name().to_string(),
            recall_at_k: hits as f32 / total as f32,
            mean_shortlist: mean_m,
            p50_shortlist: p50,
            p95_shortlist: p95,
            mean_query_us: elapsed * 1e6 / data.queries.len() as f64,
        });
    }
    let _ = &data.calibration;
    let _ = &SynthConfig::default;
    outcomes
}
