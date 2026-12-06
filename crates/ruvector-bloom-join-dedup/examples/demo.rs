//! Tiny end-to-end correctness demo.
use ruvector_bloom_join_dedup::{
    build_ivf, multi_probe_search, sample_queries, BloomDedup, Deduplicator, HashSetDedup,
    IvfIndex, MultiProbeConfig, SortDedup,
};

fn run<D: Deduplicator>(
    ix: &IvfIndex,
    queries: &[(Vec<f32>, u32)],
    cfg: MultiProbeConfig,
    d: &mut D,
) {
    let mut hit = 0usize;
    let mut raw_sum = 0usize;
    let mut uniq_sum = 0usize;
    let mut ns_sum = 0u128;
    for (q, gt) in queries {
        let s = multi_probe_search(ix, q, cfg, d);
        if s.top1_id == *gt as i32 {
            hit += 1;
        }
        raw_sum += s.raw_candidates;
        uniq_sum += s.unique_candidates;
        ns_sum += s.elapsed_ns;
    }
    println!(
        "{:<12} recall@1 = {:>3}/{:<3}  raw={:>7}  unique={:>7}  mem={:>5}B  avg={:>6}µs",
        d.name(),
        hit,
        queries.len(),
        raw_sum,
        uniq_sum,
        d.memory_bytes(),
        ns_sum / queries.len() as u128 / 1000
    );
}

fn main() {
    let ix = build_ivf(20_000, 64, 128, 42);
    let queries = sample_queries(&ix, 50, 0.02, 7);
    let cfg = MultiProbeConfig {
        nprobe: 16,
        distance_free: false,
    };

    let mut hs = HashSetDedup::with_capacity(4096);
    run(&ix, &queries, cfg, &mut hs);
    let mut sd = SortDedup::new(ix.n);
    run(&ix, &queries, cfg, &mut sd);
    let mut bd = BloomDedup::new(4096, 0.01);
    run(&ix, &queries, cfg, &mut bd);
}
