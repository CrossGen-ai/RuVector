//! Real benchmark: three dedup back-ends across nprobe sweep.
//!
//! Emits a self-contained table that the research doc paste-ins.
//!
//! Run:   cargo run --release --example bench
use ruvector_bloom_join_dedup::{
    build_ivf, multi_probe_search, sample_queries, BloomDedup, Deduplicator, HashSetDedup,
    MultiProbeConfig, SortDedup,
};
use std::time::Instant;

fn run_case<D: Deduplicator>(
    ix: &ruvector_bloom_join_dedup::IvfIndex,
    queries: &[(Vec<f32>, u32)],
    cfg: MultiProbeConfig,
    d: &mut D,
) -> (u128, usize, usize, usize) {
    // Warm up caches.
    for (q, _) in queries.iter().take(8) {
        let _ = multi_probe_search(ix, q, cfg, d);
    }

    let start = Instant::now();
    let mut hit = 0usize;
    let mut raw = 0usize;
    let mut unique = 0usize;
    for (q, gt) in queries {
        let s = multi_probe_search(ix, q, cfg, d);
        if s.top1_id == *gt as i32 {
            hit += 1;
        }
        raw += s.raw_candidates;
        unique += s.unique_candidates;
    }
    (start.elapsed().as_nanos(), hit, raw, unique)
}

fn main() {
    let n = 200_000;
    let dim = 64;
    let nlist = 512;
    println!(
        "# ruvector-bloom-join-dedup bench — n={} dim={} nlist={}",
        n, dim, nlist
    );
    println!("# three back-ends, nprobe sweep, 1000 queries each");

    let ix = build_ivf(n, dim, nlist, 42);
    let queries = sample_queries(&ix, 1_000, 0.02, 7);

    println!(
        "\n{:<6} {:<12} {:>10} {:>10} {:>10} {:>10} {:>10} {:>12}",
        "nprobe", "backend", "ns/query", "throughput", "raw", "unique", "recall@1", "mem/qry (B)"
    );
    println!("{}", "-".repeat(94));

    for nprobe in [8usize, 16, 32, 64, 128] {
        // baseline recall from HashSet is the reference exact answer
        let mut hs = HashSetDedup::with_capacity(8192);
        let cfg = MultiProbeConfig {
            nprobe,
            distance_free: false,
        };

        let (ns_hs, hit_hs, raw_hs, uniq_hs) = run_case(&ix, &queries, cfg, &mut hs);
        println!(
            "{:<6} {:<12} {:>10} {:>10.1} {:>10} {:>10} {:>10.3} {:>12}",
            nprobe,
            "hashset",
            ns_hs / queries.len() as u128,
            1e9 / (ns_hs as f64 / queries.len() as f64),
            raw_hs,
            uniq_hs,
            hit_hs as f64 / queries.len() as f64,
            hs.memory_bytes()
        );

        let mut sd = SortDedup::new(ix.n);
        let (ns_sd, hit_sd, raw_sd, uniq_sd) = run_case(&ix, &queries, cfg, &mut sd);
        println!(
            "{:<6} {:<12} {:>10} {:>10.1} {:>10} {:>10} {:>10.3} {:>12}",
            nprobe,
            "sort-bitmap",
            ns_sd / queries.len() as u128,
            1e9 / (ns_sd as f64 / queries.len() as f64),
            raw_sd,
            uniq_sd,
            hit_sd as f64 / queries.len() as f64,
            sd.memory_bytes()
        );

        // Size the bloom to the realistic average unique shortlist size.
        let expected = (uniq_hs as f64 / queries.len() as f64).ceil() as usize;
        let mut bd = BloomDedup::new(expected.max(64), 0.01);
        let (ns_bd, hit_bd, raw_bd, uniq_bd) = run_case(&ix, &queries, cfg, &mut bd);
        println!(
            "{:<6} {:<12} {:>10} {:>10.1} {:>10} {:>10} {:>10.3} {:>12}",
            nprobe,
            "bloom(1%)",
            ns_bd / queries.len() as u128,
            1e9 / (ns_bd as f64 / queries.len() as f64),
            raw_bd,
            uniq_bd,
            hit_bd as f64 / queries.len() as f64,
            bd.memory_bytes()
        );
    }

    println!("\n# distance-free (isolates dedup cost from distance compute)");
    println!(
        "\n{:<6} {:<12} {:>10} {:>10} {:>10}",
        "nprobe", "backend", "ns/query", "raw", "unique"
    );
    println!("{}", "-".repeat(60));
    let cfg = MultiProbeConfig {
        nprobe: 64,
        distance_free: true,
    };
    let mut hs = HashSetDedup::with_capacity(8192);
    let (ns, _, raw, uniq) = run_case(&ix, &queries, cfg, &mut hs);
    println!(
        "{:<6} {:<12} {:>10} {:>10} {:>10}",
        64,
        "hashset",
        ns / queries.len() as u128,
        raw,
        uniq
    );
    let mut sd = SortDedup::new(ix.n);
    let (ns, _, raw, uniq) = run_case(&ix, &queries, cfg, &mut sd);
    println!(
        "{:<6} {:<12} {:>10} {:>10} {:>10}",
        64,
        "sort-bitmap",
        ns / queries.len() as u128,
        raw,
        uniq
    );
    let mut bd = BloomDedup::new(4096, 0.01);
    let (ns, _, raw, uniq) = run_case(&ix, &queries, cfg, &mut bd);
    println!(
        "{:<6} {:<12} {:>10} {:>10} {:>10}",
        64,
        "bloom(1%)",
        ns / queries.len() as u128,
        raw,
        uniq
    );
}
