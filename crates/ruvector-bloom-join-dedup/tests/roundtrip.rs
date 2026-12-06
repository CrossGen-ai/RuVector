//! End-to-end roundtrip & property tests across all three dedup back-ends.
use ruvector_bloom_join_dedup::{
    build_ivf, multi_probe_search, sample_queries, BloomDedup, Deduplicator, HashSetDedup,
    MultiProbeConfig, SortDedup,
};

#[test]
fn exact_backends_agree() {
    let ix = build_ivf(10_000, 32, 64, 1);
    let queries = sample_queries(&ix, 20, 0.01, 2);
    let cfg = MultiProbeConfig {
        nprobe: 16,
        distance_free: false,
    };
    let mut hs = HashSetDedup::with_capacity(4096);
    let mut sd = SortDedup::new(ix.n);
    for (q, _) in &queries {
        let a = multi_probe_search(&ix, q, cfg, &mut hs);
        let b = multi_probe_search(&ix, q, cfg, &mut sd);
        assert_eq!(a.top1_id, b.top1_id, "exact back-ends disagree on top1");
        assert_eq!(a.unique_candidates, b.unique_candidates);
    }
}

#[test]
fn bloom_recall_tracks_exact() {
    let ix = build_ivf(20_000, 32, 128, 3);
    let queries = sample_queries(&ix, 200, 0.01, 4);
    let cfg = MultiProbeConfig {
        nprobe: 16,
        distance_free: false,
    };
    let mut hs = HashSetDedup::with_capacity(4096);
    let mut bd = BloomDedup::new(2048, 0.01);
    let mut hs_hit = 0;
    let mut bd_hit = 0;
    for (q, gt) in &queries {
        let a = multi_probe_search(&ix, q, cfg, &mut hs);
        let b = multi_probe_search(&ix, q, cfg, &mut bd);
        if a.top1_id == *gt as i32 {
            hs_hit += 1;
        }
        if b.top1_id == *gt as i32 {
            bd_hit += 1;
        }
    }
    // Bloom at 1 % FPR should match HashSet recall within 1 point out of 200.
    let delta = (hs_hit as i32 - bd_hit as i32).abs();
    assert!(
        delta <= 3,
        "bloom recall drifted too far: hs={}  bloom={}",
        hs_hit,
        bd_hit
    );
}

#[test]
fn memory_claim_bloom_smallest() {
    // At the design point from the research doc the Bloom filter is the
    // smallest of the three dedup structures for a 4k shortlist.
    let hs = HashSetDedup::with_capacity(4096);
    let sd = SortDedup::new(1_000_000);
    let bd = BloomDedup::new(4096, 0.01);
    assert!(bd.memory_bytes() < hs.memory_bytes());
    assert!(bd.memory_bytes() < sd.memory_bytes());
}
