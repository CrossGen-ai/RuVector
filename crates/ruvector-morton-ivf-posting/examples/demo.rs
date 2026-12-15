//! demo: build a small IVF posting with 3 layouts and show top-k agreement.

use rand::{Rng, SeedableRng};
use rand_pcg::Pcg64Mcg;
use ruvector_morton_ivf_posting::{
    scan_topk, Layout, MortonConfig, Posting,
};

fn main() {
    let d = 32usize;
    let n = 2000usize;
    let k = 10usize;
    let mut rng = Pcg64Mcg::seed_from_u64(42);

    let centroid: Vec<f32> = (0..d).map(|_| rng.gen_range(-0.5_f32..0.5)).collect();
    let ids: Vec<u32> = (0..n as u32).collect();
    let vectors: Vec<Vec<f32>> = (0..n)
        .map(|_| {
            (0..d)
                .map(|j| centroid[j] + rng.gen_range(-1.0_f32..1.0))
                .collect()
        })
        .collect();

    let p_rand =
        Posting::build(centroid.clone(), ids.clone(), vectors.clone(), Layout::Random, None);
    let p_cd = Posting::build(
        centroid.clone(),
        ids.clone(),
        vectors.clone(),
        Layout::CentroidDistance,
        None,
    );
    let cfg = MortonConfig::new(4, 16); // 4 bits * 16 dims = 64 bits
    let p_m = Posting::build(centroid.clone(), ids, vectors, Layout::Morton, Some(cfg));

    let q: Vec<f32> = (0..d).map(|_| rng.gen_range(-0.5_f32..0.5)).collect();

    let r_rand = scan_topk(&p_rand, &q, k);
    let r_cd = scan_topk(&p_cd, &q, k);
    let r_m = scan_topk(&p_m, &q, k);

    let as_set = |r: &[ruvector_morton_ivf_posting::Hit]| -> std::collections::BTreeSet<u32> {
        r.iter().map(|h| h.id).collect()
    };
    let s_rand = as_set(&r_rand);
    let s_cd = as_set(&r_cd);
    let s_m = as_set(&r_m);

    println!("n={} d={} k={}", n, d, k);
    println!("random top-10 ids: {:?}", s_rand);
    println!("centdist top-10 ids: {:?}", s_cd);
    println!("morton top-10 ids: {:?}", s_m);
    println!(
        "all three layouts agree (should be true): {}",
        s_rand == s_cd && s_cd == s_m
    );
    assert_eq!(s_rand, s_cd);
    assert_eq!(s_cd, s_m);
    println!("OK");
}
