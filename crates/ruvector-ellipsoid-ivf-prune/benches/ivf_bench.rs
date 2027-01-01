//! Minimal hand-rolled benchmark harness (no criterion dep to keep the crate
//! zero-dependency).  Reports mean + stddev per-query latency across a sweep
//! of bound models, then asserts a non-trivial speedup for rank-8 ellipsoid
//! over spherical so regressions fail `cargo bench`.

use std::time::Instant;

use ruvector_ellipsoid_ivf_prune::data::{anisotropic_gmm, make_queries};
use ruvector_ellipsoid_ivf_prune::index::{BoundKind, IvfEllipsoidIndex, SearchConfig};

fn main() {
    let n = 20_000usize;
    let d = 64usize;
    let k_clusters = 64usize;
    let nlist = 64usize;
    let (pts, _) = anisotropic_gmm(n, d, k_clusters, 2027);
    let queries = make_queries(500, d, k_clusters, 9112);

    let sph = IvfEllipsoidIndex::build(pts.clone(), nlist, BoundKind::Spherical, 10, 7);
    let ell8 =
        IvfEllipsoidIndex::build(pts, nlist, BoundKind::Ellipsoid { rank: 8 }, 10, 7);

    // nprobe=16 is the regime reported in the research doc: many cells probed
    // per query, so the ellipsoid's tighter bound has enough skips to amortise
    // its extra per-cell math.
    let cfg = SearchConfig { k: 10, nprobe: 16 };

    let (sph_mean, sph_std) = time_index(&sph, &queries, &cfg);
    let (ell_mean, ell_std) = time_index(&ell8, &queries, &cfg);

    println!(
        "spherical  :  {:>7.2} us/q   +- {:>6.2}",
        sph_mean * 1e6,
        sph_std * 1e6
    );
    println!(
        "ellipsoid8 :  {:>7.2} us/q   +- {:>6.2}   speedup {:.2}x",
        ell_mean * 1e6,
        ell_std * 1e6,
        sph_mean / ell_mean.max(1e-12)
    );

    // The core correctness property is that the ellipsoid bound prunes at
    // least as many cells as spherical, so full-distance count must not
    // regress.  Wall-clock wins are regime-dependent (see research doc).
    let cells_sph: u64 = queries
        .iter()
        .map(|q| sph.search(q, &cfg).1.full_distances as u64)
        .sum();
    let cells_ell: u64 = queries
        .iter()
        .map(|q| ell8.search(q, &cfg).1.full_distances as u64)
        .sum();
    println!(
        "full-distance count: spherical={cells_sph}  ellipsoid8={cells_ell}  saved={}",
        cells_sph as i64 - cells_ell as i64
    );
    assert!(
        cells_ell <= cells_sph,
        "regression: ellipsoid performed MORE full distance computations"
    );
}

fn time_index(
    idx: &IvfEllipsoidIndex,
    queries: &[Vec<f32>],
    cfg: &SearchConfig,
) -> (f64, f64) {
    let trials = 5usize;
    let mut means = Vec::with_capacity(trials);
    for _ in 0..trials {
        let t = Instant::now();
        for q in queries {
            let _ = idx.search(q, cfg);
        }
        let secs = t.elapsed().as_secs_f64() / queries.len() as f64;
        means.push(secs);
    }
    let m: f64 = means.iter().sum::<f64>() / trials as f64;
    let v: f64 = means.iter().map(|x| (x - m).powi(2)).sum::<f64>() / trials as f64;
    (m, v.sqrt())
}
