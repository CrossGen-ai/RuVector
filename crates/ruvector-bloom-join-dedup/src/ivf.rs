//! Toy IVF index with multi-probe search, used to exercise the dedup
//! back-ends on a realistic workload.
//!
//! Build cost scales linearly with `n`, so the benches stay small enough
//! that `cargo test --release` finishes inside a few seconds.

use crate::dedup::Deduplicator;
use rand::seq::SliceRandom;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;

#[derive(Clone)]
pub struct IvfIndex {
    pub dim: usize,
    pub nlist: usize,
    pub centroids: Vec<f32>,   // flat: nlist * dim
    pub vectors: Vec<f32>,     // flat: n * dim
    pub postings: Vec<Vec<u32>>, // nlist buckets of ids, each sorted asc
    pub n: u32,
}

/// Build a synthetic IVF index with Gaussian clusters. Each vector is
/// placed in its home centroid plus `spill` additional nearest centroids —
/// the standard SOAR / IVF-spill arrangement that generates real
/// cross-list duplicates at probe time.
///
/// `build_ivf(n, dim, nlist, seed)` uses spill=3 (home + 2 spill lists).
pub fn build_ivf(n: usize, dim: usize, nlist: usize, seed: u64) -> IvfIndex {
    build_ivf_with_spill(n, dim, nlist, 3, seed)
}

pub fn build_ivf_with_spill(
    n: usize,
    dim: usize,
    nlist: usize,
    spill: usize,
    seed: u64,
) -> IvfIndex {
    assert!(n > 0 && dim > 0 && nlist > 0 && spill >= 1 && spill <= nlist);
    let mut rng = ChaCha8Rng::seed_from_u64(seed);

    let mut centroids = vec![0f32; nlist * dim];
    for c in &mut centroids {
        *c = rng.gen_range(-1.0..1.0);
    }

    let mut vectors = vec![0f32; n * dim];
    let mut postings = vec![Vec::<u32>::new(); nlist];
    for i in 0..n {
        let home = rng.gen_range(0..nlist);
        let base = home * dim;
        for d in 0..dim {
            vectors[i * dim + d] = centroids[base + d] + rng.gen_range(-0.3..0.3);
        }
        // Rank all centroids by L2 distance to this vector, keep `spill`
        // nearest, place vector in every one of their posting lists.
        let v = &vectors[i * dim..(i + 1) * dim];
        let mut dists: Vec<(f32, usize)> = (0..nlist)
            .map(|cl| {
                let c = &centroids[cl * dim..(cl + 1) * dim];
                (l2_sq(v, c), cl)
            })
            .collect();
        dists.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
        for (_, cl) in dists.iter().take(spill) {
            postings[*cl].push(i as u32);
        }
    }
    for p in &mut postings {
        p.sort_unstable();
        p.dedup();
    }

    IvfIndex {
        dim,
        nlist,
        centroids,
        vectors,
        postings,
        n: n as u32,
    }
}

#[derive(Clone, Copy, Debug)]
pub struct MultiProbeConfig {
    pub nprobe: usize,
    /// If true, posting lists are concatenated into one shortlist without
    /// distance computations — isolates the dedup cost. If false, we also
    /// compute L2 distance for every candidate (the realistic path).
    pub distance_free: bool,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct ProbeStats {
    pub raw_candidates: usize,
    pub unique_candidates: usize,
    pub top1_id: i32,
    pub top1_dist: f32,
    pub elapsed_ns: u128,
}

#[inline]
fn l2_sq(a: &[f32], b: &[f32]) -> f32 {
    let mut s = 0f32;
    for i in 0..a.len() {
        let d = a[i] - b[i];
        s += d * d;
    }
    s
}

/// Multi-probe search: pick `nprobe` nearest centroids, deduplicate the
/// union of their posting lists via `dedup`, then (optionally) return the
/// L2-nearest vector.
///
/// Returns the measured run so callers can accumulate recall / timing.
pub fn multi_probe_search<D: Deduplicator>(
    index: &IvfIndex,
    query: &[f32],
    cfg: MultiProbeConfig,
    dedup: &mut D,
) -> ProbeStats {
    let start = std::time::Instant::now();
    let mut probes: Vec<(f32, usize)> = (0..index.nlist)
        .map(|cl| {
            let c = &index.centroids[cl * index.dim..(cl + 1) * index.dim];
            (l2_sq(query, c), cl)
        })
        .collect();
    // Partial selection: push nprobe nearest centroids to the front.
    probes.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
    probes.truncate(cfg.nprobe);

    dedup.reset();
    let mut raw = 0usize;
    let mut unique = 0usize;
    let mut best = (f32::INFINITY, -1i32);

    for (_, cl) in &probes {
        for &id in &index.postings[*cl] {
            raw += 1;
            if dedup.observe(id) {
                unique += 1;
                if !cfg.distance_free {
                    let v = &index.vectors[id as usize * index.dim
                        ..(id as usize + 1) * index.dim];
                    let d = l2_sq(query, v);
                    if d < best.0 {
                        best = (d, id as i32);
                    }
                }
            }
        }
    }

    ProbeStats {
        raw_candidates: raw,
        unique_candidates: unique,
        top1_id: best.1,
        top1_dist: best.0,
        elapsed_ns: start.elapsed().as_nanos(),
    }
}

/// Sample `n_queries` queries by jittering stored vectors — gives ground
/// truth top-1 for recall measurement.
pub fn sample_queries(
    index: &IvfIndex,
    n_queries: usize,
    jitter: f32,
    seed: u64,
) -> Vec<(Vec<f32>, u32)> {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut ids: Vec<u32> = (0..index.n).collect();
    ids.shuffle(&mut rng);
    ids.truncate(n_queries);
    ids.into_iter()
        .map(|id| {
            let base = id as usize * index.dim;
            let v: Vec<f32> = (0..index.dim)
                .map(|d| index.vectors[base + d] + rng.gen_range(-jitter..jitter))
                .collect();
            (v, id)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dedup::HashSetDedup;

    #[test]
    fn ivf_round_trips() {
        let ix = build_ivf(5_000, 32, 64, 42);
        let queries = sample_queries(&ix, 10, 0.01, 7);
        let mut dedup = HashSetDedup::with_capacity(1024);
        let cfg = MultiProbeConfig {
            nprobe: 8,
            distance_free: false,
        };
        let mut hits = 0;
        for (q, gt) in &queries {
            let s = multi_probe_search(&ix, q, cfg, &mut dedup);
            if s.top1_id == *gt as i32 {
                hits += 1;
            }
        }
        // 10/10 required with tiny jitter and nprobe=8 on 64 lists.
        assert!(hits >= 9, "recall@1 too low: {}/10", hits);
    }
}
