//! Multi-probe strategies for IVF.

use crate::{dedup_union, ivf::IvfIndex, l2_sq, rotation::HadamardSketch, seeded_rng};
use rand::Rng;
use rand_chacha::ChaCha12Rng;

/// Instrumentation returned alongside a probe set so benches and tests can
/// account for extra work the strategy does beyond full-vector evals.
#[derive(Debug, Default, Clone, Copy)]
pub struct ProbeStats {
    /// Number of centroid distance comparisons performed to produce the probes.
    pub centroid_comparisons: usize,
    /// Number of sketch applications performed on the query (0 for baselines).
    pub sketch_applications: usize,
}

/// A probe strategy picks which centroids to scan for a given query.
pub trait MultiProbeStrategy {
    /// Return a deduplicated list of centroid ids to probe, plus bookkeeping.
    fn probe(&self, index: &IvfIndex, query: &[f32]) -> (Vec<usize>, ProbeStats);
    fn name(&self) -> &'static str;
}

/// Deterministic top-K baseline.
#[derive(Clone)]
pub struct TopKProbe {
    pub k: usize,
}

impl MultiProbeStrategy for TopKProbe {
    fn probe(&self, index: &IvfIndex, query: &[f32]) -> (Vec<usize>, ProbeStats) {
        let ranked = index.centroids_ranked(query);
        let probes: Vec<usize> = ranked.into_iter().take(self.k).map(|(i, _)| i).collect();
        (
            probes,
            ProbeStats {
                centroid_comparisons: index.nlist,
                sketch_applications: 0,
            },
        )
    }
    fn name(&self) -> &'static str {
        "TopK"
    }
}

/// Add i.i.d. Gaussian noise to the query, then take top-K per jittered query.
/// Union across `n_jitters` independent noise draws.
#[derive(Clone)]
pub struct GaussianJitterProbe {
    pub n_jitters: usize,
    pub top_p: usize,
    pub sigma: f32,
    pub base_seed: u64,
}

impl MultiProbeStrategy for GaussianJitterProbe {
    fn probe(&self, index: &IvfIndex, query: &[f32]) -> (Vec<usize>, ProbeStats) {
        let mut all: Vec<usize> = Vec::with_capacity(self.n_jitters * self.top_p);
        let mut rng = seeded_rng(self.base_seed);
        for _ in 0..self.n_jitters {
            let jittered = gaussian_jitter(query, self.sigma, &mut rng);
            let ranked = index.centroids_ranked(&jittered);
            for (cid, _) in ranked.into_iter().take(self.top_p) {
                all.push(cid);
            }
        }
        let probes = dedup_union(all);
        (
            probes,
            ProbeStats {
                centroid_comparisons: index.nlist * self.n_jitters,
                sketch_applications: 0,
            },
        )
    }
    fn name(&self) -> &'static str {
        "GaussianJitter"
    }
}

fn gaussian_jitter(q: &[f32], sigma: f32, rng: &mut ChaCha12Rng) -> Vec<f32> {
    // Box–Muller.
    let mut out = Vec::with_capacity(q.len());
    let mut i = 0;
    while i < q.len() {
        let u1: f32 = rng.gen::<f32>().max(1e-12);
        let u2: f32 = rng.gen::<f32>();
        let mag = (-2.0 * u1.ln()).sqrt();
        let z0 = mag * (2.0 * std::f32::consts::PI * u2).cos();
        let z1 = mag * (2.0 * std::f32::consts::PI * u2).sin();
        out.push(q[i] + sigma * z0);
        if i + 1 < q.len() {
            out.push(q[i + 1] + sigma * z1);
        }
        i += 2;
    }
    out
}

/// K independent Hadamard sketches, each contributing its own top-p centroids
/// evaluated in the sketch space. Centroids are pre-sketched at build time.
#[derive(Clone)]
pub struct RotationEnsembleProbe {
    pub sketches: Vec<HadamardSketch>,
    /// Shape: sketches × nlist × target_dim.
    pub sketched_centroids: Vec<Vec<Vec<f32>>>,
    pub top_p_per_sketch: usize,
}

impl RotationEnsembleProbe {
    /// Build an ensemble with `n_sketches` sketches of width `target_dim`,
    /// each contributing `top_p_per_sketch` candidates per query.
    pub fn build(
        index: &IvfIndex,
        n_sketches: usize,
        target_dim: usize,
        top_p_per_sketch: usize,
        base_seed: u64,
    ) -> Self {
        let mut sketches = Vec::with_capacity(n_sketches);
        let mut sketched_centroids = Vec::with_capacity(n_sketches);
        for s in 0..n_sketches {
            let mut rng = seeded_rng(base_seed.wrapping_add(s as u64));
            let sk = HadamardSketch::new(index.dim, target_dim, &mut rng);
            let sc: Vec<Vec<f32>> =
                index.centroids.iter().map(|c| sk.transform(c)).collect();
            sketches.push(sk);
            sketched_centroids.push(sc);
        }
        Self { sketches, sketched_centroids, top_p_per_sketch }
    }
}

impl MultiProbeStrategy for RotationEnsembleProbe {
    fn probe(&self, index: &IvfIndex, query: &[f32]) -> (Vec<usize>, ProbeStats) {
        let mut all: Vec<usize> =
            Vec::with_capacity(self.sketches.len() * self.top_p_per_sketch);
        let mut comparisons = 0usize;
        for (sk, centroids_sk) in self.sketches.iter().zip(self.sketched_centroids.iter()) {
            let q_sk = sk.transform(query);
            let mut ranked: Vec<(usize, f32)> = centroids_sk
                .iter()
                .enumerate()
                .map(|(i, c)| (i, l2_sq(&q_sk, c)))
                .collect();
            // Partial sort for top-p via sort_by (small nlist in bench).
            ranked.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap());
            for (cid, _) in ranked.into_iter().take(self.top_p_per_sketch) {
                all.push(cid);
            }
            comparisons += index.nlist;
        }
        let probes = dedup_union(all);
        (
            probes,
            ProbeStats {
                centroid_comparisons: comparisons,
                sketch_applications: self.sketches.len(),
            },
        )
    }
    fn name(&self) -> &'static str {
        "RotationEnsemble"
    }
}
