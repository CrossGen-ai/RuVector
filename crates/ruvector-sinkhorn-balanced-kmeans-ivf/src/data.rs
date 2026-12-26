//! Seeded synthetic datasets with controllable cluster-size imbalance.
//!
//! We build a Gaussian mixture where cluster weights follow a Zipf-like
//! power law, so vanilla k-means naturally produces skewed posting lists.

use rand::prelude::*;
use rand::distributions::WeightedIndex;
use rand_chacha::ChaCha20Rng;

/// A Gaussian-mixture dataset with ground-truth cluster labels.
pub struct Dataset {
    /// Flat row-major vectors (`n * dim` floats).
    pub data: Vec<f32>,
    /// Query vectors (`q * dim` floats).
    pub queries: Vec<f32>,
    /// Number of base vectors.
    pub n: usize,
    /// Number of queries.
    pub q: usize,
    /// Embedding dimension.
    pub dim: usize,
    /// Ground-truth centroid index for each base vector (sanity only).
    pub true_labels: Vec<u32>,
}

/// Dataset construction knobs.
#[derive(Debug, Clone)]
pub struct DatasetSpec {
    /// Base vectors.
    pub n: usize,
    /// Query vectors.
    pub q: usize,
    /// Embedding dimension.
    pub dim: usize,
    /// Number of latent Gaussian clusters.
    pub true_clusters: usize,
    /// Zipf exponent controlling cluster-size skew. 0 = uniform, 1.2 = heavy.
    pub skew: f64,
    /// Std dev of each Gaussian cluster.
    pub sigma: f32,
    /// RNG seed.
    pub seed: u64,
}

impl Default for DatasetSpec {
    fn default() -> Self {
        Self {
            n: 20_000,
            q: 200,
            dim: 64,
            true_clusters: 32,
            skew: 1.2,
            sigma: 0.35,
            seed: 0xA5A5_DEAD,
        }
    }
}

impl Dataset {
    /// Build a seeded Gaussian-mixture dataset.
    pub fn synthesize(spec: &DatasetSpec) -> Self {
        let mut rng = ChaCha20Rng::seed_from_u64(spec.seed);
        let centers = sample_centers(&mut rng, spec.true_clusters, spec.dim);
        let weights = zipf_weights(spec.true_clusters, spec.skew);
        let picker = WeightedIndex::new(&weights).expect("positive weights");

        let mut data = vec![0.0f32; spec.n * spec.dim];
        let mut labels = Vec::with_capacity(spec.n);
        for row in 0..spec.n {
            let c = picker.sample(&mut rng);
            labels.push(c as u32);
            let off = row * spec.dim;
            for d in 0..spec.dim {
                let noise: f32 = rand_normal(&mut rng) * spec.sigma;
                data[off + d] = centers[c * spec.dim + d] + noise;
            }
        }

        // Queries drawn uniformly over cluster indices — stresses balance.
        let mut queries = vec![0.0f32; spec.q * spec.dim];
        for qi in 0..spec.q {
            let c = rng.gen_range(0..spec.true_clusters);
            let off = qi * spec.dim;
            for d in 0..spec.dim {
                let noise: f32 = rand_normal(&mut rng) * spec.sigma;
                queries[off + d] = centers[c * spec.dim + d] + noise;
            }
        }

        Self {
            data,
            queries,
            n: spec.n,
            q: spec.q,
            dim: spec.dim,
            true_labels: labels,
        }
    }

    /// Borrow a base vector.
    #[inline]
    pub fn vec(&self, i: usize) -> &[f32] {
        let off = i * self.dim;
        &self.data[off..off + self.dim]
    }

    /// Borrow a query vector.
    #[inline]
    pub fn query(&self, qi: usize) -> &[f32] {
        let off = qi * self.dim;
        &self.queries[off..off + self.dim]
    }
}

fn sample_centers(rng: &mut ChaCha20Rng, k: usize, dim: usize) -> Vec<f32> {
    // Centers on a scaled hypercube — well-separated relative to sigma.
    let mut out = vec![0.0f32; k * dim];
    for i in 0..k {
        for d in 0..dim {
            out[i * dim + d] = rng.gen_range(-5.0f32..5.0);
        }
    }
    out
}

fn zipf_weights(k: usize, s: f64) -> Vec<f64> {
    (1..=k).map(|i| 1.0 / (i as f64).powf(s)).collect()
}

#[inline]
fn rand_normal(rng: &mut ChaCha20Rng) -> f32 {
    // Box-Muller — one draw per call is fine for the sizes we test.
    let u1: f32 = rng.gen_range(1e-7f32..1.0);
    let u2: f32 = rng.gen_range(0.0f32..1.0);
    (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn seeded_is_deterministic() {
        let spec = DatasetSpec {
            n: 1000,
            q: 32,
            dim: 16,
            ..Default::default()
        };
        let a = Dataset::synthesize(&spec);
        let b = Dataset::synthesize(&spec);
        assert_eq!(a.data, b.data);
        assert_eq!(a.queries, b.queries);
        assert_eq!(a.true_labels, b.true_labels);
    }

    #[test]
    fn true_labels_follow_skew() {
        let spec = DatasetSpec {
            n: 5000,
            q: 10,
            dim: 8,
            true_clusters: 16,
            skew: 1.5,
            ..Default::default()
        };
        let ds = Dataset::synthesize(&spec);
        let mut counts = vec![0u32; spec.true_clusters];
        for &l in &ds.true_labels {
            counts[l as usize] += 1;
        }
        // Heavy-head Zipf: the top cluster should carry > 2x the median.
        let mut sorted = counts.clone();
        sorted.sort_unstable();
        let median = sorted[sorted.len() / 2];
        let max = *sorted.last().unwrap();
        assert!(max as f64 > 2.0 * median as f64, "max={max} median={median}");
    }
}
