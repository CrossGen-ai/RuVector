//! Synthetic MRL-style dataset generation.
//!
//! Real MRL-trained embeddings concentrate information in early dimensions:
//! the first `p` of `d` dimensions already capture most of the similarity
//! signal. We mimic this by drawing vectors from a multivariate Gaussian
//! whose per-dimension variance decays along the index:
//!
//!   var(dim i) = base^(i / d),  base ∈ (0, 1]
//!
//! With `base = 0.05` and `d = 768`, the first 128 dimensions carry roughly
//! 40 % of total energy — a reasonable qualitative match for published MRL
//! ablations (Kusupati et al., NeurIPS 2022) where an 8× truncated prefix
//! of a Matryoshka-trained embedding recovers 95 %+ of full-rank recall.
//! The exact numbers depend heavily on training data; this corpus is
//! intended as a controllable stand-in for the algorithmic study, not as
//! a replacement for measurement on the caller's own embeddings.

use rand::SeedableRng;
use rand_chacha::ChaCha12Rng;
use rand_distr::{Distribution, Normal};

use crate::l2_normalize;

/// A synthetic MRL-like corpus: `n` L2-normalized vectors of dimension `d`,
/// generated with exponentially decaying per-dim variance.
pub struct MrlDataset {
    pub d: usize,
    pub n: usize,
    pub vectors: Vec<f32>, // row-major, len = n * d
}

impl MrlDataset {
    #[inline]
    pub fn row(&self, i: usize) -> &[f32] {
        &self.vectors[i * self.d..(i + 1) * self.d]
    }

    /// Fraction of total squared energy captured by the first `p` dims,
    /// averaged across all rows. Useful sanity check that the corpus is
    /// actually Matryoshka-like.
    pub fn prefix_energy(&self, p: usize) -> f32 {
        assert!(p <= self.d);
        let mut prefix = 0.0f64;
        let mut total = 0.0f64;
        for i in 0..self.n {
            let r = self.row(i);
            for (j, x) in r.iter().enumerate() {
                let e = (*x as f64) * (*x as f64);
                total += e;
                if j < p {
                    prefix += e;
                }
            }
        }
        (prefix / total) as f32
    }
}

/// Build a synthetic Matryoshka-style corpus.
///
/// * `n` — number of vectors.
/// * `d` — full dimensionality (e.g. 768).
/// * `base` — variance ratio between the last and first dim.
///   Smaller `base` concentrates more energy in the prefix.
/// * `seed` — RNG seed.
pub fn generate_mrl_dataset(n: usize, d: usize, base: f32, seed: u64) -> MrlDataset {
    assert!(d > 0);
    assert!((0.001..=1.0).contains(&base));

    // Per-dimension standard deviation.
    let stds: Vec<f32> = (0..d)
        .map(|i| {
            let frac = i as f32 / d as f32;
            base.powf(frac).sqrt()
        })
        .collect();

    let mut rng = ChaCha12Rng::seed_from_u64(seed);
    let n01 = Normal::new(0.0f32, 1.0f32).unwrap();

    let mut vectors = vec![0.0f32; n * d];
    for i in 0..n {
        let row = &mut vectors[i * d..(i + 1) * d];
        for j in 0..d {
            row[j] = n01.sample(&mut rng) * stds[j];
        }
        l2_normalize(row);
    }

    MrlDataset { d, n, vectors }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dataset_shape_matches() {
        let ds = generate_mrl_dataset(32, 128, 0.25, 1);
        assert_eq!(ds.n, 32);
        assert_eq!(ds.d, 128);
        assert_eq!(ds.vectors.len(), 32 * 128);
    }

    #[test]
    fn vectors_are_unit_norm() {
        let ds = generate_mrl_dataset(16, 256, 0.25, 7);
        for i in 0..ds.n {
            let r = ds.row(i);
            let n2: f32 = r.iter().map(|x| x * x).sum();
            assert!((n2 - 1.0).abs() < 1e-4, "row {} norm^2 = {}", i, n2);
        }
    }

    #[test]
    fn prefix_carries_most_of_energy() {
        // Aggressive decay (base=0.01) so first 128/768 dims dominate.
        let ds = generate_mrl_dataset(512, 768, 0.01, 42);
        let e = ds.prefix_energy(128);
        assert!(e > 0.45, "expected prefix energy > 0.45, got {}", e);
        assert!(e < 0.95, "expected prefix energy < 0.95, got {}", e);
    }

    #[test]
    fn different_seeds_give_different_data() {
        let a = generate_mrl_dataset(8, 64, 0.25, 1);
        let b = generate_mrl_dataset(8, 64, 0.25, 2);
        let differs = a.vectors.iter().zip(b.vectors.iter()).any(|(x, y)| x != y);
        assert!(differs);
    }
}
