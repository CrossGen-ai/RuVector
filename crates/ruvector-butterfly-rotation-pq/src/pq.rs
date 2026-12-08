//! Minimal Product Quantizer over an optionally-rotated space.

use rand::seq::SliceRandom;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;

use crate::butterfly::Butterfly;

#[derive(Clone, Debug)]
pub struct PqConfig {
    /// Original dimension (must be a power of two and divisible by `m`).
    pub dim: usize,
    /// Number of subspaces.
    pub m: usize,
    /// Codebook size per subspace (typically 256).
    pub k: usize,
    /// Lloyd's iterations during training.
    pub iters: usize,
    /// Seed for codebook init and rotation.
    pub seed: u64,
}

pub struct ProductQuantizer {
    pub cfg: PqConfig,
    pub rotation: Butterfly,
    /// Codebooks laid out as `[m][k][dsub]`.
    pub codebooks: Vec<Vec<Vec<f32>>>,
    dsub: usize,
}

impl ProductQuantizer {
    /// Train on `train` (`n_train` x `dim` row-major), applying `rotation` first.
    pub fn train(train: &[f32], n_train: usize, cfg: PqConfig, rotation: Butterfly) -> Self {
        assert_eq!(train.len(), n_train * cfg.dim);
        assert_eq!(cfg.dim % cfg.m, 0, "dim must divide m");
        let dsub = cfg.dim / cfg.m;

        // Rotate training set up front.
        let rotated = rotation.apply_batch(train, n_train);

        let mut codebooks: Vec<Vec<Vec<f32>>> = Vec::with_capacity(cfg.m);
        let mut rng = ChaCha8Rng::seed_from_u64(cfg.seed);

        for sub in 0..cfg.m {
            // Collect sub-vectors.
            let mut subvecs: Vec<Vec<f32>> = Vec::with_capacity(n_train);
            for i in 0..n_train {
                let start = i * cfg.dim + sub * dsub;
                subvecs.push(rotated[start..start + dsub].to_vec());
            }
            // k-means++ init via random sampling.
            let mut idxs: Vec<usize> = (0..n_train).collect();
            idxs.shuffle(&mut rng);
            let mut centroids: Vec<Vec<f32>> = idxs
                .iter()
                .take(cfg.k)
                .map(|&i| subvecs[i].clone())
                .collect();
            // Pad if n_train < k.
            while centroids.len() < cfg.k {
                let mut c = vec![0f32; dsub];
                for v in &mut c {
                    *v = rng.gen_range(-1.0..1.0);
                }
                centroids.push(c);
            }
            // Lloyd's.
            for _ in 0..cfg.iters {
                let mut sums: Vec<Vec<f32>> = vec![vec![0.0; dsub]; cfg.k];
                let mut counts: Vec<usize> = vec![0; cfg.k];
                for v in &subvecs {
                    let a = argmin_centroid(v, &centroids);
                    counts[a] += 1;
                    for j in 0..dsub {
                        sums[a][j] += v[j];
                    }
                }
                for c in 0..cfg.k {
                    if counts[c] > 0 {
                        for j in 0..dsub {
                            centroids[c][j] = sums[c][j] / counts[c] as f32;
                        }
                    }
                }
            }
            codebooks.push(centroids);
        }

        ProductQuantizer { cfg, rotation, codebooks, dsub }
    }

    /// Encode a single vector into `m` code bytes (requires k <= 256).
    pub fn encode(&self, x: &[f32]) -> Vec<u8> {
        assert_eq!(x.len(), self.cfg.dim);
        assert!(self.cfg.k <= 256);
        let mut rot = x.to_vec();
        self.rotation.apply(&mut rot);
        let mut codes = Vec::with_capacity(self.cfg.m);
        for sub in 0..self.cfg.m {
            let seg = &rot[sub * self.dsub..(sub + 1) * self.dsub];
            codes.push(argmin_centroid(seg, &self.codebooks[sub]) as u8);
        }
        codes
    }

    /// Encode a batch (n x dim) → n*m code bytes.
    pub fn encode_batch(&self, xs: &[f32], n: usize) -> Vec<u8> {
        let mut out = Vec::with_capacity(n * self.cfg.m);
        for i in 0..n {
            let row = &xs[i * self.cfg.dim..(i + 1) * self.cfg.dim];
            out.extend_from_slice(&self.encode(row));
        }
        out
    }

    /// Build the per-query distance lookup table: `[m][k]`, with squared L2 of
    /// `(query_subvec - centroid)`. Query is rotated first.
    pub fn compute_lut(&self, query: &[f32]) -> Vec<Vec<f32>> {
        assert_eq!(query.len(), self.cfg.dim);
        let mut rot = query.to_vec();
        self.rotation.apply(&mut rot);
        let mut lut = Vec::with_capacity(self.cfg.m);
        for sub in 0..self.cfg.m {
            let qseg = &rot[sub * self.dsub..(sub + 1) * self.dsub];
            let mut row = Vec::with_capacity(self.cfg.k);
            for c in 0..self.cfg.k {
                let d = l2sq(qseg, &self.codebooks[sub][c]);
                row.push(d);
            }
            lut.push(row);
        }
        lut
    }

    /// Asymmetric distance from LUT: sum per-subspace centroid distances.
    pub fn adc(&self, lut: &[Vec<f32>], codes: &[u8]) -> f32 {
        let mut s = 0.0;
        for sub in 0..self.cfg.m {
            s += lut[sub][codes[sub] as usize];
        }
        s
    }

    /// Estimated memory per vector (code bytes).
    pub fn bytes_per_vec(&self) -> usize {
        self.cfg.m
    }
}

fn l2sq(a: &[f32], b: &[f32]) -> f32 {
    let mut s = 0f32;
    for i in 0..a.len() {
        let d = a[i] - b[i];
        s += d * d;
    }
    s
}

fn argmin_centroid(v: &[f32], cents: &[Vec<f32>]) -> usize {
    let mut best = 0usize;
    let mut best_d = f32::INFINITY;
    for (i, c) in cents.iter().enumerate() {
        let d = l2sq(v, c);
        if d < best_d {
            best_d = d;
            best = i;
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::butterfly::RotationKind;

    #[test]
    fn pq_end_to_end() {
        let dim = 32;
        let n = 200;
        let mut data = Vec::with_capacity(n * dim);
        for i in 0..n {
            for j in 0..dim {
                data.push(((i * 7 + j * 13) as f32 * 0.01).sin());
            }
        }
        let cfg = PqConfig { dim, m: 4, k: 16, iters: 10, seed: 1 };
        let rot = Butterfly::new(dim, RotationKind::Butterfly, 1);
        let pq = ProductQuantizer::train(&data, n, cfg, rot);
        let codes = pq.encode_batch(&data, n);
        assert_eq!(codes.len(), n * 4);
        let query: Vec<f32> = (0..dim).map(|j| (j as f32 * 0.02).cos()).collect();
        let lut = pq.compute_lut(&query);
        let d0 = pq.adc(&lut, &codes[0..4]);
        assert!(d0.is_finite());
    }
}
