//! Minimal IVF index with per-dimension 8-bit scalar-quantized residuals.
//!
//! Build: k-means++ on a sample, assign every base vector to its nearest
//! centroid, store the residual `x - c` as int8 after per-centroid min/max
//! quantization. Query: pick top-P closest centroids, compute ADC-style
//! estimated squared L2 by dequantizing residuals on the fly.
//!
//! This is an intentionally small, honest backend — the point of the
//! crate is the shortlist policy, not state-of-the-art coarse quantizer.

use crate::synth::sq_l2;
use rand::prelude::*;
use rand_chacha::ChaCha12Rng;

#[derive(Debug, Clone)]
pub struct Query<'a> {
    pub vec: &'a [f32],
    pub n_probe: usize,
}

#[derive(Debug, Clone, Copy)]
pub struct Candidate {
    pub id: u32,
    /// ADC-estimated squared L2 (from quantized residual).
    pub est_sq: f32,
}

pub struct IvfSq {
    pub dim: usize,
    pub centroids: Vec<Vec<f32>>,
    pub postings: Vec<Vec<u32>>,
    /// Flat int8 residuals, indexed by base id.
    pub res_i8: Vec<Vec<i8>>,
    /// Per-centroid residual scale (max-abs).
    pub res_scale: Vec<f32>,
    pub base_ref: Vec<Vec<f32>>,
}

impl IvfSq {
    pub fn build(base: Vec<Vec<f32>>, n_centroids: usize, seed: u64) -> Self {
        assert!(!base.is_empty());
        let dim = base[0].len();
        let centroids = kmeanspp(&base, n_centroids, seed);

        let mut postings: Vec<Vec<u32>> = vec![Vec::new(); n_centroids];
        let mut assignments: Vec<usize> = Vec::with_capacity(base.len());
        for (i, v) in base.iter().enumerate() {
            let (c, _) = nearest_centroid(&centroids, v);
            postings[c].push(i as u32);
            assignments.push(c);
        }

        // Per-centroid residual scale (max |x_i| across dims and members).
        let mut res_scale = vec![0.0_f32; n_centroids];
        for (i, v) in base.iter().enumerate() {
            let c = assignments[i];
            for d in 0..dim {
                let r = (v[d] - centroids[c][d]).abs();
                if r > res_scale[c] {
                    res_scale[c] = r;
                }
            }
        }
        for s in res_scale.iter_mut() {
            if *s < 1e-6 {
                *s = 1e-6;
            }
        }

        // Quantize residuals to int8 symmetric per centroid.
        let mut res_i8: Vec<Vec<i8>> = Vec::with_capacity(base.len());
        for (i, v) in base.iter().enumerate() {
            let c = assignments[i];
            let scale = res_scale[c];
            let row: Vec<i8> = (0..dim)
                .map(|d| {
                    let r = (v[d] - centroids[c][d]) / scale * 127.0;
                    r.round().clamp(-127.0, 127.0) as i8
                })
                .collect();
            res_i8.push(row);
        }

        Self {
            dim,
            centroids,
            postings,
            res_i8,
            res_scale,
            base_ref: base,
        }
    }

    /// Scan probed postings and return candidates sorted by ADC-estimated
    /// squared L2, ascending.
    pub fn search_adc(&self, q: &Query) -> Vec<Candidate> {
        // Rank centroids.
        let mut c_scored: Vec<(usize, f32)> = self
            .centroids
            .iter()
            .enumerate()
            .map(|(i, c)| (i, sq_l2(c, q.vec)))
            .collect();
        let nth = q.n_probe.min(c_scored.len() - 1);
        c_scored.select_nth_unstable_by(nth, |a, b| a.1.partial_cmp(&b.1).unwrap());
        c_scored.truncate(q.n_probe);

        let mut out: Vec<Candidate> = Vec::with_capacity(1024);
        for (c_id, _) in c_scored {
            let scale = self.res_scale[c_id];
            let centroid = &self.centroids[c_id];
            for &id in &self.postings[c_id] {
                let row = &self.res_i8[id as usize];
                // ADC estimate: || q - (c + dequant(row)) ||^2
                let mut s = 0.0_f32;
                let inv = scale / 127.0;
                for d in 0..self.dim {
                    let r = row[d] as f32 * inv;
                    let diff = q.vec[d] - (centroid[d] + r);
                    s += diff * diff;
                }
                out.push(Candidate { id, est_sq: s });
            }
        }
        out.sort_unstable_by(|a, b| a.est_sq.partial_cmp(&b.est_sq).unwrap());
        out
    }

    /// Exact squared L2 against the reference base vector (used during rerank
    /// and during calibration).
    #[inline]
    pub fn exact_sq(&self, id: u32, q: &[f32]) -> f32 {
        sq_l2(&self.base_ref[id as usize], q)
    }
}

fn nearest_centroid(cs: &[Vec<f32>], v: &[f32]) -> (usize, f32) {
    let mut best = (0, f32::INFINITY);
    for (i, c) in cs.iter().enumerate() {
        let d = sq_l2(c, v);
        if d < best.1 {
            best = (i, d);
        }
    }
    best
}

/// Lightweight k-means++ seed + 5 Lloyd iterations on a random subsample.
fn kmeanspp(base: &[Vec<f32>], k: usize, seed: u64) -> Vec<Vec<f32>> {
    let dim = base[0].len();
    let mut rng = ChaCha12Rng::seed_from_u64(seed);

    let sample_n = (base.len().min(10_000)).max(k * 20);
    let sample: Vec<&Vec<f32>> = base.choose_multiple(&mut rng, sample_n).collect();

    let mut centers: Vec<Vec<f32>> = Vec::with_capacity(k);
    centers.push(sample[rng.gen_range(0..sample.len())].clone());
    while centers.len() < k {
        let dists: Vec<f32> = sample
            .iter()
            .map(|v| {
                centers
                    .iter()
                    .map(|c| sq_l2(c, v))
                    .fold(f32::INFINITY, f32::min)
            })
            .collect();
        let sum: f32 = dists.iter().sum();
        if sum < 1e-12 {
            centers.push(sample[rng.gen_range(0..sample.len())].clone());
            continue;
        }
        let t: f32 = rng.gen_range(0.0..sum);
        let mut acc = 0.0_f32;
        let mut picked = 0usize;
        for (i, d) in dists.iter().enumerate() {
            acc += *d;
            if acc >= t {
                picked = i;
                break;
            }
        }
        centers.push(sample[picked].clone());
    }

    for _ in 0..5 {
        let mut sums: Vec<Vec<f32>> = vec![vec![0.0; dim]; k];
        let mut counts = vec![0usize; k];
        for v in &sample {
            let (c, _) = nearest_centroid(&centers, v);
            for d in 0..dim {
                sums[c][d] += v[d];
            }
            counts[c] += 1;
        }
        for i in 0..k {
            if counts[i] > 0 {
                let inv = 1.0 / counts[i] as f32;
                for d in 0..dim {
                    centers[i][d] = sums[i][d] * inv;
                }
            }
        }
    }
    centers
}
