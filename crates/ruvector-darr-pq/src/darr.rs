//! Per-posting dominant-axis extraction (power iteration on residuals), plus
//! 1-byte quantization of each vector's exact projection onto that axis.
//!
//! The dominant direction v_P approximates the leading eigenvector of
//!     C_P = (1/|P|) sum_{x in P} r_x r_x^T
//! where r_x = x - c_P.  Power iteration with 8 steps is enough on realistic
//! residual spectra.

use crate::{dot, ivf::Posting};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

#[derive(Clone)]
pub struct DarrPosting {
    /// Unit dominant-axis direction, dim-dimensional.
    pub v: Vec<f32>,
    /// Range used for quantization: min projection, max projection.
    pub pmin: f32,
    pub pmax: f32,
    /// Per-vector 8-bit quantized projection, parallel to posting.ids.
    pub quant: Vec<u8>,
}

pub struct DarrStats {
    pub avg_projection_range: f32,
    pub n_postings: usize,
}

/// Build DARR sidecar for every posting of an IVF index.
///
/// `residuals_by_vec[i*dim..i*dim+dim]` holds x_i - c_{assignment[i]}.
pub fn build(
    residuals_by_vec: &[f32],
    dim: usize,
    postings: &[Posting],
    power_iters: usize,
    seed: u64,
) -> (Vec<DarrPosting>, DarrStats) {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut out = Vec::with_capacity(postings.len());
    let mut range_sum = 0.0f64;
    for p in postings {
        let k = p.ids.len();
        if k == 0 {
            out.push(DarrPosting {
                v: vec![0.0; dim],
                pmin: 0.0,
                pmax: 0.0,
                quant: vec![],
            });
            continue;
        }
        // Initialize v as the normalized first residual if available, else random.
        let mut v = vec![0.0f32; dim];
        if k > 0 {
            let id = p.ids[0] as usize;
            v.copy_from_slice(&residuals_by_vec[id * dim..(id + 1) * dim]);
        }
        normalize_or_random(&mut v, &mut rng);
        // Power iteration: v <- (1/k) sum_i (r_i . v) r_i, then normalize.
        for _ in 0..power_iters {
            let mut acc = vec![0.0f32; dim];
            for &id in &p.ids {
                let r = &residuals_by_vec[id as usize * dim..(id as usize + 1) * dim];
                let s = dot(r, &v);
                for j in 0..dim {
                    acc[j] += s * r[j];
                }
            }
            v = acc;
            normalize_or_random(&mut v, &mut rng);
        }
        // Compute projections of each vector's residual onto v.
        let mut proj: Vec<f32> = Vec::with_capacity(k);
        for &id in &p.ids {
            let r = &residuals_by_vec[id as usize * dim..(id as usize + 1) * dim];
            proj.push(dot(r, &v));
        }
        // Quantize to u8 across [pmin, pmax].
        let (pmin, pmax) = minmax(&proj);
        let span = (pmax - pmin).max(1e-12);
        range_sum += span as f64;
        let quant: Vec<u8> = proj
            .iter()
            .map(|&p| {
                let x = ((p - pmin) / span * 255.0).round();
                x.clamp(0.0, 255.0) as u8
            })
            .collect();
        out.push(DarrPosting {
            v,
            pmin,
            pmax,
            quant,
        });
    }
    let stats = DarrStats {
        avg_projection_range: (range_sum / postings.len().max(1) as f64) as f32,
        n_postings: postings.len(),
    };
    (out, stats)
}

/// Build the parallel per-posting residual-norm-squared sidecar for V1 (norm-augmented).
pub fn build_residual_norms(
    residuals_by_vec: &[f32],
    dim: usize,
    postings: &[Posting],
) -> Vec<NormPosting> {
    let mut out = Vec::with_capacity(postings.len());
    for p in postings {
        let k = p.ids.len();
        let mut norms: Vec<f32> = Vec::with_capacity(k);
        for &id in &p.ids {
            let r = &residuals_by_vec[id as usize * dim..(id as usize + 1) * dim];
            let mut s = 0.0f32;
            for j in 0..dim {
                s += r[j] * r[j];
            }
            norms.push(s);
        }
        let (nmin, nmax) = minmax(&norms);
        let span = (nmax - nmin).max(1e-12);
        let quant: Vec<u8> = norms
            .iter()
            .map(|&n| ((n - nmin) / span * 255.0).round().clamp(0.0, 255.0) as u8)
            .collect();
        out.push(NormPosting {
            nmin,
            nmax,
            quant,
        });
    }
    out
}

#[derive(Clone)]
pub struct NormPosting {
    pub nmin: f32,
    pub nmax: f32,
    pub quant: Vec<u8>,
}

fn normalize_or_random(v: &mut [f32], rng: &mut ChaCha8Rng) {
    use rand::Rng;
    let n: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    if n > 1e-12 {
        for x in v.iter_mut() {
            *x /= n;
        }
    } else {
        for x in v.iter_mut() {
            *x = rng.gen::<f32>() - 0.5;
        }
        let n: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-12);
        for x in v.iter_mut() {
            *x /= n;
        }
    }
}

fn minmax(xs: &[f32]) -> (f32, f32) {
    let mut lo = f32::MAX;
    let mut hi = f32::MIN;
    for &x in xs {
        if x < lo {
            lo = x;
        }
        if x > hi {
            hi = x;
        }
    }
    if lo == f32::MAX {
        (0.0, 0.0)
    } else {
        (lo, hi)
    }
}

impl DarrPosting {
    /// Dequantize the i-th projection back to f32.
    #[inline]
    pub fn deq(&self, i: usize) -> f32 {
        let span = (self.pmax - self.pmin).max(1e-12);
        self.pmin + (self.quant[i] as f32) * span / 255.0
    }
}

impl NormPosting {
    #[inline]
    pub fn deq(&self, i: usize) -> f32 {
        let span = (self.nmax - self.nmin).max(1e-12);
        self.nmin + (self.quant[i] as f32) * span / 255.0
    }
}
