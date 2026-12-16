//! Baseline scalar quantizers for comparison against EBSQ.

use crate::Quantizer;

// ---------------------------------------------------------------------------
// Uniform-range SQ baseline
// ---------------------------------------------------------------------------

/// Uniform scalar quantizer: fixed [min,max] per dim, equal-width bins.
#[derive(Clone, Debug)]
pub struct UniformSq {
    d: usize,
    levels: usize,
    lo: Vec<f32>,
    step: Vec<f32>,
}

impl Quantizer for UniformSq {
    fn fit(d: usize, data: &[f32], levels: usize) -> Self {
        assert!(levels <= 256);
        let n = data.len() / d;
        let mut lo = vec![f32::INFINITY; d];
        let mut hi = vec![f32::NEG_INFINITY; d];
        for row in 0..n {
            for dim in 0..d {
                let x = data[row * d + dim];
                if x < lo[dim] { lo[dim] = x; }
                if x > hi[dim] { hi[dim] = x; }
            }
        }
        let mut step = vec![0f32; d];
        for dim in 0..d {
            let rng = (hi[dim] - lo[dim]).max(f32::EPSILON);
            step[dim] = rng / levels as f32;
        }
        Self { d, levels, lo, step }
    }

    fn encode(&self, v: &[f32], out: &mut [u8]) {
        for dim in 0..self.d {
            let c = ((v[dim] - self.lo[dim]) / self.step[dim]).floor();
            let c = c.clamp(0.0, (self.levels - 1) as f32) as u8;
            out[dim] = c;
        }
    }

    fn decode(&self, code: &[u8], out: &mut [f32]) {
        for dim in 0..self.d {
            out[dim] = self.lo[dim] + (code[dim] as f32 + 0.5) * self.step[dim];
        }
    }
    fn dim(&self) -> usize { self.d }
    fn encoded_len(&self) -> usize { self.d }
}

// ---------------------------------------------------------------------------
// Lloyd-Max 1D SQ baseline
// ---------------------------------------------------------------------------

/// Lloyd-Max quantizer per dim: iterative k-means on 1D sample, 25 iters.
#[derive(Clone, Debug)]
pub struct LloydMaxSq {
    d: usize,
    levels: usize,
    levels_vals: Vec<f32>,
}

impl Quantizer for LloydMaxSq {
    fn fit(d: usize, data: &[f32], levels: usize) -> Self {
        assert!(levels <= 256);
        let n = data.len() / d;
        let mut out = vec![0f32; d * levels];
        let iters = 25;
        let mut col = Vec::<f32>::with_capacity(n);
        for dim in 0..d {
            col.clear();
            for row in 0..n { col.push(data[row * d + dim]); }
            col.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            let lo = col[0];
            let hi = col[n - 1];
            for l in 0..levels {
                out[dim * levels + l] = lo + (hi - lo) * (l as f32 + 0.5) / levels as f32;
            }
            for _ in 0..iters {
                let mut sum = vec![0f64; levels];
                let mut cnt = vec![0u64; levels];
                let mut bounds = vec![f32::NEG_INFINITY; levels + 1];
                bounds[0] = f32::NEG_INFINITY;
                bounds[levels] = f32::INFINITY;
                for l in 1..levels {
                    bounds[l] = 0.5 * (out[dim * levels + l - 1] + out[dim * levels + l]);
                }
                for &x in &col {
                    let bin = bounds.partition_point(|&b| b <= x).saturating_sub(1).min(levels - 1);
                    sum[bin] += x as f64;
                    cnt[bin] += 1;
                }
                for l in 0..levels {
                    if cnt[l] > 0 {
                        out[dim * levels + l] = (sum[l] / cnt[l] as f64) as f32;
                    }
                }
            }
        }
        Self { d, levels, levels_vals: out }
    }

    fn encode(&self, v: &[f32], out: &mut [u8]) {
        for dim in 0..self.d {
            let base = dim * self.levels;
            let levels = &self.levels_vals[base..base + self.levels];
            let mut best = 0usize;
            let mut best_e = f32::INFINITY;
            for (i, &c) in levels.iter().enumerate() {
                let e = (v[dim] - c).abs();
                if e < best_e { best_e = e; best = i; }
            }
            out[dim] = best as u8;
        }
    }

    fn decode(&self, code: &[u8], out: &mut [f32]) {
        for dim in 0..self.d {
            out[dim] = self.levels_vals[dim * self.levels + code[dim] as usize];
        }
    }
    fn dim(&self) -> usize { self.d }
    fn encoded_len(&self) -> usize { self.d }
}
