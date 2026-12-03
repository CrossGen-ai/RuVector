//! Baseline scalar quantizers used for apples-to-apples comparison with TCQ.

/// Uniform K-level scalar quantizer over a symmetric range [-r, r].
#[derive(Clone, Debug)]
pub struct UniformSq {
    pub levels: u32,
    pub range: f32,
}

impl UniformSq {
    pub fn new(levels: u32, range: f32) -> Self {
        assert!(levels >= 2, "need at least 2 levels");
        Self { levels, range }
    }

    /// Fit `range` as a multiple of sigma that minimizes MSE on `data`
    /// across the simple sweep of scales {1.0..=4.0, step 0.25}.
    pub fn fit(levels: u32, data: &[f32]) -> Self {
        let sigma = standard_deviation(data).max(1e-12);
        let mut best = Self::new(levels, sigma);
        let mut best_mse = f64::INFINITY;
        let mut scale = 1.0f32;
        while scale <= 4.0 {
            let q = Self::new(levels, sigma * scale);
            let mut sum = 0.0f64;
            for &x in data {
                let r = q.reconstruct(q.quantize(x));
                let d = (x - r) as f64;
                sum += d * d;
            }
            let m = sum / data.len() as f64;
            if m < best_mse {
                best_mse = m;
                best = q;
            }
            scale += 0.25;
        }
        best
    }

    #[inline]
    pub fn quantize(&self, x: f32) -> u32 {
        let l = self.levels as f32;
        let step = (2.0 * self.range) / l;
        let shifted = x + self.range;
        let idx = (shifted / step).floor();
        idx.clamp(0.0, l - 1.0) as u32
    }

    #[inline]
    pub fn reconstruct(&self, code: u32) -> f32 {
        let l = self.levels as f32;
        let step = (2.0 * self.range) / l;
        -self.range + (code as f32 + 0.5) * step
    }
}

/// Classic 1-bit scalar quantizer: sign(x) * delta.
#[derive(Clone, Debug)]
pub struct BinarySq {
    pub delta: f32,
}

impl BinarySq {
    pub fn new(delta: f32) -> Self {
        Self { delta }
    }

    /// Fit delta = mean(|x|), the MMSE reconstruction for a 1-bit
    /// sign quantizer on zero-mean data.
    pub fn fit(data: &[f32]) -> Self {
        let mut s = 0.0f64;
        for &x in data {
            s += x.abs() as f64;
        }
        let delta = (s / data.len() as f64) as f32;
        Self { delta: delta.max(1e-12) }
    }

    #[inline]
    pub fn encode(&self, x: f32) -> u8 {
        if x >= 0.0 { 1 } else { 0 }
    }

    #[inline]
    pub fn decode(&self, b: u8) -> f32 {
        if b == 1 { self.delta } else { -self.delta }
    }
}

pub(crate) fn standard_deviation(x: &[f32]) -> f32 {
    let n = x.len() as f64;
    if n == 0.0 {
        return 0.0;
    }
    let mean = x.iter().map(|&v| v as f64).sum::<f64>() / n;
    let var = x.iter().map(|&v| {
        let d = v as f64 - mean;
        d * d
    }).sum::<f64>() / n;
    var.sqrt() as f32
}
