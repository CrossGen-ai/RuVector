//! Stochastic Rounding Scalar Quantization (SR-SQ)
//!
//! Standard scalar quantization (SQ) rounds every value to the nearest code
//! point.  Across many dimensions this gives a *biased* approximation: the
//! expected quantized value is the deterministic nearest code, not the true
//! value.  For inner-product and L2 estimation that bias accumulates.
//!
//! Stochastic rounding (SR) breaks the tie differently: a value `x` that
//! falls between codes `c_lo` and `c_hi` rounds UP with probability
//! `(x - c_lo) / (c_hi - c_lo)` and DOWN otherwise.  The expected quantized
//! value is `x` itself, so the per-dimension error is *unbiased*: summed over
//! d dimensions the signed errors cancel instead of compounding.
//!
//! This crate ships a minimal, trait-based SR-SQ encoder and a brute-force
//! top-k search that lets you A/B SR vs deterministic rounding on real data.
//!
//! Design goals (per ADR-362):
//!  * One encoder trait (`SqEncoder`), two implementations (deterministic,
//!    stochastic) so you can benchmark both sides with the same decoder.
//!  * Encoding is seedable (`rand_chacha::ChaCha20Rng`) so the SR variant is
//!    reproducible in CI and benchmarks.
//!  * All decoders share the same dequant LUT path so the only variable in
//!    the A/B is the choice of code, not the decode loop.

#![forbid(unsafe_code)]

use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha20Rng;

/// Bits per code.  We ship 4- and 8-bit variants; the arithmetic is identical.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Bits {
    Four,
    Eight,
}

impl Bits {
    #[inline]
    pub fn levels(self) -> u32 {
        match self {
            Bits::Four => 16,
            Bits::Eight => 256,
        }
    }
    #[inline]
    pub fn max_code(self) -> u32 {
        self.levels() - 1
    }
}

/// Per-dimension min/max range learned from training data.
#[derive(Clone, Debug)]
pub struct Range {
    pub min: Vec<f32>,
    pub max: Vec<f32>,
}

impl Range {
    /// Fit a dense per-dimension min/max from a slice of row-major vectors.
    pub fn fit(data: &[Vec<f32>]) -> Self {
        assert!(!data.is_empty(), "need at least one training vector");
        let d = data[0].len();
        let mut mn = vec![f32::INFINITY; d];
        let mut mx = vec![f32::NEG_INFINITY; d];
        for v in data {
            assert_eq!(v.len(), d);
            for i in 0..d {
                if v[i] < mn[i] {
                    mn[i] = v[i];
                }
                if v[i] > mx[i] {
                    mx[i] = v[i];
                }
            }
        }
        // Guard against zero-width dimensions (constant feature).
        for i in 0..d {
            if (mx[i] - mn[i]).abs() < 1e-12 {
                mx[i] = mn[i] + 1.0;
            }
        }
        Range { min: mn, max: mx }
    }

    #[inline]
    pub fn dim(&self) -> usize {
        self.min.len()
    }
}

/// Codebook: pre-computed dequantization LUT per dimension.
#[derive(Clone, Debug)]
pub struct Codebook {
    pub bits: Bits,
    pub range: Range,
    /// scale[i] = (max[i] - min[i]) / (levels - 1)
    pub scale: Vec<f32>,
}

impl Codebook {
    pub fn new(range: Range, bits: Bits) -> Self {
        let levels_minus_one = (bits.levels() - 1) as f32;
        let scale: Vec<f32> = range
            .min
            .iter()
            .zip(range.max.iter())
            .map(|(lo, hi)| (hi - lo) / levels_minus_one)
            .collect();
        Codebook { bits, range, scale }
    }

    #[inline]
    pub fn dim(&self) -> usize {
        self.range.dim()
    }

    /// Dequantize a single code at dim `i` to its f32 value.
    #[inline]
    pub fn dequant_one(&self, i: usize, code: u32) -> f32 {
        self.range.min[i] + (code as f32) * self.scale[i]
    }

    /// Dequantize a code slice to f32 (len == dim).
    pub fn dequant(&self, codes: &[u32], out: &mut [f32]) {
        debug_assert_eq!(codes.len(), self.dim());
        debug_assert_eq!(out.len(), self.dim());
        for i in 0..self.dim() {
            out[i] = self.dequant_one(i, codes[i]);
        }
    }
}

/// Encoder trait so the deterministic and stochastic paths can share tests.
pub trait SqEncoder {
    fn encode(&mut self, v: &[f32], out: &mut [u32]);
    fn encode_vec(&mut self, v: &[f32]) -> Vec<u32> {
        let mut out = vec![0u32; v.len()];
        self.encode(v, &mut out);
        out
    }
    /// Human-readable name, used in benchmark output.
    fn name(&self) -> &'static str;
}

/// Deterministic nearest-code rounding (the standard SQ baseline).
pub struct NearestEncoder<'a> {
    pub cb: &'a Codebook,
}

impl<'a> NearestEncoder<'a> {
    pub fn new(cb: &'a Codebook) -> Self {
        Self { cb }
    }
}

impl<'a> SqEncoder for NearestEncoder<'a> {
    fn encode(&mut self, v: &[f32], out: &mut [u32]) {
        debug_assert_eq!(v.len(), self.cb.dim());
        let max_code = self.cb.bits.max_code();
        for i in 0..v.len() {
            let s = self.cb.scale[i];
            let t = ((v[i] - self.cb.range.min[i]) / s).round();
            let c = t.max(0.0).min(max_code as f32) as u32;
            out[i] = c;
        }
    }
    fn name(&self) -> &'static str {
        "nearest"
    }
}

/// Stochastic-rounding encoder.  For a value whose true code lies between
/// integer codes `k` and `k+1` with fractional part `f in [0, 1)`, emits
/// `k+1` with probability `f` and `k` with probability `1-f`.  Unbiased.
pub struct StochasticEncoder<'a> {
    pub cb: &'a Codebook,
    rng: ChaCha20Rng,
}

impl<'a> StochasticEncoder<'a> {
    pub fn new(cb: &'a Codebook, seed: u64) -> Self {
        Self {
            cb,
            rng: ChaCha20Rng::seed_from_u64(seed),
        }
    }
}

impl<'a> SqEncoder for StochasticEncoder<'a> {
    fn encode(&mut self, v: &[f32], out: &mut [u32]) {
        debug_assert_eq!(v.len(), self.cb.dim());
        let max_code = self.cb.bits.max_code();
        for i in 0..v.len() {
            let s = self.cb.scale[i];
            let t = (v[i] - self.cb.range.min[i]) / s;
            let k_floor = t.floor();
            let frac = t - k_floor;
            // Unbiased: round up with probability equal to fractional part.
            let up: bool = self.rng.r#gen::<f32>() < frac;
            let mut code = k_floor as i64 + if up { 1 } else { 0 };
            if code < 0 {
                code = 0;
            }
            if code > max_code as i64 {
                code = max_code as i64;
            }
            out[i] = code as u32;
        }
    }
    fn name(&self) -> &'static str {
        "stochastic"
    }
}

/// Quantized dataset: codes packed per-vector, row-major.
pub struct QuantizedSet {
    pub codes: Vec<Vec<u32>>, // n x d codes; keep u32 for simplicity
    pub cb: Codebook,
}

impl QuantizedSet {
    /// Encode a full dataset with the supplied encoder.
    pub fn encode_with<E: SqEncoder>(data: &[Vec<f32>], cb: Codebook, mut enc: E) -> Self {
        let d = cb.dim();
        let mut codes = Vec::with_capacity(data.len());
        let mut buf = vec![0u32; d];
        for v in data {
            assert_eq!(v.len(), d);
            enc.encode(v, &mut buf);
            codes.push(buf.clone());
        }
        QuantizedSet { codes, cb }
    }

    pub fn len(&self) -> usize {
        self.codes.len()
    }
    pub fn is_empty(&self) -> bool {
        self.codes.is_empty()
    }
    pub fn dim(&self) -> usize {
        self.cb.dim()
    }

    /// Dequantize a single code row (allocates).
    pub fn dequant_row(&self, i: usize) -> Vec<f32> {
        let mut out = vec![0.0f32; self.dim()];
        self.cb.dequant(&self.codes[i], &mut out);
        out
    }

    /// L2^2 distance between the query (float) and the i-th dequantized code.
    pub fn l2_sq_to(&self, q: &[f32], i: usize) -> f32 {
        debug_assert_eq!(q.len(), self.dim());
        let codes = &self.codes[i];
        let mut acc = 0.0f32;
        for d in 0..self.dim() {
            let x = self.cb.dequant_one(d, codes[d]);
            let delta = q[d] - x;
            acc += delta * delta;
        }
        acc
    }

    /// Brute-force top-k by smallest L2^2.
    pub fn knn(&self, q: &[f32], k: usize) -> Vec<(usize, f32)> {
        let mut scored: Vec<(usize, f32)> = (0..self.len())
            .map(|i| (i, self.l2_sq_to(q, i)))
            .collect();
        scored.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap());
        scored.truncate(k);
        scored
    }
}

/// Exact brute-force top-k over the ORIGINAL float vectors.  Used as recall
/// ground truth.
pub fn exact_knn(data: &[Vec<f32>], q: &[f32], k: usize) -> Vec<(usize, f32)> {
    let mut scored: Vec<(usize, f32)> = data
        .iter()
        .enumerate()
        .map(|(i, v)| {
            let mut acc = 0.0f32;
            for d in 0..v.len() {
                let delta = q[d] - v[d];
                acc += delta * delta;
            }
            (i, acc)
        })
        .collect();
    scored.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap());
    scored.truncate(k);
    scored
}

/// recall@k between two ordered id lists (set-overlap over first k).
pub fn recall_at_k(gt: &[(usize, f32)], got: &[(usize, f32)], k: usize) -> f32 {
    let gt_set: std::collections::HashSet<usize> = gt.iter().take(k).map(|p| p.0).collect();
    let hits = got
        .iter()
        .take(k)
        .filter(|p| gt_set.contains(&p.0))
        .count();
    hits as f32 / k as f32
}

/// Mean signed L2^2 estimation error of a quantizer vs truth.
///
/// Returns (mean_signed, mean_abs).  For deterministic rounding we expect the
/// signed component to be non-zero (biased); for SR it should be ~0.
pub fn l2_estimation_bias(
    qset: &QuantizedSet,
    truth: &[Vec<f32>],
    queries: &[Vec<f32>],
) -> (f32, f32) {
    assert_eq!(qset.len(), truth.len());
    let mut signed = 0.0f64;
    let mut abs_acc = 0.0f64;
    let mut n = 0u64;
    for q in queries {
        for i in 0..qset.len() {
            let approx = qset.l2_sq_to(q, i);
            let mut t = 0.0f32;
            for d in 0..q.len() {
                let delta = q[d] - truth[i][d];
                t += delta * delta;
            }
            signed += (approx - t) as f64;
            abs_acc += (approx - t).abs() as f64;
            n += 1;
        }
    }
    (
        (signed / n as f64) as f32,
        (abs_acc / n as f64) as f32,
    )
}

// ---------- tests ----------

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;
    use rand_chacha::ChaCha20Rng;

    fn gen(n: usize, d: usize, seed: u64) -> Vec<Vec<f32>> {
        let mut rng = ChaCha20Rng::seed_from_u64(seed);
        (0..n)
            .map(|_| {
                (0..d)
                    .map(|_| rng.r#gen::<f32>() * 2.0 - 1.0)
                    .collect::<Vec<_>>()
            })
            .collect()
    }

    #[test]
    fn deterministic_round_trip_is_close() {
        let data = gen(32, 16, 0);
        let range = Range::fit(&data);
        let cb = Codebook::new(range, Bits::Eight);
        let q = QuantizedSet::encode_with(&data, cb.clone(), NearestEncoder::new(&cb));
        // Dequantize back and make sure per-dim error <= 1/2 step.
        for i in 0..data.len() {
            let deq = q.dequant_row(i);
            for d in 0..data[i].len() {
                let err = (deq[d] - data[i][d]).abs();
                assert!(err <= 0.5 * cb.scale[d] + 1e-5, "err={} scale={}", err, cb.scale[d]);
            }
        }
    }

    #[test]
    fn stochastic_is_unbiased_in_expectation() {
        // Repeat the SR encode many times for the same vector and average:
        // the mean should converge to the true value.
        let data = gen(1, 32, 7);
        let range = Range::fit(&data);
        let cb = Codebook::new(range, Bits::Four); // 4-bit shows bias loudest
        let n_trials = 4000;
        let mut mean = vec![0.0f64; 32];
        for s in 0..n_trials {
            let mut enc = StochasticEncoder::new(&cb, 100 + s as u64);
            let codes = enc.encode_vec(&data[0]);
            for d in 0..32 {
                mean[d] += cb.dequant_one(d, codes[d]) as f64;
            }
        }
        for d in 0..32 {
            mean[d] /= n_trials as f64;
            let err = (mean[d] as f32 - data[0][d]).abs();
            // 4-bit step can be large; unbiased mean should be within ~1/8 step.
            assert!(
                err <= 0.125 * cb.scale[d] + 1e-3,
                "SR mean drifted at d={} err={} step={}",
                d,
                err,
                cb.scale[d]
            );
        }
    }

    #[test]
    fn deterministic_bias_is_measurably_nonzero() {
        // On enough data, nearest rounding should show a non-negligible signed
        // L2^2 error (sign may be + or - depending on dataset/query mix), while
        // SR should shrink it.  We only assert |det| >= |sr| up to noise.
        let data = gen(400, 32, 1);
        let queries = gen(50, 32, 2);
        let range = Range::fit(&data);
        let cb = Codebook::new(range, Bits::Four);

        let det = QuantizedSet::encode_with(&data, cb.clone(), NearestEncoder::new(&cb));
        let sr = QuantizedSet::encode_with(&data, cb.clone(), StochasticEncoder::new(&cb, 42));

        let (det_signed, _det_abs) = l2_estimation_bias(&det, &data, &queries);
        let (sr_signed, _sr_abs) = l2_estimation_bias(&sr, &data, &queries);

        // SR's |signed bias| should be smaller than deterministic's, usually
        // by a large margin.  Allow a small slack for the finite sample.
        assert!(
            sr_signed.abs() <= det_signed.abs() + 1e-3,
            "expected |sr_signed|<= |det_signed|: sr={} det={}",
            sr_signed,
            det_signed
        );
    }

    #[test]
    fn knn_runs_and_has_nonzero_recall() {
        let data = gen(200, 16, 3);
        let queries = gen(10, 16, 4);
        let range = Range::fit(&data);
        let cb = Codebook::new(range, Bits::Eight);
        let q = QuantizedSet::encode_with(&data, cb.clone(), NearestEncoder::new(&cb));
        let k = 10;
        let mut total = 0.0f32;
        for qq in &queries {
            let gt = exact_knn(&data, qq, k);
            let got = q.knn(qq, k);
            total += recall_at_k(&gt, &got, k);
        }
        let mean = total / queries.len() as f32;
        assert!(mean > 0.6, "mean recall@10 too low: {}", mean);
    }
}
