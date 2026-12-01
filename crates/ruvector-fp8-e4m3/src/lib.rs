//! FP8 E4M3 scalar quantization for ANN vector search.
//!
//! Implements the OCP Microscaling / NVIDIA Hopper FP8 E4M3 format:
//! 1 sign bit, 4 exponent bits (bias 7), 3 mantissa bits, no infinities,
//! E=15/M=7 reserved as NaN. Finite range ~[-448, 448]; smallest positive
//! normal 2^-6 = 0.015625; smallest subnormal 2^-9 ≈ 0.001953.
//!
//! Each vector stores a single f32 per-vector scale, so memory is
//! d bytes + 4 bytes/vec, vs. SQ8-int8 d bytes + 4 bytes/vec and f32
//! baseline 4d bytes/vec.

use std::sync::OnceLock;

/// Pluggable quantizer backend. All variants own their codes and expose a
/// cosine/dot distance against an f32 query.
pub trait VectorQuantizer {
    /// Human-readable backend name.
    fn name(&self) -> &'static str;
    /// Encode all vectors from a d-strided f32 slice.
    fn encode(&mut self, vectors: &[f32], d: usize);
    /// Approximate dot product between `query` (f32, len=d) and stored vector `i`.
    fn dot(&self, query: &[f32], i: usize) -> f32;
    /// Bytes used per stored vector (excluding fixed codebook overhead).
    fn bytes_per_vector(&self, d: usize) -> usize;
}

// --- FP8 E4M3 primitives -----------------------------------------------------

/// Decode LUT: index is the u8 bit pattern, value is the f32 value
/// (NaN for the reserved pattern). Built once, const-ish.
fn decode_table() -> &'static [f32; 256] {
    static TABLE: OnceLock<[f32; 256]> = OnceLock::new();
    TABLE.get_or_init(|| {
        let mut t = [0.0f32; 256];
        for b in 0..=255u16 {
            t[b as usize] = fp8_e4m3_bits_to_f32(b as u8);
        }
        t
    })
}

/// Reference bit-for-bit decode of one FP8 E4M3 byte to f32.
fn fp8_e4m3_bits_to_f32(x: u8) -> f32 {
    let sign = (x >> 7) & 0x1;
    let exp = (x >> 3) & 0xF;
    let mant = x & 0x7;
    let s: f32 = if sign == 1 { -1.0 } else { 1.0 };

    if exp == 0 {
        // subnormal: value = s * 2^-6 * (mant / 8)
        if mant == 0 {
            // ±0: canonicalise to +0.0 so dot products stay deterministic.
            0.0
        } else {
            s * (mant as f32 / 8.0) * (2f32).powi(-6)
        }
    } else if exp == 0xF && mant == 0x7 {
        // reserved NaN pattern in OCP E4M3
        f32::NAN
    } else {
        // normal: value = s * 2^(exp-7) * (1 + mant/8)
        let unbiased = exp as i32 - 7;
        s * (1.0 + mant as f32 / 8.0) * (2f32).powi(unbiased)
    }
}

/// Encode a single finite f32 into FP8 E4M3 (round-to-nearest-even).
/// Values whose magnitude exceeds E4M3_MAX saturate to ±E4M3_MAX
/// (OCP "no-inf" semantics); NaNs map to the canonical NaN byte 0x7F.
pub const E4M3_MAX: f32 = 448.0;
pub const E4M3_MIN_SUBNORMAL: f32 = 1.0 / 512.0; // 2^-9

pub fn f32_to_fp8_e4m3(x: f32) -> u8 {
    if x.is_nan() {
        return 0x7F;
    }
    let sign_bit: u8 = if x.is_sign_negative() { 0x80 } else { 0 };
    let a = x.abs();
    if a >= E4M3_MAX {
        // saturate
        return sign_bit | 0x7E; // exp=0xF, mant=0x6 → ±448.0
    }
    if a < E4M3_MIN_SUBNORMAL * 0.5 {
        return sign_bit; // ±0
    }
    // Compute unbiased exponent of the input.
    let e = a.log2().floor() as i32;
    if e < -6 {
        // Subnormal region: value = m/8 * 2^-6, so m_real = a * 2^6 * 8 = a * 512.
        let scaled = a * 512.0;
        let m = round_half_to_even(scaled) as u32;
        let m = m.min(7);
        return sign_bit | (m as u8);
    }
    // Normal region.
    let e_biased = (e + 7).clamp(1, 15) as u32;
    let frac = a / (2f32).powi(e) - 1.0; // in [0,1)
    let scaled = frac * 8.0; // mantissa scale
    let mut m = round_half_to_even(scaled) as u32;
    let mut eb = e_biased;
    if m == 8 {
        m = 0;
        eb += 1;
        if eb > 15 {
            // overflow to saturation
            return sign_bit | 0x7E;
        }
    }
    // Guard against producing the NaN bit pattern on live encodes.
    if eb == 15 && m == 7 {
        m = 6;
    }
    sign_bit | ((eb as u8) << 3) | (m as u8)
}

fn round_half_to_even(x: f32) -> i32 {
    // Banker's rounding to nearest integer.
    let r = x.round();
    if (x - x.trunc()).abs() == 0.5 {
        // tie
        let truncd = x.trunc() as i32;
        if truncd % 2 == 0 {
            truncd
        } else {
            truncd + x.signum() as i32
        }
    } else {
        r as i32
    }
}

pub fn fp8_e4m3_to_f32(b: u8) -> f32 {
    decode_table()[b as usize]
}

// --- Backends ----------------------------------------------------------------

/// f32 reference backend (ground truth).
pub struct F32Flat {
    pub data: Vec<f32>,
    pub d: usize,
}
impl F32Flat {
    pub fn new() -> Self { Self { data: Vec::new(), d: 0 } }
}
impl Default for F32Flat {
    fn default() -> Self { Self::new() }
}
impl VectorQuantizer for F32Flat {
    fn name(&self) -> &'static str { "f32-flat" }
    fn encode(&mut self, vectors: &[f32], d: usize) {
        self.data = vectors.to_vec();
        self.d = d;
    }
    fn dot(&self, q: &[f32], i: usize) -> f32 {
        let v = &self.data[i * self.d..(i + 1) * self.d];
        q.iter().zip(v).map(|(a, b)| a * b).sum()
    }
    fn bytes_per_vector(&self, d: usize) -> usize { d * 4 }
}

/// Symmetric SQ8 (int8) with per-vector scale.
pub struct Sq8 {
    pub codes: Vec<i8>,
    pub scales: Vec<f32>,
    pub d: usize,
}
impl Sq8 {
    pub fn new() -> Self { Self { codes: Vec::new(), scales: Vec::new(), d: 0 } }
}
impl Default for Sq8 {
    fn default() -> Self { Self::new() }
}
impl VectorQuantizer for Sq8 {
    fn name(&self) -> &'static str { "sq8-int8" }
    fn encode(&mut self, vectors: &[f32], d: usize) {
        self.d = d;
        let n = vectors.len() / d;
        self.codes = vec![0i8; n * d];
        self.scales = vec![0f32; n];
        for i in 0..n {
            let v = &vectors[i * d..(i + 1) * d];
            let max_abs = v.iter().map(|x| x.abs()).fold(0.0f32, f32::max).max(1e-20);
            let s = max_abs / 127.0;
            self.scales[i] = s;
            for (j, &x) in v.iter().enumerate() {
                let q = (x / s).round().clamp(-127.0, 127.0) as i8;
                self.codes[i * d + j] = q;
            }
        }
    }
    fn dot(&self, q: &[f32], i: usize) -> f32 {
        let s = self.scales[i];
        let base = i * self.d;
        let mut acc = 0f32;
        for j in 0..self.d {
            acc += q[j] * (self.codes[base + j] as f32) * s;
        }
        acc
    }
    fn bytes_per_vector(&self, d: usize) -> usize { d + 4 }
}

/// FP8 E4M3 per-vector scale backend.
pub struct Fp8E4m3 {
    pub codes: Vec<u8>,
    pub scales: Vec<f32>,
    pub d: usize,
}
impl Fp8E4m3 {
    pub fn new() -> Self { Self { codes: Vec::new(), scales: Vec::new(), d: 0 } }
}
impl Default for Fp8E4m3 {
    fn default() -> Self { Self::new() }
}
impl VectorQuantizer for Fp8E4m3 {
    fn name(&self) -> &'static str { "fp8-e4m3" }
    fn encode(&mut self, vectors: &[f32], d: usize) {
        self.d = d;
        let n = vectors.len() / d;
        self.codes = vec![0u8; n * d];
        self.scales = vec![0f32; n];
        for i in 0..n {
            let v = &vectors[i * d..(i + 1) * d];
            // Pick per-vector scale so that max-abs value lands near E4M3_MAX.
            // We scale INPUT -> fp8 range, then multiply back by s on decode.
            // s = max_abs / E4M3_MAX gives perfect saturation at the tails.
            let max_abs = v.iter().map(|x| x.abs()).fold(0.0f32, f32::max).max(1e-20);
            let s = max_abs / E4M3_MAX;
            self.scales[i] = s;
            let inv_s = 1.0 / s;
            for (j, &x) in v.iter().enumerate() {
                self.codes[i * d + j] = f32_to_fp8_e4m3(x * inv_s);
            }
        }
    }
    fn dot(&self, q: &[f32], i: usize) -> f32 {
        let s = self.scales[i];
        let base = i * self.d;
        let tab = decode_table();
        let mut acc = 0f32;
        for j in 0..self.d {
            acc += q[j] * tab[self.codes[base + j] as usize] * s;
        }
        acc
    }
    fn bytes_per_vector(&self, d: usize) -> usize { d + 4 }
}

// --- Evaluation helpers ------------------------------------------------------

/// Return top-k indices by dot score (descending).
pub fn topk_by_dot(scores: &[f32], k: usize) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..scores.len()).collect();
    idx.sort_by(|&a, &b| scores[b].partial_cmp(&scores[a]).unwrap_or(std::cmp::Ordering::Equal));
    idx.truncate(k);
    idx
}

/// Recall@k between a predicted top-k and ground-truth top-k.
pub fn recall_at_k(pred: &[usize], gt: &[usize]) -> f32 {
    let g: std::collections::HashSet<usize> = gt.iter().copied().collect();
    let hits = pred.iter().filter(|i| g.contains(i)).count();
    hits as f32 / gt.len() as f32
}
