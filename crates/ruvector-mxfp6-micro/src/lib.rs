//! MX-FP6 block microscaling for vector compression.
//!
//! Implements the OCP Microscaling (MX) format with:
//!   - FP6 elements (E3M2: 1 sign, 3 exp, 2 mantissa)
//!   - Shared E8M0 (power-of-two) block scale
//!   - Block size of 32 elements  (industry-standard MX block size)
//!
//! Memory footprint: 25 bytes per 32-element block → 6.25 bits / element.
//!
//! Also includes INT8 and INT6 per-vector scalar quantization baselines so that
//! benchmarks can compare on equal terms.

#![allow(clippy::needless_range_loop)]

pub const BLOCK: usize = 32;

// ---------- FP6 E3M2 code table (64 entries, indexed by 6-bit code) ----------
//
// Layout: bit 5 = sign, bits 4..2 = exponent (3 bits), bits 1..0 = mantissa (2 bits).
// Exponent bias = 3. Subnormals when biased exp = 0.
// Max magnitude = 28.0 (exp=7, mantissa=3). Min positive normal = 0.25.
// Min positive subnormal = 2^(-4) = 0.0625.

fn build_fp6_table() -> [f32; 64] {
    let mut t = [0.0_f32; 64];
    for code in 0..64u8 {
        let sign = (code >> 5) & 1;
        let exp = (code >> 2) & 0x7;
        let mant = code & 0x3;
        let mag = if exp == 0 {
            // subnormal: value = (mant/4) * 2^(1 - bias) = (mant/4) * 2^-2
            (mant as f32) / 4.0 * 0.25
        } else {
            let unbiased = exp as i32 - 3;
            let frac = 1.0 + (mant as f32) / 4.0;
            frac * (2.0_f32).powi(unbiased)
        };
        t[code as usize] = if sign == 1 { -mag } else { mag };
    }
    t
}

pub fn fp6_table() -> [f32; 64] {
    build_fp6_table()
}

/// Nearest FP6 code for a normalized value (max representable |x| is 28.0).
fn encode_fp6_scalar(x: f32, table: &[f32; 64]) -> u8 {
    // Clamp input so searching stays in representable range.
    let xc = x.clamp(-28.0, 28.0);
    // Linear search over 64 codes is cheap and vectorises; good enough for a PoC.
    let mut best_code: u8 = 0;
    let mut best_err = f32::INFINITY;
    for code in 0..64u8 {
        let d = table[code as usize] - xc;
        let err = d * d;
        if err < best_err {
            best_err = err;
            best_code = code;
        }
    }
    best_code
}

// ---------- MX-FP6 encoded block ----------

/// Encoded block: 1 byte E8M0 scale + 24 bytes of packed FP6 codes = 25 bytes.
#[derive(Clone, Debug)]
pub struct MxFp6Block {
    pub scale_e8m0: u8,  // biased exponent; scale = 2^(scale_e8m0 as i32 - 127)
    pub packed: [u8; 24], // 32 codes * 6 bits = 192 bits = 24 bytes
}

impl MxFp6Block {
    pub fn zeros() -> Self {
        Self { scale_e8m0: 0, packed: [0; 24] }
    }
}

fn pack_codes(codes: &[u8; BLOCK], out: &mut [u8; 24]) {
    // Pack 4 codes (6 bits each) into 3 bytes at a time.
    for group in 0..8 {
        let c0 = codes[group * 4] & 0x3F;
        let c1 = codes[group * 4 + 1] & 0x3F;
        let c2 = codes[group * 4 + 2] & 0x3F;
        let c3 = codes[group * 4 + 3] & 0x3F;
        // 24 bits = c0 | c1<<6 | c2<<12 | c3<<18
        let v: u32 = (c0 as u32) | ((c1 as u32) << 6) | ((c2 as u32) << 12) | ((c3 as u32) << 18);
        out[group * 3] = (v & 0xFF) as u8;
        out[group * 3 + 1] = ((v >> 8) & 0xFF) as u8;
        out[group * 3 + 2] = ((v >> 16) & 0xFF) as u8;
    }
}

fn unpack_codes(packed: &[u8; 24], out: &mut [u8; BLOCK]) {
    for group in 0..8 {
        let v: u32 = (packed[group * 3] as u32)
            | ((packed[group * 3 + 1] as u32) << 8)
            | ((packed[group * 3 + 2] as u32) << 16);
        out[group * 4] = (v & 0x3F) as u8;
        out[group * 4 + 1] = ((v >> 6) & 0x3F) as u8;
        out[group * 4 + 2] = ((v >> 12) & 0x3F) as u8;
        out[group * 4 + 3] = ((v >> 18) & 0x3F) as u8;
    }
}

/// Encode one 32-element block.
pub fn encode_block(input: &[f32; BLOCK], table: &[f32; 64]) -> MxFp6Block {
    // Shared scale: pick smallest power-of-two scale such that max |x|/scale <= 28.
    let max_abs = input.iter().fold(0.0_f32, |m, v| m.max(v.abs()));
    let scale_e8m0: u8;
    let scale: f32;
    if max_abs == 0.0 || !max_abs.is_finite() {
        scale_e8m0 = 0;
        scale = (2.0_f32).powi(-127);
    } else {
        // scale_exp such that 2^scale_exp * 28 >= max_abs  →  scale_exp >= log2(max_abs/28)
        let want = (max_abs / 28.0).log2().ceil() as i32;
        let clamped = want.clamp(-127, 127);
        scale_e8m0 = (clamped + 127) as u8;
        scale = (2.0_f32).powi(clamped);
    }
    let inv_scale = 1.0 / scale;
    let mut codes = [0u8; BLOCK];
    for i in 0..BLOCK {
        codes[i] = encode_fp6_scalar(input[i] * inv_scale, table);
    }
    let mut packed = [0u8; 24];
    pack_codes(&codes, &mut packed);
    MxFp6Block { scale_e8m0, packed }
}

/// Decode one block into 32 f32 values.
pub fn decode_block(block: &MxFp6Block, table: &[f32; 64], out: &mut [f32; BLOCK]) {
    let scale_exp = block.scale_e8m0 as i32 - 127;
    let scale = (2.0_f32).powi(scale_exp);
    let mut codes = [0u8; BLOCK];
    unpack_codes(&block.packed, &mut codes);
    for i in 0..BLOCK {
        out[i] = scale * table[codes[i] as usize];
    }
}

// ---------- Vector-level API ----------

/// A whole vector encoded as a sequence of MX-FP6 blocks.
///
/// `dim` must be a multiple of `BLOCK` (32). Pad on the caller side if not.
#[derive(Clone)]
pub struct MxFp6Vector {
    pub dim: usize,
    pub blocks: Vec<MxFp6Block>,
}

impl MxFp6Vector {
    pub fn encoded_bytes(&self) -> usize {
        self.blocks.len() * 25
    }

    pub fn encode(input: &[f32], table: &[f32; 64]) -> Self {
        assert!(input.len() % BLOCK == 0, "dim must be multiple of {BLOCK}");
        let n_blocks = input.len() / BLOCK;
        let mut blocks = Vec::with_capacity(n_blocks);
        for b in 0..n_blocks {
            let mut buf = [0.0_f32; BLOCK];
            buf.copy_from_slice(&input[b * BLOCK..(b + 1) * BLOCK]);
            blocks.push(encode_block(&buf, table));
        }
        Self { dim: input.len(), blocks }
    }

    pub fn decode(&self, table: &[f32; 64]) -> Vec<f32> {
        let mut out = vec![0.0_f32; self.dim];
        let mut buf = [0.0_f32; BLOCK];
        for (b, blk) in self.blocks.iter().enumerate() {
            decode_block(blk, table, &mut buf);
            out[b * BLOCK..(b + 1) * BLOCK].copy_from_slice(&buf);
        }
        out
    }

    /// L2 squared distance against a plain f32 query, decoding on the fly.
    pub fn l2_sq_to(&self, query: &[f32], table: &[f32; 64]) -> f32 {
        assert_eq!(query.len(), self.dim);
        let mut acc = 0.0_f32;
        let mut buf = [0.0_f32; BLOCK];
        for (b, blk) in self.blocks.iter().enumerate() {
            decode_block(blk, table, &mut buf);
            let base = b * BLOCK;
            for i in 0..BLOCK {
                let d = query[base + i] - buf[i];
                acc += d * d;
            }
        }
        acc
    }
}

// ---------- INT8 per-vector SQ baseline ----------

#[derive(Clone)]
pub struct Int8Vector {
    pub scale: f32,
    pub offset: f32,
    pub codes: Vec<i8>,
}

impl Int8Vector {
    pub fn encoded_bytes(&self) -> usize {
        8 + 4 + self.codes.len() // scale + offset + bytes
    }

    pub fn encode(input: &[f32]) -> Self {
        let mn = input.iter().cloned().fold(f32::INFINITY, f32::min);
        let mx = input.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let range = (mx - mn).max(1e-12);
        let scale = range / 255.0;
        let offset = mn;
        let codes: Vec<i8> = input
            .iter()
            .map(|&v| {
                let q = ((v - offset) / scale).round() as i32;
                (q.clamp(0, 255) - 128) as i8
            })
            .collect();
        Self { scale, offset, codes }
    }

    pub fn decode(&self) -> Vec<f32> {
        self.codes
            .iter()
            .map(|&c| ((c as i32 + 128) as f32) * self.scale + self.offset)
            .collect()
    }

    pub fn l2_sq_to(&self, query: &[f32]) -> f32 {
        let mut acc = 0.0_f32;
        for (i, &c) in self.codes.iter().enumerate() {
            let x = ((c as i32 + 128) as f32) * self.scale + self.offset;
            let d = query[i] - x;
            acc += d * d;
        }
        acc
    }
}

// ---------- INT6 per-vector SQ baseline (packed 6-bit uniform) ----------

#[derive(Clone)]
pub struct Int6Vector {
    pub scale: f32,
    pub offset: f32,
    pub dim: usize,
    pub packed: Vec<u8>, // dim*6 bits, packed
}

impl Int6Vector {
    pub fn encoded_bytes(&self) -> usize {
        4 + 4 + 8 + self.packed.len()
    }

    pub fn encode(input: &[f32]) -> Self {
        let mn = input.iter().cloned().fold(f32::INFINITY, f32::min);
        let mx = input.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let range = (mx - mn).max(1e-12);
        let scale = range / 63.0;
        let offset = mn;
        let dim = input.len();
        let mut codes = vec![0u8; dim];
        for i in 0..dim {
            let q = ((input[i] - offset) / scale).round().clamp(0.0, 63.0) as u8;
            codes[i] = q;
        }
        // Pack 4 codes per 3 bytes.
        assert!(dim % 4 == 0, "INT6 encode needs dim divisible by 4 for packing");
        let mut packed = vec![0u8; dim * 6 / 8];
        for g in 0..dim / 4 {
            let c0 = codes[g * 4] as u32;
            let c1 = codes[g * 4 + 1] as u32;
            let c2 = codes[g * 4 + 2] as u32;
            let c3 = codes[g * 4 + 3] as u32;
            let v = c0 | (c1 << 6) | (c2 << 12) | (c3 << 18);
            packed[g * 3] = (v & 0xFF) as u8;
            packed[g * 3 + 1] = ((v >> 8) & 0xFF) as u8;
            packed[g * 3 + 2] = ((v >> 16) & 0xFF) as u8;
        }
        Self { scale, offset, dim, packed }
    }

    pub fn decode(&self) -> Vec<f32> {
        let mut out = vec![0.0_f32; self.dim];
        for g in 0..self.dim / 4 {
            let v = (self.packed[g * 3] as u32)
                | ((self.packed[g * 3 + 1] as u32) << 8)
                | ((self.packed[g * 3 + 2] as u32) << 16);
            let c0 = v & 0x3F;
            let c1 = (v >> 6) & 0x3F;
            let c2 = (v >> 12) & 0x3F;
            let c3 = (v >> 18) & 0x3F;
            out[g * 4] = (c0 as f32) * self.scale + self.offset;
            out[g * 4 + 1] = (c1 as f32) * self.scale + self.offset;
            out[g * 4 + 2] = (c2 as f32) * self.scale + self.offset;
            out[g * 4 + 3] = (c3 as f32) * self.scale + self.offset;
        }
        out
    }

    pub fn l2_sq_to(&self, query: &[f32]) -> f32 {
        let decoded = self.decode();
        let mut acc = 0.0_f32;
        for i in 0..self.dim {
            let d = query[i] - decoded[i];
            acc += d * d;
        }
        acc
    }
}

// ---------- Trait: unified compression backend ----------

pub trait VectorCodec: Sync + Send {
    fn name(&self) -> &'static str;
    fn bits_per_element(&self) -> f32;
    fn encoded_bytes(&self, dim: usize) -> usize;
    /// L2 squared distance from a plain f32 query to the i-th stored vector.
    fn l2_sq(&self, i: usize, query: &[f32]) -> f32;
    fn len(&self) -> usize;
    fn is_empty(&self) -> bool { self.len() == 0 }
}

pub struct Fp32Store {
    pub vectors: Vec<Vec<f32>>,
}
impl VectorCodec for Fp32Store {
    fn name(&self) -> &'static str { "fp32" }
    fn bits_per_element(&self) -> f32 { 32.0 }
    fn encoded_bytes(&self, dim: usize) -> usize { dim * 4 }
    fn l2_sq(&self, i: usize, query: &[f32]) -> f32 {
        let v = &self.vectors[i];
        let mut acc = 0.0_f32;
        for k in 0..v.len() { let d = v[k] - query[k]; acc += d * d; }
        acc
    }
    fn len(&self) -> usize { self.vectors.len() }
}

pub struct MxFp6Store {
    pub vectors: Vec<MxFp6Vector>,
    table: [f32; 64],
}
impl MxFp6Store {
    pub fn from_f32(vecs: &[Vec<f32>]) -> Self {
        let table = fp6_table();
        let vectors: Vec<_> = vecs.iter().map(|v| MxFp6Vector::encode(v, &table)).collect();
        Self { vectors, table }
    }
}
impl VectorCodec for MxFp6Store {
    fn name(&self) -> &'static str { "mxfp6" }
    fn bits_per_element(&self) -> f32 { 6.25 }
    fn encoded_bytes(&self, _dim: usize) -> usize {
        self.vectors.first().map(|v| v.encoded_bytes()).unwrap_or(0)
    }
    fn l2_sq(&self, i: usize, query: &[f32]) -> f32 {
        self.vectors[i].l2_sq_to(query, &self.table)
    }
    fn len(&self) -> usize { self.vectors.len() }
}

pub struct Int8Store { pub vectors: Vec<Int8Vector> }
impl Int8Store {
    pub fn from_f32(vecs: &[Vec<f32>]) -> Self {
        Self { vectors: vecs.iter().map(|v| Int8Vector::encode(v)).collect() }
    }
}
impl VectorCodec for Int8Store {
    fn name(&self) -> &'static str { "int8_sq" }
    fn bits_per_element(&self) -> f32 { 8.0 }
    fn encoded_bytes(&self, _dim: usize) -> usize {
        self.vectors.first().map(|v| v.encoded_bytes()).unwrap_or(0)
    }
    fn l2_sq(&self, i: usize, query: &[f32]) -> f32 { self.vectors[i].l2_sq_to(query) }
    fn len(&self) -> usize { self.vectors.len() }
}

pub struct Int6Store { pub vectors: Vec<Int6Vector> }
impl Int6Store {
    pub fn from_f32(vecs: &[Vec<f32>]) -> Self {
        Self { vectors: vecs.iter().map(|v| Int6Vector::encode(v)).collect() }
    }
}
impl VectorCodec for Int6Store {
    fn name(&self) -> &'static str { "int6_sq" }
    fn bits_per_element(&self) -> f32 { 6.0 }
    fn encoded_bytes(&self, _dim: usize) -> usize {
        self.vectors.first().map(|v| v.encoded_bytes()).unwrap_or(0)
    }
    fn l2_sq(&self, i: usize, query: &[f32]) -> f32 { self.vectors[i].l2_sq_to(query) }
    fn len(&self) -> usize { self.vectors.len() }
}

// ---------- Tests ----------

#[cfg(test)]
mod tests {
    use super::*;

    fn seeded_rand(seed: u64) -> impl FnMut() -> f32 {
        let mut s = seed;
        move || {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u = ((s >> 33) as u32) as f32 / (u32::MAX as f32);
            u * 2.0 - 1.0
        }
    }

    #[test]
    fn fp6_table_has_zero_and_symmetry() {
        let t = fp6_table();
        assert_eq!(t[0], 0.0);
        assert_eq!(t[0b100000], 0.0); // negative zero code
        // max positive code is 0b011111 (sign=0, exp=7, mant=3) = 28.0
        assert_eq!(t[0b011111], 28.0);
        assert_eq!(t[0b111111], -28.0);
    }

    #[test]
    fn mxfp6_roundtrip_is_bounded() {
        let table = fp6_table();
        let mut r = seeded_rand(42);
        let x: Vec<f32> = (0..256).map(|_| r() * 5.0).collect();
        let enc = MxFp6Vector::encode(&x, &table);
        assert_eq!(enc.encoded_bytes(), 256 / 32 * 25);
        let y = enc.decode(&table);
        // Mean relative error should be well under 10%.
        let mut sum_abs_err = 0.0_f32;
        let mut sum_abs = 0.0_f32;
        for i in 0..x.len() {
            sum_abs_err += (x[i] - y[i]).abs();
            sum_abs += x[i].abs();
        }
        let mrel = sum_abs_err / sum_abs;
        assert!(mrel < 0.10, "MX-FP6 mean relative error {mrel} exceeded 10%");
    }

    #[test]
    fn int8_roundtrip_small_error() {
        let mut r = seeded_rand(7);
        let x: Vec<f32> = (0..128).map(|_| r() * 3.0).collect();
        let enc = Int8Vector::encode(&x);
        let y = enc.decode();
        let mut max_err = 0.0_f32;
        for i in 0..x.len() { max_err = max_err.max((x[i] - y[i]).abs()); }
        // 8-bit SQ max error ≤ scale = range/255; range ≤ 6 so err ≤ ~0.024.
        assert!(max_err < 0.05, "INT8 max err {max_err}");
    }

    #[test]
    fn int6_pack_unpack_recovers_codes() {
        let mut r = seeded_rand(99);
        let x: Vec<f32> = (0..256).map(|_| r() * 2.0).collect();
        let enc = Int6Vector::encode(&x);
        let y = enc.decode();
        // 6-bit SQ max abs err <= scale = range/63.
        let range = x.iter().cloned().fold(f32::NEG_INFINITY, f32::max)
            - x.iter().cloned().fold(f32::INFINITY, f32::min);
        let bound = range / 63.0 * 1.01;
        let max_err = x.iter().zip(y.iter()).map(|(a, b)| (a - b).abs()).fold(0.0_f32, f32::max);
        assert!(max_err < bound, "INT6 max err {max_err} > bound {bound}");
    }

    #[test]
    fn mxfp6_beats_int6_on_heavy_tail() {
        // Heavy-tailed data: most values small, a few huge. Block-scaling should win on local SNR.
        let table = fp6_table();
        let mut r = seeded_rand(31);
        let mut x: Vec<f32> = (0..1024).map(|_| r() * 0.1).collect();
        // Inject a handful of spikes in different 32-wide blocks.
        x[5] = 5.0;
        x[40] = -4.0;
        x[300] = 10.0;
        let a = MxFp6Vector::encode(&x, &table).decode(&table);
        let b = Int6Vector::encode(&x).decode();
        let mse_mx: f32 = x.iter().zip(a.iter()).map(|(p, q)| (p - q).powi(2)).sum::<f32>() / x.len() as f32;
        let mse_int: f32 = x.iter().zip(b.iter()).map(|(p, q)| (p - q).powi(2)).sum::<f32>() / x.len() as f32;
        assert!(mse_mx < mse_int, "expected MX-FP6 MSE {mse_mx} < INT6 MSE {mse_int}");
    }
}
