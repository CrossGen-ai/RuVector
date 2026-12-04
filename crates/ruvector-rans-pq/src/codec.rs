//! `CodeCodec`: swappable backends that store PQ codes for a shard of
//! vectors.
//!
//! Two APIs:
//!   * `encode` / `decode`: per-vector (random access). Convenient but adds
//!     per-vector framing overhead on entropy coders.
//!   * `encode_batch` / `scan_batch`: one stream for all N vectors.
//!     This is the realistic ADC-scan pattern — we always walk the whole
//!     shard — and is where entropy coders amortise their state header.
//!
//! All backends are *lossless*: decoded codes exactly match the PQ encoder
//! output, so recall is identical to fixed 8-bit PQ.

use crate::huffman::{HuffEnc, HuffDec, build_canonical};
use crate::rans::{RansEnc, RansDec, RansTable, build_rans_table};
use crate::pq::Pq;

/// Frequency histogram for one subspace: `freq[s]` = count of code `s`.
pub type FreqTable = [u32; 256];

pub trait CodeCodec {
    fn name(&self) -> &'static str;
    fn encode(&self, codes: &[u8]) -> Vec<u8>;
    fn decode(&self, encoded: &[u8], m: usize) -> Vec<u8>;

    /// Encode a whole shard (N vectors, interleaved m-code tuples) as one
    /// stream. Default: concatenate per-vector encodings (inefficient).
    fn encode_batch(&self, codes_flat: &[u8], m: usize) -> Vec<u8> {
        let n = codes_flat.len() / m;
        let mut out = Vec::new();
        for i in 0..n {
            let enc = self.encode(&codes_flat[i * m..(i + 1) * m]);
            // length prefix (u16 LE) to allow random seek through default impl
            out.extend_from_slice(&(enc.len() as u16).to_le_bytes());
            out.extend_from_slice(&enc);
        }
        out
    }

    /// Streaming ADC scan over exactly `n` vectors. Returns
    /// `(best_distance, best_index)`. Default: per-vector decode on top of
    /// the default `encode_batch` framing (u16-length-prefixed per vector).
    fn scan_batch(&self, encoded: &[u8], n: usize, pq: &Pq, lut: &[f32]) -> (f32, usize) {
        let m = pq.m;
        let mut best = f32::INFINITY;
        let mut best_i = 0usize;
        let mut pos = 0usize;
        for i in 0..n {
            let len = u16::from_le_bytes([encoded[pos], encoded[pos + 1]]) as usize;
            pos += 2;
            let d = self.decode(&encoded[pos..pos + len], m);
            pos += len;
            let dist = pq.adc_scan_one(lut, &d);
            if dist < best { best = dist; best_i = i; }
        }
        (best, best_i)
    }

    fn stored_bytes_batch(&self, encoded: &[u8]) -> usize { encoded.len() }
}

/// --- Fixed 8-bit (baseline) --------------------------------------------- ///

pub struct FixedCodec;

impl CodeCodec for FixedCodec {
    fn name(&self) -> &'static str { "fixed8" }
    fn encode(&self, codes: &[u8]) -> Vec<u8> { codes.to_vec() }
    fn decode(&self, encoded: &[u8], _m: usize) -> Vec<u8> { encoded.to_vec() }
    fn encode_batch(&self, codes_flat: &[u8], _m: usize) -> Vec<u8> {
        codes_flat.to_vec()
    }
    fn scan_batch(&self, encoded: &[u8], n: usize, pq: &Pq, lut: &[f32]) -> (f32, usize) {
        let m = pq.m;
        let mut best = f32::INFINITY;
        let mut best_i = 0usize;
        for i in 0..n {
            let dist = pq.adc_scan_one(lut, &encoded[i * m..(i + 1) * m]);
            if dist < best { best = dist; best_i = i; }
        }
        let _ = n;
        (best, best_i)
    }
}

/// --- Canonical per-subspace Huffman ------------------------------------- ///

pub struct HuffmanCodec {
    pub m: usize,
    pub encs: Vec<HuffEnc>,
    pub decs: Vec<HuffDec>,
}

impl HuffmanCodec {
    pub fn fit(freqs: &[FreqTable]) -> Self {
        let m = freqs.len();
        let mut encs = Vec::with_capacity(m);
        let mut decs = Vec::with_capacity(m);
        for f in freqs {
            let (e, d) = build_canonical(f);
            encs.push(e);
            decs.push(d);
        }
        HuffmanCodec { m, encs, decs }
    }
}

impl CodeCodec for HuffmanCodec {
    fn name(&self) -> &'static str { "huffman" }
    fn encode(&self, codes: &[u8]) -> Vec<u8> {
        assert_eq!(codes.len(), self.m);
        let mut out: Vec<u8> = Vec::with_capacity(self.m);
        let mut cur: u64 = 0;
        let mut nbits: u32 = 0;
        for mi in 0..self.m {
            let (code, len) = self.encs[mi].code[codes[mi] as usize];
            cur = (cur << len as u64) | code as u64;
            nbits += len as u32;
            while nbits >= 8 {
                nbits -= 8;
                out.push(((cur >> nbits) & 0xFF) as u8);
                cur &= (1u64 << nbits) - 1;
            }
        }
        if nbits > 0 {
            out.push((cur << (8 - nbits)) as u8);
        }
        out
    }
    fn decode(&self, encoded: &[u8], m: usize) -> Vec<u8> {
        assert_eq!(m, self.m);
        let mut out = Vec::with_capacity(m);
        let mut byte_idx = 0usize;
        let mut cur: u32 = 0;
        let mut nbits: u32 = 0;
        for mi in 0..self.m {
            while nbits < self.decs[mi].max_len as u32 && byte_idx < encoded.len() {
                cur = (cur << 8) | encoded[byte_idx] as u32;
                byte_idx += 1;
                nbits += 8;
            }
            let dec = &self.decs[mi];
            let top = if nbits >= dec.max_len as u32 {
                (cur >> (nbits - dec.max_len as u32)) & ((1u32 << dec.max_len) - 1)
            } else {
                (cur << (dec.max_len as u32 - nbits)) & ((1u32 << dec.max_len) - 1)
            };
            let (sym, len) = dec.lut[top as usize];
            out.push(sym);
            nbits -= len as u32;
            cur &= (1u32 << nbits).wrapping_sub(1);
        }
        out
    }

    /// Batched Huffman: pack all N*M symbols into one bit stream — no
    /// per-vector framing, no byte padding between vectors.
    fn encode_batch(&self, codes_flat: &[u8], m: usize) -> Vec<u8> {
        assert_eq!(m, self.m);
        let n = codes_flat.len() / m;
        let mut out: Vec<u8> = Vec::with_capacity(n * m);
        let mut cur: u64 = 0;
        let mut nbits: u32 = 0;
        for i in 0..n {
            for mi in 0..m {
                let (code, len) = self.encs[mi].code[codes_flat[i * m + mi] as usize];
                cur = (cur << len as u64) | code as u64;
                nbits += len as u32;
                while nbits >= 8 {
                    nbits -= 8;
                    out.push(((cur >> nbits) & 0xFF) as u8);
                    cur &= (1u64 << nbits) - 1;
                }
            }
        }
        if nbits > 0 {
            out.push((cur << (8 - nbits)) as u8);
        }
        out
    }
    fn scan_batch(&self, encoded: &[u8], n: usize, pq: &Pq, lut: &[f32]) -> (f32, usize) {
        let m = pq.m;
        let mut best = f32::INFINITY;
        let mut best_i = 0usize;
        let mut cur: u64 = 0;
        let mut nbits: u32 = 0;
        let mut byte_idx = 0usize;
        for vi in 0..n {
            let mut dist = 0.0f32;
            for mi in 0..m {
                let dec = &self.decs[mi];
                while nbits < dec.max_len as u32 && byte_idx < encoded.len() {
                    cur = (cur << 8) | encoded[byte_idx] as u64;
                    byte_idx += 1;
                    nbits += 8;
                }
                let shift = if nbits >= dec.max_len as u32 {
                    nbits - dec.max_len as u32
                } else { 0 };
                let top = (cur >> shift) & ((1u64 << dec.max_len) - 1);
                let (sym, len) = dec.lut[top as usize];
                dist += lut[mi * pq.k + sym as usize];
                nbits -= len as u32;
                cur &= (1u64 << nbits).wrapping_sub(1);
            }
            if dist < best { best = dist; best_i = vi; }
        }
        (best, best_i)
    }
}

/// --- 32-bit rANS, 12-bit precision, 16-bit renorm ----------------------- ///

pub struct RansCodec {
    pub m: usize,
    pub tables: Vec<RansTable>,
}

impl RansCodec {
    pub fn fit(freqs: &[FreqTable]) -> Self {
        let m = freqs.len();
        let tables = freqs.iter().map(build_rans_table).collect();
        RansCodec { m, tables }
    }
}

impl CodeCodec for RansCodec {
    fn name(&self) -> &'static str { "rans" }
    fn encode(&self, codes: &[u8]) -> Vec<u8> {
        assert_eq!(codes.len(), self.m);
        let mut enc = RansEnc::new();
        for mi in (0..self.m).rev() {
            enc.put(&self.tables[mi], codes[mi]);
        }
        enc.finish()
    }
    fn decode(&self, encoded: &[u8], m: usize) -> Vec<u8> {
        assert_eq!(m, self.m);
        let mut dec = RansDec::new(encoded);
        let mut out = Vec::with_capacity(m);
        for mi in 0..m {
            out.push(dec.get(&self.tables[mi]));
        }
        out
    }

    /// One rANS stream across the whole shard: encode symbols in reverse
    /// (vector N-1's m-1'th symbol first, …, vector 0's 0'th last). Decode
    /// then runs cleanly in forward (vector 0, 1, …) order.
    fn encode_batch(&self, codes_flat: &[u8], m: usize) -> Vec<u8> {
        assert_eq!(m, self.m);
        let n = codes_flat.len() / m;
        let mut enc = RansEnc::new();
        // Reverse iteration order.
        for i in (0..n).rev() {
            for mi in (0..m).rev() {
                enc.put(&self.tables[mi], codes_flat[i * m + mi]);
            }
        }
        enc.finish()
    }

    fn scan_batch(&self, encoded: &[u8], n: usize, pq: &Pq, lut: &[f32]) -> (f32, usize) {
        let m = pq.m;
        let mut dec = RansDec::new(encoded);
        let mut best = f32::INFINITY;
        let mut best_i = 0usize;
        for vi in 0..n {
            let mut dist = 0.0f32;
            for mi in 0..m {
                let sym = dec.get(&self.tables[mi]);
                dist += lut[mi * pq.k + sym as usize];
            }
            if dist < best { best = dist; best_i = vi; }
        }
        (best, best_i)
    }
}

/// Count centroid usage into per-subspace frequency tables.
pub fn histogram(codes_flat: &[u8], m: usize) -> Vec<FreqTable> {
    let n = codes_flat.len() / m;
    let mut out = vec![[0u32; 256]; m];
    for i in 0..n {
        for mi in 0..m {
            out[mi][codes_flat[i * m + mi] as usize] += 1;
        }
    }
    out
}
