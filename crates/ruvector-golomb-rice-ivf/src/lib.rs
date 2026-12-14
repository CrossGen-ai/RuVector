//! Golomb-Rice coded IVF posting lists.
//!
//! Encodes a sorted list of u32 vector IDs (an IVF posting list) by first
//! taking first-difference deltas, then encoding each delta with a
//! Golomb-Rice code of parameter `k`: the quotient `q = d >> k` is written
//! in unary (q zeros followed by a 1), and the remainder `r = d & ((1<<k)-1)`
//! is written as k raw bits.
//!
//! Three concrete encoders implement the `PostingCodec` trait: `RawU32`,
//! `VarInt` (StreamVByte-style 1..4 byte varint), and `GolombRice`. The
//! Golomb-Rice parameter `k` is chosen per posting list from the mean delta
//! via the Gallager-Van Voorhis rule: `k = max(0, floor(log2(mean_delta)))`.

use std::fmt;

/// A posting-list codec: encodes a sorted list of u32 IDs to bytes and
/// decodes them back.
pub trait PostingCodec {
    fn name(&self) -> &'static str;
    fn encode(&self, sorted_ids: &[u32]) -> Vec<u8>;
    fn decode(&self, bytes: &[u8]) -> Vec<u32>;
}

/// Identity baseline: four bytes per ID, little-endian.
pub struct RawU32;

impl PostingCodec for RawU32 {
    fn name(&self) -> &'static str { "raw_u32" }
    fn encode(&self, ids: &[u32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(ids.len() * 4);
        for &x in ids { out.extend_from_slice(&x.to_le_bytes()); }
        out
    }
    fn decode(&self, bytes: &[u8]) -> Vec<u32> {
        assert!(bytes.len() % 4 == 0);
        bytes.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
    }
}

/// StreamVByte-style length-prefixed varint on first-difference deltas.
/// Each delta uses 1..4 bytes; the first byte's high bits give the length.
pub struct VarInt;

impl VarInt {
    fn write_delta(out: &mut Vec<u8>, d: u32) {
        if d < 1 << 6 {
            out.push((d as u8) & 0x3F);
        } else if d < 1 << 14 {
            out.push(0x40 | ((d >> 8) as u8 & 0x3F));
            out.push(d as u8);
        } else if d < 1 << 22 {
            out.push(0x80 | ((d >> 16) as u8 & 0x3F));
            out.push((d >> 8) as u8);
            out.push(d as u8);
        } else {
            out.push(0xC0 | ((d >> 24) as u8 & 0x3F));
            out.push((d >> 16) as u8);
            out.push((d >> 8) as u8);
            out.push(d as u8);
        }
    }

    fn read_delta(bytes: &[u8], pos: &mut usize) -> u32 {
        let b0 = bytes[*pos];
        let tag = b0 >> 6;
        let lo = (b0 & 0x3F) as u32;
        *pos += 1;
        match tag {
            0 => lo,
            1 => { let v = (lo << 8) | bytes[*pos] as u32; *pos += 1; v }
            2 => {
                let v = (lo << 16) | ((bytes[*pos] as u32) << 8) | bytes[*pos + 1] as u32;
                *pos += 2; v
            }
            _ => {
                let v = (lo << 24)
                    | ((bytes[*pos] as u32) << 16)
                    | ((bytes[*pos + 1] as u32) << 8)
                    | bytes[*pos + 2] as u32;
                *pos += 3; v
            }
        }
    }
}

impl PostingCodec for VarInt {
    fn name(&self) -> &'static str { "varint" }
    fn encode(&self, ids: &[u32]) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(&(ids.len() as u32).to_le_bytes());
        let mut prev = 0u32;
        for &x in ids {
            let d = x.wrapping_sub(prev);
            Self::write_delta(&mut out, d);
            prev = x;
        }
        out
    }
    fn decode(&self, bytes: &[u8]) -> Vec<u32> {
        let n = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as usize;
        let mut out = Vec::with_capacity(n);
        let mut pos = 4usize;
        let mut prev = 0u32;
        for _ in 0..n {
            let d = Self::read_delta(bytes, &mut pos);
            let v = prev.wrapping_add(d);
            out.push(v);
            prev = v;
        }
        out
    }
}

/// Golomb-Rice encoder with a per-list parameter `k` chosen from the mean
/// delta. The byte stream is: [n:u32 LE][k:u8][bitstream...].
pub struct GolombRice;

impl GolombRice {
    /// Van Voorhis parameter: k = floor(log2(mean_delta)); clamp to [0, 31].
    pub fn choose_k(sorted_ids: &[u32]) -> u8 {
        if sorted_ids.is_empty() { return 0; }
        let span = *sorted_ids.last().unwrap() as u64;
        let n = sorted_ids.len() as u64;
        let mean = (span / n).max(1);
        let k = (63u32 - (mean as u64).leading_zeros()) as i32; // floor(log2)
        k.clamp(0, 31) as u8
    }
}

struct BitWriter {
    buf: Vec<u8>,
    acc: u64,
    nbits: u32,
}

impl BitWriter {
    fn new() -> Self { Self { buf: Vec::new(), acc: 0, nbits: 0 } }
    fn write_bits(&mut self, v: u64, n: u32) {
        debug_assert!(n <= 32 || (n <= 64 && v >> n == 0));
        self.acc |= (v & ((1u64 << n).wrapping_sub(1))) << self.nbits;
        self.nbits += n;
        while self.nbits >= 8 {
            self.buf.push(self.acc as u8);
            self.acc >>= 8;
            self.nbits -= 8;
        }
    }
    fn write_unary(&mut self, q: u32) {
        // q zeros then one 1-bit.
        let mut remaining = q;
        while remaining >= 32 {
            self.write_bits(0, 32);
            remaining -= 32;
        }
        if remaining > 0 { self.write_bits(0, remaining); }
        self.write_bits(1, 1);
    }
    fn finish(mut self) -> Vec<u8> {
        if self.nbits > 0 { self.buf.push(self.acc as u8); }
        self.buf
    }
}

struct BitReader<'a> {
    bytes: &'a [u8],
    byte_pos: usize,
    bit_pos: u32,
}

impl<'a> BitReader<'a> {
    fn new(bytes: &'a [u8]) -> Self { Self { bytes, byte_pos: 0, bit_pos: 0 } }
    fn read_bit(&mut self) -> u32 {
        let b = self.bytes[self.byte_pos];
        let v = ((b >> self.bit_pos) & 1) as u32;
        self.bit_pos += 1;
        if self.bit_pos == 8 { self.bit_pos = 0; self.byte_pos += 1; }
        v
    }
    fn read_bits(&mut self, n: u32) -> u32 {
        let mut v = 0u32;
        for i in 0..n { v |= self.read_bit() << i; }
        v
    }
    fn read_unary(&mut self) -> u32 {
        let mut q = 0u32;
        while self.read_bit() == 0 { q += 1; }
        q
    }
}

impl PostingCodec for GolombRice {
    fn name(&self) -> &'static str { "golomb_rice" }
    fn encode(&self, ids: &[u32]) -> Vec<u8> {
        let k = Self::choose_k(ids);
        let mask = if k == 0 { 0 } else { (1u32 << k) - 1 };
        let mut header = Vec::with_capacity(5);
        header.extend_from_slice(&(ids.len() as u32).to_le_bytes());
        header.push(k);
        let mut bw = BitWriter::new();
        let mut prev = 0u32;
        for &x in ids {
            let d = x.wrapping_sub(prev);
            let q = d >> k;
            let r = d & mask;
            bw.write_unary(q);
            if k > 0 { bw.write_bits(r as u64, k as u32); }
            prev = x;
        }
        let mut out = header;
        out.extend(bw.finish());
        out
    }
    fn decode(&self, bytes: &[u8]) -> Vec<u32> {
        let n = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as usize;
        let k = bytes[4];
        let mut out = Vec::with_capacity(n);
        let mut br = BitReader::new(&bytes[5..]);
        let mut prev = 0u32;
        for _ in 0..n {
            let q = br.read_unary();
            let r = if k > 0 { br.read_bits(k as u32) } else { 0 };
            let d = (q << k) | r;
            let v = prev.wrapping_add(d);
            out.push(v);
            prev = v;
        }
        out
    }
}

/// Encoded size stats for a codec on a corpus of posting lists.
#[derive(Clone, Default)]
pub struct CodecStats {
    pub codec: &'static str,
    pub total_ids: usize,
    pub total_bytes: usize,
}

impl CodecStats {
    pub fn bits_per_id(&self) -> f64 {
        (self.total_bytes * 8) as f64 / self.total_ids.max(1) as f64
    }
}

impl fmt::Display for CodecStats {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:>14}: {:>10} bytes, {:>6.3} bits/id",
               self.codec, self.total_bytes, self.bits_per_id())
    }
}

pub fn measure<C: PostingCodec>(codec: &C, lists: &[Vec<u32>]) -> CodecStats {
    let mut total_bytes = 0usize;
    let mut total_ids = 0usize;
    for l in lists {
        total_bytes += codec.encode(l).len();
        total_ids += l.len();
    }
    CodecStats { codec: codec.name(), total_ids, total_bytes }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn roundtrip<C: PostingCodec>(c: &C, ids: &[u32]) {
        let enc = c.encode(ids);
        let dec = c.decode(&enc);
        assert_eq!(dec, ids, "codec {} roundtrip mismatch", c.name());
    }

    fn sorted_run(n: usize, span: u32, seed: u64) -> Vec<u32> {
        let mut s = seed;
        let mut v = Vec::with_capacity(n);
        for _ in 0..n {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            v.push(((s >> 33) as u32) % span);
        }
        v.sort();
        v.dedup();
        v
    }

    #[test]
    fn empty_roundtrip() {
        roundtrip(&RawU32, &[]);
        roundtrip(&VarInt, &[]);
        roundtrip(&GolombRice, &[]);
    }

    #[test]
    fn small_roundtrip() {
        let ids = vec![3, 10, 11, 42, 42_000, 1_000_000];
        roundtrip(&RawU32, &ids);
        roundtrip(&VarInt, &ids);
        roundtrip(&GolombRice, &ids);
    }

    #[test]
    fn many_roundtrips() {
        for (n, span, seed) in [(0, 1, 1), (1, 10, 2), (1024, 1_000_000, 3),
                                (10_000, 10_000_000, 4), (50_000, 100_000_000, 5)] {
            let ids = sorted_run(n, span, seed);
            roundtrip(&RawU32, &ids);
            roundtrip(&VarInt, &ids);
            roundtrip(&GolombRice, &ids);
        }
    }

    #[test]
    fn choose_k_is_sensible() {
        // dense: mean delta ~1, k should be 0.
        let dense: Vec<u32> = (0..1024).collect();
        assert_eq!(GolombRice::choose_k(&dense), 0);
        // sparse: mean delta ~1024, k ~10.
        let sparse: Vec<u32> = (0..1024).map(|i| i * 1024).collect();
        let k = GolombRice::choose_k(&sparse);
        assert!((9..=11).contains(&k), "k = {}", k);
    }

    #[test]
    fn golomb_rice_beats_raw_on_typical_ivf() {
        // 1M corpus, 1024 lists of ~1000 ids each. GR must beat raw u32.
        let total = 1_000_000u32;
        let per_list = 1000usize;
        let lists: Vec<Vec<u32>> = (0..1024u64).map(|s| sorted_run(per_list, total, s + 7)).collect();
        let raw = measure(&RawU32, &lists);
        let gr = measure(&GolombRice, &lists);
        assert!(gr.total_bytes < raw.total_bytes,
                "GR {} should beat raw {}", gr.total_bytes, raw.total_bytes);
    }
}
