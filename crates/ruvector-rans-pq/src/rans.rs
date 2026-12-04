//! 32-bit rANS, 12-bit probability precision, 16-bit renormalisation.
//!
//! References:
//!   * Duda, "Asymmetric numeral systems" (2009, 2013).
//!   * Giesen, "ryg_rans" (public-domain reference C impl, 2014).
//!
//! Precision constants:
//!   SCALE_BITS = 12  → total probability mass = 4096 per subspace.
//!   RANS_L     = 1<<16  → renormalisation lower bound.
//!   RANS_B     = 1<<16  → emit 16-bit chunks.
//!
//! This keeps each rANS state in `u32`, with safe 32×32→64 arithmetic during
//! encode (`state * SCALE / freq`).

use crate::codec::FreqTable;

const SCALE_BITS: u32 = 12;
const SCALE: u32 = 1 << SCALE_BITS;
const RANS_L: u32 = 1 << 16;

#[derive(Clone)]
pub struct RansTable {
    /// freq[s]: normalised so sum(freq) == SCALE.
    pub freq: [u16; 256],
    /// cum[s]: prefix sum of freq, so cum[256] == SCALE.
    pub cum: [u16; 257],
    /// Reverse LUT indexed by slot (0..SCALE) → symbol.
    pub slot_to_sym: Vec<u8>, // len = SCALE
}

pub fn build_rans_table(raw: &FreqTable) -> RansTable {
    // Normalise so sum == SCALE, preserving nonzero symbols.
    let total: u64 = raw.iter().map(|&x| x as u64).sum();
    let mut freq = [0u16; 256];
    if total == 0 {
        freq[0] = SCALE as u16;
    } else {
        // Scale, rounding.
        let mut acc: u64 = 0;
        for s in 0..256 {
            let f = ((raw[s] as u64) * (SCALE as u64) + total / 2) / total;
            freq[s] = f as u16;
            acc += f;
            if raw[s] > 0 && freq[s] == 0 {
                freq[s] = 1;
                acc += 1;
            }
        }
        // Adjust to hit exactly SCALE by nudging the largest bucket.
        let diff: i64 = SCALE as i64 - acc as i64;
        if diff != 0 {
            let (mut best, mut bestv) = (0usize, 0u16);
            for s in 0..256 {
                if freq[s] > bestv { bestv = freq[s]; best = s; }
            }
            let adj = (freq[best] as i64 + diff).max(1) as u16;
            freq[best] = adj;
        }
    }
    let mut cum = [0u16; 257];
    for s in 0..256 {
        cum[s + 1] = cum[s] + freq[s];
    }
    assert_eq!(cum[256], SCALE as u16, "freq must sum to SCALE");

    let mut slot_to_sym = vec![0u8; SCALE as usize];
    for s in 0..256 {
        let lo = cum[s] as usize;
        let hi = cum[s + 1] as usize;
        for k in lo..hi {
            slot_to_sym[k] = s as u8;
        }
    }
    RansTable { freq, cum, slot_to_sym }
}

/// Encoder: writes bytes to the END of an internal buffer (growing backwards),
/// then flushes the final state as 4 big-endian bytes at the front.
pub struct RansEnc {
    state: u32,
    /// Chunks emitted during renorm, in order (we reverse at `finish`).
    tail: Vec<u16>,
}

impl RansEnc {
    pub fn new() -> Self { RansEnc { state: RANS_L, tail: Vec::new() } }

    #[inline]
    pub fn put(&mut self, t: &RansTable, sym: u8) {
        let f = t.freq[sym as usize] as u32;
        let c = t.cum[sym as usize] as u32;
        debug_assert!(f > 0, "cannot encode zero-frequency symbol");

        // Renormalisation: emit low 16 bits while state is "too large".
        let x_max = ((RANS_L >> SCALE_BITS) << 16) * f;
        let mut x = self.state;
        while x >= x_max {
            self.tail.push((x & 0xFFFF) as u16);
            x >>= 16;
        }
        // Encode step.
        self.state = ((x / f) << SCALE_BITS) + (x % f) + c;
    }

    pub fn finish(self) -> Vec<u8> {
        let RansEnc { state, mut tail } = self;
        tail.reverse();
        let mut out = Vec::with_capacity(4 + tail.len() * 2);
        out.extend_from_slice(&state.to_be_bytes());
        for chunk in tail {
            out.extend_from_slice(&chunk.to_be_bytes());
        }
        out
    }
}

pub struct RansDec<'a> {
    state: u32,
    buf: &'a [u8],
    pos: usize, // next byte to read for renorm
}

impl<'a> RansDec<'a> {
    pub fn new(buf: &'a [u8]) -> Self {
        assert!(buf.len() >= 4, "rANS stream too short");
        let state = u32::from_be_bytes([buf[0], buf[1], buf[2], buf[3]]);
        RansDec { state, buf, pos: 4 }
    }

    #[inline]
    pub fn get(&mut self, t: &RansTable) -> u8 {
        let slot = (self.state & (SCALE - 1)) as u16;
        let sym = t.slot_to_sym[slot as usize];
        let f = t.freq[sym as usize] as u32;
        let c = t.cum[sym as usize] as u32;
        self.state = f * (self.state >> SCALE_BITS) + (slot as u32) - c;
        // Renormalise.
        while self.state < RANS_L && self.pos + 1 < self.buf.len() + 1 {
            if self.pos + 1 >= self.buf.len() + 1 {
                break;
            }
            // Pull next 16-bit chunk if available.
            if self.pos + 2 > self.buf.len() { break; }
            let hi = self.buf[self.pos] as u32;
            let lo = self.buf[self.pos + 1] as u32;
            self.state = (self.state << 16) | (hi << 8) | lo;
            self.pos += 2;
        }
        sym
    }
}
