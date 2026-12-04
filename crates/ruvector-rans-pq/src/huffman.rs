//! Canonical Huffman over 256 symbols.
//!
//! Length-limited to 16 bits so the decoder uses a flat 65 536-entry lookup
//! table (one load, no tree walk). Lengths are computed via package-merge
//! (Larmore / Hirschberg) kept simple since the alphabet is small.

/// Encoder: `(code, len)` per symbol. `code` is right-aligned in u32.
pub struct HuffEnc {
    pub code: [(u32, u8); 256],
}

/// Decoder: flat LUT. For every `max_len`-bit window `w`, we store the symbol
/// whose canonical codeword prefixes `w` and its length.
pub struct HuffDec {
    pub lut: Vec<(u8, u8)>,
    pub max_len: u8,
}

pub fn build_canonical(freq: &[u32; 256]) -> (HuffEnc, HuffDec) {
    let lens = length_limited_huffman(freq, 16);

    // Canonical codes: sort symbols by (len, symbol), assign codes sequentially.
    let mut order: Vec<u16> = (0..256u16).collect();
    order.sort_by_key(|&s| (lens[s as usize], s));

    let mut code_table = [(0u32, 0u8); 256];
    let mut code: u32 = 0;
    let mut prev_len: u8 = 0;
    let mut max_len: u8 = 0;
    for &sym in &order {
        let len = lens[sym as usize];
        if len == 0 { continue; } // unused symbol (freq=0)
        if prev_len != 0 {
            code = (code + 1) << (len - prev_len);
        } else {
            code = 0;
        }
        code_table[sym as usize] = (code, len);
        prev_len = len;
        if len > max_len { max_len = len; }
    }
    // If only one symbol has nonzero freq, give it a 1-bit code (0).
    if max_len == 0 {
        // Degenerate: force symbol 0 to length 1.
        code_table[0] = (0, 1);
        max_len = 1;
    }

    // Build decode LUT of size 1 << max_len.
    let size = 1usize << max_len;
    let mut lut = vec![(0u8, 0u8); size];
    for sym in 0..256usize {
        let (c, l) = code_table[sym];
        if l == 0 { continue; }
        // Codeword `c` of length `l` occupies the top `l` bits of the window;
        // fill all windows that share this prefix.
        let shift = max_len as u32 - l as u32;
        let base = (c << shift) as usize;
        let span = 1usize << shift;
        for e in base..base + span {
            lut[e] = (sym as u8, l);
        }
    }
    (HuffEnc { code: code_table }, HuffDec { lut, max_len })
}

/// Package-merge for length-limited Huffman. Small, O(n * L) coins.
fn length_limited_huffman(freq: &[u32; 256], max_len: u8) -> [u8; 256] {
    // Collect nonzero-frequency symbols as coins of value freq, bit-width 1.
    let mut active: Vec<(u32, u8)> = freq.iter()
        .enumerate()
        .filter(|&(_, &f)| f > 0)
        .map(|(s, &f)| (f, s as u8))
        .collect();
    active.sort_by_key(|&(f, _)| f);
    let n = active.len();
    let mut lens = [0u8; 256];
    if n == 0 { return lens; }
    if n == 1 {
        lens[active[0].1 as usize] = 1;
        return lens;
    }

    // package-merge
    #[derive(Clone)]
    struct Pkg { weight: u64, syms: Vec<u8> }
    let coins: Vec<Pkg> = active.iter()
        .map(|&(f, s)| Pkg { weight: f as u64, syms: vec![s] })
        .collect();

    let mut prev: Vec<Pkg> = coins.clone();
    for _ in 1..max_len {
        let mut packaged: Vec<Pkg> = Vec::with_capacity(prev.len() / 2);
        let mut i = 0;
        while i + 1 < prev.len() {
            let mut syms = prev[i].syms.clone();
            syms.extend_from_slice(&prev[i + 1].syms);
            packaged.push(Pkg { weight: prev[i].weight + prev[i + 1].weight, syms });
            i += 2;
        }
        let mut merged: Vec<Pkg> = packaged.into_iter().chain(coins.iter().cloned()).collect();
        merged.sort_by_key(|p| p.weight);
        prev = merged;
    }
    // Take first 2n-2 items; each symbol's length = how many times it appears.
    let take = (2 * n).saturating_sub(2);
    for p in prev.iter().take(take) {
        for &s in &p.syms {
            lens[s as usize] += 1;
        }
    }
    // Clamp 0 lengths (shouldn't happen for active symbols) and ensure <= max_len.
    for &(_, s) in &active {
        let l = &mut lens[s as usize];
        if *l == 0 { *l = max_len; }
        if *l > max_len { *l = max_len; }
    }
    lens
}
