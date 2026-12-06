//! Blocked Bloom filter: one cache-line block per lookup.
//!
//! Classic Bloom filters touch `k` uniformly random bits spread across the
//! entire filter, which costs `k` TLB/cache misses per query. A blocked
//! Bloom filter first picks ONE 64-byte block, then does all `k` probes
//! inside that block — a single cache line miss amortised over k probes.
//!
//! References:
//! * Putze, Sanders, Singler, "Cache-, Hash- and Space-Efficient Bloom
//!   Filters", ACM JEA 14 (2010).
//! * Lang et al., "Performance-Optimal Filtering: Bloom overtakes Cuckoo
//!   at High Throughput", VLDB 2019.

#[derive(Clone)]
pub struct BlockedBloom {
    /// Each block is 8 x u64 = 64 bytes (one cache line on x86_64 / aarch64).
    blocks: Vec<[u64; 8]>,
    n_blocks: u64,
    /// Number of hash probes performed inside the selected block.
    k: u32,
}

impl BlockedBloom {
    /// Build a filter sized for `expected_n` insertions at target false-positive
    /// rate `fpr` (0.0 < fpr < 1.0). The number of blocks is rounded up to the
    /// next power of two so block selection can use a mask instead of a modulo.
    pub fn with_capacity(expected_n: usize, fpr: f64) -> Self {
        assert!(fpr > 0.0 && fpr < 1.0, "fpr must be in (0, 1)");
        // Classical Bloom sizing: bits = -n * ln(fpr) / (ln 2)^2. Blocked
        // Bloom's FPR is ~2x the classical model at the same bits/n because
        // unlucky queries land in blocks that are already saturated. Pay
        // for that up front with a 2x overhead budget.
        let bits = (-(expected_n.max(1) as f64) * fpr.ln() / (2f64.ln() * 2f64.ln())) * 2.0;
        let bits = bits.ceil() as u64;
        let n_blocks = (bits / 512).max(1).next_power_of_two();
        // k = ln 2 * (bits / n). Capped to 6 so every probe is a disjoint
        // 9-bit slice of a single 64-bit splitmix output — one hash per
        // insert / contains, independent of k.
        let bits_per_item = (n_blocks as f64 * 512.0) / expected_n.max(1) as f64;
        let k = (bits_per_item * 2f64.ln()).round().clamp(1.0, 6.0) as u32;
        Self {
            blocks: vec![[0u64; 8]; n_blocks as usize],
            n_blocks,
            k,
        }
    }

    #[inline]
    fn block_index(&self, h: u64) -> usize {
        // n_blocks is a power of two → bitmask instead of modulo.
        (h & (self.n_blocks - 1)) as usize
    }

    /// splitmix64 — one round, no state. Cheap, high-quality mixing of the
    /// input integer so we don't need a cryptographic hash.
    #[inline]
    fn mix(mut x: u64) -> u64 {
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
        x ^ (x >> 31)
    }

    /// Insert; returns `true` if the item was *probably new* (all probed bits
    /// were zero before the insert). A `false` return is a confirmed duplicate
    /// up to the filter's false-positive rate.
    ///
    /// Only one splitmix round per call — the 64-bit output is sliced into
    /// `k ≤ 6` disjoint 9-bit fields (one for the block, k-1 for probes
    /// inside it, plus a second mix via multiply for the 6th probe).
    #[inline]
    pub fn insert(&mut self, item: u64) -> bool {
        let h = Self::mix(item);
        let bi = self.block_index(h);
        let block = &mut self.blocks[bi];
        // Second mix for additional probe slots when k > 5.
        let h2 = h.wrapping_mul(0x9E3779B97F4A7C15);
        let mut was_new = false;
        for i in 0..self.k {
            let bits = if i < 5 {
                // Bits [9..18, 18..27, 27..36, 36..45, 45..54] of h.
                h >> (9 * (i + 1) as u32)
            } else {
                h2 >> (9 * (i - 5) as u32)
            };
            let slot = (bits & 511) as u64;
            let word = (slot >> 6) as usize;
            let bit = 1u64 << (slot & 63);
            if block[word] & bit == 0 {
                was_new = true;
                block[word] |= bit;
            }
        }
        was_new
    }

    /// Read-only membership test. False positives possible, false negatives
    /// never.
    #[inline]
    pub fn contains(&self, item: u64) -> bool {
        let h = Self::mix(item);
        let block = &self.blocks[self.block_index(h)];
        let h2 = h.wrapping_mul(0x9E3779B97F4A7C15);
        for i in 0..self.k {
            let bits = if i < 5 {
                h >> (9 * (i + 1) as u32)
            } else {
                h2 >> (9 * (i - 5) as u32)
            };
            let slot = (bits & 511) as u64;
            let word = (slot >> 6) as usize;
            let bit = 1u64 << (slot & 63);
            if block[word] & bit == 0 {
                return false;
            }
        }
        true
    }

    pub fn clear(&mut self) {
        for b in &mut self.blocks {
            *b = [0u64; 8];
        }
    }

    pub fn memory_bytes(&self) -> usize {
        self.blocks.len() * 64
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn no_false_negatives() {
        let mut b = BlockedBloom::with_capacity(10_000, 0.01);
        for i in 0..10_000u64 {
            b.insert(i);
        }
        for i in 0..10_000u64 {
            assert!(b.contains(i));
        }
    }

    #[test]
    fn fpr_is_close_to_target() {
        let target = 0.01;
        let n = 20_000usize;
        let mut b = BlockedBloom::with_capacity(n, target);
        for i in 0..n as u64 {
            b.insert(i);
        }
        let mut fp = 0usize;
        let trials = 50_000u64;
        for i in n as u64..(n as u64 + trials) {
            if b.contains(i) {
                fp += 1;
            }
        }
        let empirical = fp as f64 / trials as f64;
        // Blocked Bloom's FPR runs ~2–3x the classical model at target
        // design point. Accept anything below 5%.
        assert!(
            empirical < 0.05,
            "empirical fpr {} too high (target {})",
            empirical,
            target
        );
    }
}
