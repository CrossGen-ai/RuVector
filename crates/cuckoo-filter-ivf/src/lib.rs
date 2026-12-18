//! Cuckoo-filter IVF prefiltering with deletion tombstones.
//!
//! Deployed IVF indexes must support DELETE without immediately compacting
//! posting lists. The usual choice is a bloom-filter tombstone set, but
//! bloom cannot untombstone (no delete), and growing ones get noisy.
//!
//! A cuckoo filter (Fan et al. 2014) stores f-bit fingerprints in a 2-way
//! partial-key cuckoo table. It supports insert, lookup, and *delete* at
//! similar space to bloom with lower false-positive rates for the same bits.
//!
//! This crate wires one cuckoo filter per IVF posting list as an admission
//! test that answers three questions in one lookup:
//!   1. Is this vector id a tombstoned deletion we must skip?
//!   2. Is this vector id present in the posting at all (dedup)?
//!   3. If both filters miss, we can short-circuit the full scan.
//!
//! The crate is runtime-pluggable: an IVF implementation exposes
//! `PostingDeletionFilter`, and this crate supplies two backends
//! (`CuckooFilter` and a bloom baseline) so callers can swap and measure.

pub mod ivf;
pub use ivf::{Posting, PostingEntry};

use ahash::RandomState;
use std::hash::{BuildHasher, Hash, Hasher};

/// Trait implemented by an admission/deletion filter attached to one IVF
/// posting list. Implementations must be stable across process restarts
/// (the fingerprint hash is seeded by a constant held by the IVF index).
pub trait PostingDeletionFilter {
    /// Record that `id` is present in this posting list (or revive it after
    /// a previous delete). Returns true on success, false if the filter is
    /// full and the caller must fall back to a scan-through-tombstones mode.
    fn admit(&mut self, id: u64) -> bool;

    /// Mark `id` as deleted from this posting list. Returns true if the id
    /// was present and is now removed, false if not found.
    fn tombstone(&mut self, id: u64) -> bool;

    /// Returns true if `id` *might* still be a live member of the posting
    /// list (false positives allowed, false negatives never).
    fn might_contain(&self, id: u64) -> bool;

    /// Bytes of memory this filter holds.
    fn bytes(&self) -> usize;

    /// Current load factor in [0.0, 1.0].
    fn load(&self) -> f64;
}

// ---------------------------------------------------------------------------
// Cuckoo filter implementation.
// ---------------------------------------------------------------------------

/// Number of fingerprints per bucket. Fan et al. report 4 as the sweet spot
/// for load factor (~0.95) vs lookup cost (SIMD-friendly).
pub const BUCKET_SIZE: usize = 4;

/// Maximum relocations before an insert gives up and reports "full".
const MAX_KICKS: usize = 500;

/// 8-bit fingerprints — one byte per entry. Longer fingerprints lower the
/// false-positive rate at linear memory cost; 8 bits ≈ 3% FPR with 95% load.
pub type Fingerprint = u8;

/// A cuckoo filter sized to roughly `capacity` items. Internally rounds the
/// number of buckets up to a power of two so the partial-key displacement
/// `b2 = b1 XOR h(fingerprint)` stays inside the table (Fan 2014 §3.2).
pub struct CuckooFilter {
    buckets: Vec<[Fingerprint; BUCKET_SIZE]>,
    mask: usize,
    count: usize,
    hasher: RandomState,
    fp_hasher: RandomState,
}

impl CuckooFilter {
    /// Build a cuckoo filter sized for at least `capacity` fingerprints.
    /// The `seed` is baked into both hashers so the filter is deterministic
    /// across process restarts — the IVF index persists one seed per index.
    pub fn with_capacity(capacity: usize, seed: u64) -> Self {
        let min_buckets = (capacity + BUCKET_SIZE - 1) / BUCKET_SIZE;
        let buckets_pow2 = min_buckets.next_power_of_two().max(2);
        // ahash::RandomState::with_seeds takes four u64 keys; derive them
        // from the single seed with a cheap xor-shuffle so distinct seeds
        // produce independent bucket/fingerprint hashers.
        let s0 = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        let s1 = s0.wrapping_add(0x6A09_E667_F3BC_C908);
        let s2 = s1.wrapping_add(0xBB67_AE85_84CA_A73B);
        let s3 = s2.wrapping_add(0x3C6E_F372_FE94_F82B);
        Self {
            buckets: vec![[0u8; BUCKET_SIZE]; buckets_pow2],
            mask: buckets_pow2 - 1,
            count: 0,
            hasher: RandomState::with_seeds(s0, s1, s2, s3),
            fp_hasher: RandomState::with_seeds(s1, s2, s3, s0),
        }
    }

    #[inline]
    fn primary_index(&self, id: u64) -> usize {
        let mut h = self.hasher.build_hasher();
        id.hash(&mut h);
        (h.finish() as usize) & self.mask
    }

    #[inline]
    fn fingerprint(&self, id: u64) -> Fingerprint {
        let mut h = self.fp_hasher.build_hasher();
        id.hash(&mut h);
        // Reserve 0 as "empty slot"; map a zero fingerprint to 1 so insert
        // can distinguish a miss from a present entry.
        let fp = (h.finish() & 0xFF) as u8;
        if fp == 0 {
            1
        } else {
            fp
        }
    }

    #[inline]
    fn alt_index(&self, i: usize, fp: Fingerprint) -> usize {
        // Partial-key cuckoo: hash the fingerprint and XOR into the index.
        let mut h = self.hasher.build_hasher();
        (fp as u64).hash(&mut h);
        (i ^ (h.finish() as usize)) & self.mask
    }

    fn insert_into_bucket(bucket: &mut [Fingerprint; BUCKET_SIZE], fp: Fingerprint) -> bool {
        for slot in bucket.iter_mut() {
            if *slot == 0 {
                *slot = fp;
                return true;
            }
        }
        false
    }

    fn bucket_contains(bucket: &[Fingerprint; BUCKET_SIZE], fp: Fingerprint) -> bool {
        bucket.iter().any(|&s| s == fp)
    }

    fn delete_from_bucket(bucket: &mut [Fingerprint; BUCKET_SIZE], fp: Fingerprint) -> bool {
        for slot in bucket.iter_mut() {
            if *slot == fp {
                *slot = 0;
                return true;
            }
        }
        false
    }

    /// Core cuckoo insert with partial-key displacement (Fan 2014 Algorithm 1).
    fn insert_fp(&mut self, mut i: usize, mut fp: Fingerprint, rng_state: &mut u64) -> bool {
        if Self::insert_into_bucket(&mut self.buckets[i], fp) {
            self.count += 1;
            return true;
        }
        let mut j = self.alt_index(i, fp);
        if Self::insert_into_bucket(&mut self.buckets[j], fp) {
            self.count += 1;
            return true;
        }
        // Evict: pick between the two candidate buckets randomly, then kick
        // out a random slot until MAX_KICKS runs out.
        for _ in 0..MAX_KICKS {
            // xorshift64* for a cheap in-loop RNG (no heap allocation).
            *rng_state ^= *rng_state << 13;
            *rng_state ^= *rng_state >> 7;
            *rng_state ^= *rng_state << 17;
            let r = *rng_state;
            let candidate = if r & 1 == 0 { i } else { j };
            let slot = ((r >> 1) as usize) % BUCKET_SIZE;
            let evicted = self.buckets[candidate][slot];
            self.buckets[candidate][slot] = fp;
            fp = evicted;
            i = candidate;
            j = self.alt_index(i, fp);
            if Self::insert_into_bucket(&mut self.buckets[j], fp) {
                self.count += 1;
                return true;
            }
        }
        false
    }
}

impl PostingDeletionFilter for CuckooFilter {
    fn admit(&mut self, id: u64) -> bool {
        let fp = self.fingerprint(id);
        let i = self.primary_index(id);
        // If id already present (possibly revived from a tombstone), noop.
        if Self::bucket_contains(&self.buckets[i], fp) {
            return true;
        }
        let j = self.alt_index(i, fp);
        if Self::bucket_contains(&self.buckets[j], fp) {
            return true;
        }
        let mut rng = (id ^ 0x5DEE_CE66D).wrapping_mul(0xA5A5_A5A5_A5A5_A5A5) | 1;
        self.insert_fp(i, fp, &mut rng)
    }

    fn tombstone(&mut self, id: u64) -> bool {
        let fp = self.fingerprint(id);
        let i = self.primary_index(id);
        if Self::delete_from_bucket(&mut self.buckets[i], fp) {
            self.count -= 1;
            return true;
        }
        let j = self.alt_index(i, fp);
        if Self::delete_from_bucket(&mut self.buckets[j], fp) {
            self.count -= 1;
            return true;
        }
        false
    }

    fn might_contain(&self, id: u64) -> bool {
        let fp = self.fingerprint(id);
        let i = self.primary_index(id);
        if Self::bucket_contains(&self.buckets[i], fp) {
            return true;
        }
        let j = self.alt_index(i, fp);
        Self::bucket_contains(&self.buckets[j], fp)
    }

    fn bytes(&self) -> usize {
        self.buckets.len() * BUCKET_SIZE * std::mem::size_of::<Fingerprint>()
            + std::mem::size_of::<Self>()
    }

    fn load(&self) -> f64 {
        let slots = self.buckets.len() * BUCKET_SIZE;
        self.count as f64 / slots as f64
    }
}

// ---------------------------------------------------------------------------
// Bloom-filter baseline (no delete; tombstones use a second bloom).
// ---------------------------------------------------------------------------

/// A plain Bloom filter with k independent hash functions derived from the
/// 128-bit (seed, counter) pair. Does not support delete, so a tombstoned
/// id stays "deleted" forever even after re-insert — this is the central
/// disadvantage the cuckoo filter fixes.
pub struct BloomFilter {
    bits: Vec<u64>,
    bit_mask: usize,
    k: u32,
    count: usize,
    hasher: RandomState,
}

impl BloomFilter {
    /// Size the bloom for `capacity` items at ~fpr false-positive rate.
    /// m = -n*ln(fpr)/ln(2)^2, k = (m/n)*ln(2).
    pub fn with_capacity(capacity: usize, fpr: f64, seed: u64) -> Self {
        let ln2 = std::f64::consts::LN_2;
        let m = (-(capacity as f64) * fpr.ln() / (ln2 * ln2)).ceil() as usize;
        let m_pow2 = m.next_power_of_two().max(64);
        let k = ((m_pow2 as f64 / capacity as f64) * ln2).round().max(1.0) as u32;
        let s0 = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        let s1 = s0.wrapping_add(0x6A09_E667_F3BC_C908);
        Self {
            bits: vec![0u64; m_pow2 / 64],
            bit_mask: m_pow2 - 1,
            k,
            count: 0,
            hasher: RandomState::with_seeds(s0, s1, s0 ^ s1, !s0),
        }
    }

    #[inline]
    fn indices(&self, id: u64) -> impl Iterator<Item = usize> + '_ {
        let mut h1 = self.hasher.build_hasher();
        id.hash(&mut h1);
        let base = h1.finish();
        let step = base.rotate_left(32) | 1;
        let mask = self.bit_mask;
        (0..self.k).map(move |i| (base.wrapping_add(step.wrapping_mul(i as u64)) as usize) & mask)
    }
}

impl PostingDeletionFilter for BloomFilter {
    fn admit(&mut self, id: u64) -> bool {
        let idxs: Vec<usize> = self.indices(id).collect();
        for idx in idxs {
            self.bits[idx >> 6] |= 1u64 << (idx & 63);
        }
        self.count += 1;
        true
    }

    fn tombstone(&mut self, _id: u64) -> bool {
        // Bloom cannot delete — this is the point of the comparison.
        // Callers that need tombstoning with bloom must keep a *second*
        // bloom of deletions and union with it at query time.
        false
    }

    fn might_contain(&self, id: u64) -> bool {
        self.indices(id)
            .all(|idx| (self.bits[idx >> 6] >> (idx & 63)) & 1 == 1)
    }

    fn bytes(&self) -> usize {
        self.bits.len() * 8 + std::mem::size_of::<Self>()
    }

    fn load(&self) -> f64 {
        let set: u64 = self.bits.iter().map(|w| w.count_ones() as u64).sum();
        set as f64 / (self.bits.len() * 64) as f64
    }
}

// ---------------------------------------------------------------------------
// Dual-bloom baseline: one bloom for membership, one for tombstones.
// ---------------------------------------------------------------------------

pub struct DualBloom {
    present: BloomFilter,
    tomb: BloomFilter,
}

impl DualBloom {
    pub fn with_capacity(capacity: usize, fpr: f64, seed: u64) -> Self {
        Self {
            present: BloomFilter::with_capacity(capacity, fpr, seed),
            tomb: BloomFilter::with_capacity(capacity, fpr, seed ^ 0xDEADBEEF),
        }
    }
}

impl PostingDeletionFilter for DualBloom {
    fn admit(&mut self, id: u64) -> bool {
        self.present.admit(id)
    }

    fn tombstone(&mut self, id: u64) -> bool {
        self.tomb.admit(id)
    }

    fn might_contain(&self, id: u64) -> bool {
        self.present.might_contain(id) && !self.tomb.might_contain(id)
    }

    fn bytes(&self) -> usize {
        self.present.bytes() + self.tomb.bytes()
    }

    fn load(&self) -> f64 {
        self.present.load()
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use rand::prelude::*;

    #[test]
    fn cuckoo_round_trip_admit_and_lookup() {
        let mut cf = CuckooFilter::with_capacity(10_000, 0xC0DE);
        for i in 0..5_000u64 {
            assert!(cf.admit(i), "admit failed at {i} (load {})", cf.load());
        }
        for i in 0..5_000u64 {
            assert!(cf.might_contain(i), "lost id {i}");
        }
    }

    #[test]
    fn cuckoo_tombstone_removes_lookup() {
        let mut cf = CuckooFilter::with_capacity(10_000, 0xC0DE);
        for i in 0..1_000u64 {
            assert!(cf.admit(i));
        }
        for i in 0..500u64 {
            assert!(cf.tombstone(i), "could not tombstone {i}");
        }
        // Tombstoned ids may collide on fingerprints with others; measure
        // the rate rather than demanding exact zero, since 8-bit fps alias.
        let still_present = (0..500u64).filter(|&i| cf.might_contain(i)).count();
        assert!(
            still_present < 25,
            "too many tombstoned ids still return true: {still_present}"
        );
    }

    #[test]
    fn cuckoo_revive_after_tombstone() {
        let mut cf = CuckooFilter::with_capacity(1_000, 7);
        for i in 0..100u64 {
            cf.admit(i);
        }
        for i in 0..100u64 {
            cf.tombstone(i);
        }
        for i in 0..100u64 {
            assert!(cf.admit(i), "revive failed at {i}");
            assert!(cf.might_contain(i));
        }
    }

    #[test]
    fn bloom_cannot_delete() {
        let mut bf = BloomFilter::with_capacity(1_000, 0.01, 1);
        bf.admit(42);
        assert!(bf.might_contain(42));
        assert!(!bf.tombstone(42));
        assert!(bf.might_contain(42)); // still there — the whole point
    }

    #[test]
    fn dual_bloom_hides_tombstoned() {
        let mut db = DualBloom::with_capacity(1_000, 0.01, 1);
        db.admit(42);
        assert!(db.might_contain(42));
        db.tombstone(42);
        assert!(!db.might_contain(42));
    }

    /// False-positive rate measurement. 10k distinct items admitted,
    /// 10k out-of-set lookups counted. Numbers reported in the research doc.
    #[test]
    fn cuckoo_fpr_measurement() {
        let n = 10_000usize;
        let mut cf = CuckooFilter::with_capacity(n * 2, 0xC001_C0DE);
        let mut rng = StdRng::seed_from_u64(1);
        let mut present = Vec::with_capacity(n);
        for _ in 0..n {
            let id: u64 = rng.gen();
            if cf.admit(id) {
                present.push(id);
            }
        }
        let mut fp_count = 0usize;
        let trials = 10_000;
        for _ in 0..trials {
            let probe: u64 = rng.gen();
            if !present.contains(&probe) && cf.might_contain(probe) {
                fp_count += 1;
            }
        }
        let fpr = fp_count as f64 / trials as f64;
        // 8-bit fingerprints predict ~2.3% (2 * 2^-8 for 2-bucket probe).
        assert!(fpr < 0.05, "cuckoo FPR too high: {fpr}");
        println!("cuckoo FPR = {fpr:.4} bytes = {}", cf.bytes());
    }
}
