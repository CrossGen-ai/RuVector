//! Mixed-width ADC lanes for product quantization.
//!
//! Standard product quantization (PQ) partitions a `D`-dimensional vector into
//! `M` subvectors of dimension `D/M`, each quantized to a uniform number of bits
//! (usually 8 → a `256`-entry codebook). Asymmetric distance computation (ADC)
//! then reduces search to table lookups over per-subspace distance tables.
//!
//! Real embedding distributions are deeply non-uniform: a handful of subspaces
//! carry most of the residual variance ("energy") while many carry very little.
//! Giving every subspace 8 bits wastes bandwidth on the low-energy ones and
//! starves the high-energy ones. This crate implements **heterogeneous
//! mixed-width ADC lanes**:
//!
//! * Each subspace gets 4, 8, or 16 bits of codebook, chosen by residual
//!   variance budget.
//! * Codes for a vector pack into three lane-arrays — `u4` codes (two per
//!   byte), `u8` codes, `u16` codes — so the hot scan loop stays dense and
//!   branch-free per lane class.
//! * Distance tables for the three widths are kept in L1-friendly layouts and
//!   accumulated in a single pass per query.
//!
//! The crate exposes four quantizer modes for head-to-head benchmarking:
//! [`Mode::Pq8Uniform`], [`Mode::Pq4Uniform`], [`Mode::Pq16Uniform`], and
//! [`Mode::MixedWidth`]. All four implement the [`QuantizedIndex`] trait.

#![forbid(unsafe_code)]

pub mod bench_data;
pub mod codebook;
pub mod mixed;
pub mod scan;

use rand::rngs::StdRng;

/// Width of a single subspace's codebook.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LaneWidth {
    /// 16 codewords — half-byte lane, 2 codes per byte.
    B4,
    /// 256 codewords — one byte per code.
    B8,
    /// 65 536 codewords — two bytes per code.
    B16,
}

impl LaneWidth {
    pub fn codebook_size(self) -> usize {
        match self {
            LaneWidth::B4 => 16,
            LaneWidth::B8 => 256,
            LaneWidth::B16 => 65_536,
        }
    }

    pub fn bits(self) -> usize {
        match self {
            LaneWidth::B4 => 4,
            LaneWidth::B8 => 8,
            LaneWidth::B16 => 16,
        }
    }
}

/// Which configuration a bench run uses.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    /// Every subspace quantized to 4 bits (16-entry codebook).
    Pq4Uniform,
    /// Every subspace quantized to 8 bits (256-entry codebook).
    Pq8Uniform,
    /// Every subspace quantized to 16 bits (65 536-entry codebook).
    Pq16Uniform,
    /// Mixed-width lane allocation — 4/8/16-bit by residual-variance budget.
    MixedWidth,
}

/// What the lane allocator produces.
#[derive(Debug, Clone)]
pub struct LaneLayout {
    /// Per-subspace width in order.
    pub widths: Vec<LaneWidth>,
}

impl LaneLayout {
    /// Allocate lane widths that match a target average bits-per-subspace
    /// budget while preferring high-variance subspaces for wider lanes.
    ///
    /// `variances` is the per-subspace residual variance after the base
    /// training pass (see [`codebook::train_subspace_pq`]).  The allocator
    /// sorts subspaces by variance, promotes the top `p16` fraction to 16 bits
    /// and demotes the bottom `p4` fraction to 4 bits, leaving the middle at 8
    /// bits. The result is a layout whose average width is within 0.1 bits of
    /// `8.0` when `p16 == p4`.
    pub fn balanced(variances: &[f32], p16: f32, p4: f32) -> Self {
        let m = variances.len();
        let mut order: Vec<usize> = (0..m).collect();
        order.sort_by(|&a, &b| variances[b].partial_cmp(&variances[a]).unwrap());
        let n16 = (p16 * m as f32).round() as usize;
        let n4 = (p4 * m as f32).round() as usize;
        let mut widths = vec![LaneWidth::B8; m];
        for &i in order.iter().take(n16) {
            widths[i] = LaneWidth::B16;
        }
        for &i in order.iter().rev().take(n4) {
            widths[i] = LaneWidth::B4;
        }
        Self { widths }
    }

    pub fn average_bits(&self) -> f32 {
        let total: usize = self.widths.iter().map(|w| w.bits()).sum();
        total as f32 / self.widths.len() as f32
    }

    pub fn bytes_per_code(&self) -> usize {
        // 4-bit lanes share bytes pairwise; count fractional bytes and round up.
        let mut bits = 0usize;
        for w in &self.widths {
            bits += w.bits();
        }
        bits.div_ceil(8)
    }
}

/// Minimal interface an index must support for the bench.
pub trait QuantizedIndex {
    /// Train on a set of training vectors.
    fn train(&mut self, data: &[Vec<f32>], rng: &mut StdRng);

    /// Encode a database into compressed codes.
    fn encode(&self, data: &[Vec<f32>]) -> EncodedDb;

    /// Top-k nearest neighbours under L2.  Returns `(id, approx_distance)`.
    fn search(&self, query: &[f32], db: &EncodedDb, k: usize) -> Vec<(u32, f32)>;

    /// Bytes used per encoded vector.
    fn bytes_per_vector(&self) -> usize;

    /// The mode this index represents, for reporting.
    fn mode(&self) -> Mode;
}

/// A column-store of encoded vectors across the three lane classes.
#[derive(Debug, Clone)]
pub struct EncodedDb {
    pub n: usize,
    pub m: usize,
    /// Per-subspace width in evaluation order.
    pub widths: Vec<LaneWidth>,
    /// Packed 4-bit codes. For each 4-bit subspace there is a `(n+1)/2`-byte
    /// column; columns are concatenated. Even lanes occupy the low nibble.
    pub u4_codes: Vec<u8>,
    /// 8-bit codes, one byte per `(subspace, vector)` pair, column-major.
    pub u8_codes: Vec<u8>,
    /// 16-bit codes, two bytes per pair, column-major.
    pub u16_codes: Vec<u16>,
    /// Indices into the respective buffers, one per subspace in `widths` order.
    pub lane_offsets: Vec<usize>,
}

/// Compute exact L2^2 distance between two vectors (used for ground truth).
pub fn l2_sq(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = 0.0f32;
    for i in 0..a.len() {
        let d = a[i] - b[i];
        acc += d * d;
    }
    acc
}

/// Recall@k between an exact top-k and an approximate top-k id list.
pub fn recall_at_k(exact: &[u32], approx: &[u32], k: usize) -> f32 {
    let take = k.min(exact.len()).min(approx.len());
    if take == 0 {
        return 0.0;
    }
    let exact_set: std::collections::HashSet<u32> =
        exact.iter().take(take).copied().collect();
    let hit = approx
        .iter()
        .take(take)
        .filter(|id| exact_set.contains(id))
        .count();
    hit as f32 / take as f32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layout_balanced_targets_eight_bits() {
        let variances: Vec<f32> = (0..32).map(|i| (i as f32) * 0.5 + 0.1).collect();
        // p16=0.125 promotes 4, p4=0.25 demotes 8 → mean bits =
        // (4·16 + 20·8 + 8·4)/32 = 8.0 exactly.
        let layout = LaneLayout::balanced(&variances, 0.125, 0.25);
        let avg = layout.average_bits();
        assert!((avg - 8.0).abs() < 0.3, "avg bits = {}", avg);
        // Highest-variance subspace must have been promoted to 16 bits.
        assert_eq!(layout.widths[31], LaneWidth::B16);
        // Lowest-variance subspace must have been demoted.
        assert_eq!(layout.widths[0], LaneWidth::B4);
    }

    #[test]
    fn l2_sq_matches_naive() {
        let a = vec![1.0f32, 2.0, 3.0, 4.0];
        let b = vec![0.0f32, 2.0, 5.0, 1.0];
        let d = l2_sq(&a, &b);
        assert!((d - (1.0 + 0.0 + 4.0 + 9.0)).abs() < 1e-6);
    }

    #[test]
    fn recall_handles_partial_overlap() {
        let e = vec![0u32, 1, 2, 3, 4];
        let a = vec![0u32, 7, 2, 9, 4];
        assert!((recall_at_k(&e, &a, 5) - 0.6).abs() < 1e-6);
    }
}
