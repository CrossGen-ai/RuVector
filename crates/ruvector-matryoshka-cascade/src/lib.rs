//! Matryoshka Representation Learning (MRL) prefix-cascade search.
//!
//! Modern embedding models (OpenAI `text-embedding-3`, Nomic v1.5, Snowflake
//! Arctic, Stella, Mixedbread `mxbai-embed-large-v1`) are trained with an
//! MRL objective: a short prefix of each embedding is itself a usable
//! embedding. This enables a two-stage retrieval cascade:
//!
//!   1. Score every vector by its `p`-dim prefix (cheap, SIMD-friendly).
//!   2. Rerank the top `k_short` candidates by the full `d`-dim vector.
//!
//! This crate implements three reference backends so callers can measure
//! the recall/latency tradeoff on their own data:
//!
//!   * [`FullScan`]        — baseline: brute-force full-d cosine.
//!   * [`PrefixOnlyScan`]  — brute-force p-d cosine, no rerank.
//!   * [`MrlCascade`]      — prefix shortlist + full-d rerank.
//!
//! All three implement [`VectorSearch`] so they are swappable in
//! benchmarks and downstream code.

#![forbid(unsafe_code)]

pub mod backends;
pub mod data;

pub use backends::{FullScan, MrlCascade, PrefixOnlyScan};
pub use data::{MrlDataset, generate_mrl_dataset};

/// A ranked search hit: `(doc_id, similarity)`. Higher score = closer.
pub type Hit = (u32, f32);

/// Common search contract every backend implements.
pub trait VectorSearch {
    /// Return the top-`k` neighbors of `query` by cosine similarity.
    fn search(&self, query: &[f32], k: usize) -> Vec<Hit>;
    /// Name used in benchmark tables.
    fn name(&self) -> &'static str;
}

/// L2-normalize a vector in place. Zero-norm vectors are left untouched.
pub fn l2_normalize(v: &mut [f32]) {
    let n2: f32 = v.iter().map(|x| x * x).sum();
    if n2 <= 0.0 {
        return;
    }
    let inv = n2.sqrt().recip();
    for x in v.iter_mut() {
        *x *= inv;
    }
}

/// Dot product of two equal-length slices.
#[inline]
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let mut acc = 0.0f32;
    for i in 0..a.len() {
        acc += a[i] * b[i];
    }
    acc
}

/// Recall@k of `got` against the gold top-k set `gold`.
pub fn recall_at_k(got: &[Hit], gold: &[Hit], k: usize) -> f32 {
    let k = k.min(gold.len()).min(got.len());
    if k == 0 {
        return 0.0;
    }
    let gold_set: std::collections::HashSet<u32> =
        gold.iter().take(k).map(|(id, _)| *id).collect();
    let hit = got
        .iter()
        .take(k)
        .filter(|(id, _)| gold_set.contains(id))
        .count();
    hit as f32 / k as f32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn l2_normalize_unit_norm() {
        let mut v = vec![3.0, 4.0];
        l2_normalize(&mut v);
        let n: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!((n - 1.0).abs() < 1e-6);
    }

    #[test]
    fn dot_agrees_with_reference() {
        let a = vec![1.0, 2.0, 3.0];
        let b = vec![4.0, 5.0, 6.0];
        assert!((dot(&a, &b) - 32.0).abs() < 1e-6);
    }

    #[test]
    fn recall_perfect_when_sets_match() {
        let gold: Vec<Hit> = (0..10).map(|i| (i, 1.0 - i as f32 * 0.01)).collect();
        assert!((recall_at_k(&gold, &gold, 10) - 1.0).abs() < 1e-6);
    }

    #[test]
    fn recall_zero_when_disjoint() {
        let gold: Vec<Hit> = (0..10).map(|i| (i, 1.0)).collect();
        let got: Vec<Hit> = (20..30).map(|i| (i, 1.0)).collect();
        assert_eq!(recall_at_k(&got, &gold, 10), 0.0);
    }
}
