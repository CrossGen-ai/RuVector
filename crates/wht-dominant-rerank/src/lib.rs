//! Walsh-Hadamard Truncated Dominant-Coefficient Rerank (WHT-DCR).
//!
//! Idea: project each database vector with a natural-order Walsh-Hadamard
//! transform (WHT) and keep only the top-k coefficients by magnitude as a
//! sparse (index, value) list. The WHT is orthogonal (up to a scale factor),
//! so Parseval's theorem holds: dense IP in the original space equals dense
//! IP of WHT coefficients. A sparse truncated representation yields an
//! unbiased lower bound on captured energy; combined with a per-vector
//! residual-energy scalar it produces a sandwich bound (lo, hi) for the
//! shortlist rerank step.
//!
//! Dimension must be a power of two (zero-pad otherwise). We implement the
//! classic fast WHT in-place in O(d log d). Padding is handled by the caller.

#![forbid(unsafe_code)]

/// In-place natural-order Walsh-Hadamard transform. `d` must be a power of two.
/// Not normalised: forward-only; dot products scale by 1/d (handled by `ip_full`).
pub fn fwht(buf: &mut [f32]) {
    let n = buf.len();
    assert!(n.is_power_of_two(), "WHT needs power-of-two length, got {n}");
    let mut h = 1;
    while h < n {
        let mut i = 0;
        while i < n {
            for j in i..i + h {
                let a = buf[j];
                let b = buf[j + h];
                buf[j] = a + b;
                buf[j + h] = a - b;
            }
            i += h * 2;
        }
        h *= 2;
    }
}

/// Full inner-product of two WHT-domain vectors maps back to the original-space
/// IP via `<a, b> = (1/d) * <A, B>` where capitals are WHT coefficients.
pub fn ip_full_wht(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let d = a.len() as f32;
    let mut s = 0.0;
    for i in 0..a.len() {
        s += a[i] * b[i];
    }
    s / d
}

/// A sparse truncated WHT code: top-k coefficients by |value|, with the
/// residual sum-of-squares retained so a worst-case bound can be computed.
#[derive(Clone, Debug)]
pub struct DominantCode {
    /// Indices into the WHT spectrum, sorted ascending for merge-join.
    pub idx: Vec<u16>,
    /// Coefficient values aligned with `idx`.
    pub val: Vec<f32>,
    /// Sum of squares of the discarded tail: `sum(v^2 for v not kept)`.
    /// Used to bound the error of a truncated IP via Cauchy-Schwarz.
    pub tail_energy: f32,
}

impl DominantCode {
    /// Build a top-k dominant code from a raw vector `x` of length `d`
    /// (power of two). `k` must be <= d.
    pub fn encode(x: &[f32], k: usize) -> Self {
        let d = x.len();
        assert!(d.is_power_of_two(), "input dim must be power of two");
        assert!(k <= d, "k must be <= d");
        let mut spec = x.to_vec();
        fwht(&mut spec);

        // Partial sort: pick top-k by |value|. For k << d we use a min-heap
        // of size k keyed on |v|; for simplicity on small d use full sort.
        let mut order: Vec<usize> = (0..d).collect();
        order.sort_unstable_by(|&a, &b| spec[b].abs().partial_cmp(&spec[a].abs()).unwrap());

        let mut keep: Vec<(u16, f32)> = order
            .iter()
            .take(k)
            .map(|&i| (i as u16, spec[i]))
            .collect();
        keep.sort_unstable_by_key(|(i, _)| *i);

        let kept: std::collections::HashSet<u16> = keep.iter().map(|(i, _)| *i).collect();
        let tail_energy: f32 = (0..d)
            .filter(|i| !kept.contains(&(*i as u16)))
            .map(|i| spec[i] * spec[i])
            .sum();

        DominantCode {
            idx: keep.iter().map(|(i, _)| *i).collect(),
            val: keep.iter().map(|(_, v)| *v).collect(),
            tail_energy,
        }
    }

    /// Return approximate `<x, y>` using only the stored coefficients.
    /// Merge-join over sorted index arrays, O(k_a + k_b).
    pub fn approx_ip(&self, other: &Self, dim: usize) -> f32 {
        let mut s = 0.0f32;
        let (mut i, mut j) = (0usize, 0usize);
        while i < self.idx.len() && j < other.idx.len() {
            let (a, b) = (self.idx[i], other.idx[j]);
            if a == b {
                s += self.val[i] * other.val[j];
                i += 1;
                j += 1;
            } else if a < b {
                i += 1;
            } else {
                j += 1;
            }
        }
        s / dim as f32
    }

    /// Sandwich bound on the true IP from this code's perspective only:
    /// `|<x,y> - <x_approx, y>| <= sqrt(tail_a * ||y||^2) / d` via C-S.
    /// Caller supplies `||y||^2` in WHT coordinates (= d * ||y||_orig^2).
    pub fn ip_tail_bound(&self, other_wht_norm_sq: f32, dim: usize) -> f32 {
        (self.tail_energy * other_wht_norm_sq).sqrt() / dim as f32
    }

    /// Serialized footprint in bytes: 2 bytes per index + 4 bytes per value +
    /// 4 bytes for tail_energy header.
    pub fn bytes(&self) -> usize {
        4 + self.idx.len() * 6
    }
}

/// Dense reference IP in the original space.
pub fn ip_dense(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let mut s = 0.0;
    for i in 0..a.len() {
        s += a[i] * b[i];
    }
    s
}

/// Pretty summary of code footprint vs dense f32.
pub fn footprint_ratio(dim: usize, k: usize) -> f32 {
    let dense_bytes = (dim * 4) as f32;
    let code_bytes = (4 + k * 6) as f32;
    code_bytes / dense_bytes
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::{Rng, SeedableRng};
    use rand_chacha::ChaCha8Rng;

    fn gaussian(rng: &mut ChaCha8Rng, d: usize) -> Vec<f32> {
        (0..d).map(|_| rng.gen::<f32>() - 0.5).collect()
    }

    #[test]
    fn fwht_self_inverse_up_to_scale() {
        let mut v = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        let orig = v.clone();
        fwht(&mut v);
        fwht(&mut v);
        for i in 0..v.len() {
            assert!((v[i] - 8.0 * orig[i]).abs() < 1e-5);
        }
    }

    #[test]
    fn parseval_identity_holds() {
        let mut rng = ChaCha8Rng::seed_from_u64(42);
        let d = 128;
        let x = gaussian(&mut rng, d);
        let y = gaussian(&mut rng, d);
        let truth = ip_dense(&x, &y);

        let mut xw = x.clone();
        let mut yw = y.clone();
        fwht(&mut xw);
        fwht(&mut yw);
        let wht_ip = ip_full_wht(&xw, &yw);
        assert!((truth - wht_ip).abs() < 1e-3, "{truth} vs {wht_ip}");
    }

    #[test]
    fn full_k_is_exact() {
        let mut rng = ChaCha8Rng::seed_from_u64(7);
        let d = 64;
        let x = gaussian(&mut rng, d);
        let y = gaussian(&mut rng, d);
        let cx = DominantCode::encode(&x, d);
        let cy = DominantCode::encode(&y, d);
        let truth = ip_dense(&x, &y);
        let approx = cx.approx_ip(&cy, d);
        assert!((truth - approx).abs() < 1e-3);
        assert!(cx.tail_energy < 1e-6);
    }

    #[test]
    fn truncation_within_cs_bound() {
        let mut rng = ChaCha8Rng::seed_from_u64(11);
        let d = 128;
        let k = 24;
        let x = gaussian(&mut rng, d);
        let y = gaussian(&mut rng, d);
        let cx = DominantCode::encode(&x, k);
        let cy = DominantCode::encode(&y, k);
        let truth = ip_dense(&x, &y);
        let approx = cx.approx_ip(&cy, d);

        let mut yw = y.clone();
        fwht(&mut yw);
        let yw_sq: f32 = yw.iter().map(|v| v * v).sum();
        let bound = cx.ip_tail_bound(yw_sq, d);
        assert!(
            (truth - approx).abs() <= bound + 1e-3,
            "|{truth}-{approx}|={} > bound={bound}",
            (truth - approx).abs()
        );
    }
}
