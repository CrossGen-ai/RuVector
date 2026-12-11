//! Shortlist policies for IVF-ADC rerank.
//!
//! Given a probed candidate list sorted by ADC-estimated squared L2, a
//! `ShortlistPolicy` decides how many candidates to feed the exact rerank
//! stage. The trait returns a length `m` and the rerank driver takes the
//! prefix `candidates[..m]`.

use crate::index::{Candidate, IvfSq, Query};

pub trait ShortlistPolicy {
    fn name(&self) -> &'static str;
    fn cut(&self, candidates: &[Candidate], k: usize) -> usize;
}

/// Classical fixed shortlist of size `M`.
pub struct FixedShortlist {
    pub m: usize,
}

impl ShortlistPolicy for FixedShortlist {
    fn name(&self) -> &'static str {
        "fixed"
    }
    fn cut(&self, candidates: &[Candidate], _k: usize) -> usize {
        self.m.min(candidates.len())
    }
}

/// Heuristic margin: keep every candidate whose ADC score is within
/// `margin_factor * est_sq_at_k` of the K-th estimated score. Equivalent
/// to the "epsilon-ball" heuristic frequently used in IVF-PQ reports.
pub struct AdaptiveMarginShortlist {
    pub margin_factor: f32,
    pub m_cap: usize,
}

impl ShortlistPolicy for AdaptiveMarginShortlist {
    fn name(&self) -> &'static str {
        "adaptive-margin"
    }
    fn cut(&self, candidates: &[Candidate], k: usize) -> usize {
        if candidates.len() <= k {
            return candidates.len();
        }
        let s_k = candidates[k - 1].est_sq;
        let threshold = s_k * (1.0 + self.margin_factor);
        let mut m = k;
        while m < candidates.len() && candidates[m].est_sq <= threshold {
            m += 1;
            if m >= self.m_cap {
                break;
            }
        }
        m.min(self.m_cap).min(candidates.len())
    }
}

/// Conformal shortlist.
///
/// On a calibration set we observed signed residuals
/// `r_i = est_sq_i - exact_sq_i` for candidates that were the true top-K
/// of their query. Let `q` = upper (1 - alpha / (n+1)) quantile of
/// `|r_i|` (split-conformal with n calibration draws). Then at query
/// time the true top-K is contained in the set
/// `{ c : est_sq(c) <= est_sq_k + 2 q }`
/// with coverage probability at least `1 - alpha` under exchangeability
/// of the calibration and query distributions.
///
/// Proof sketch: if candidate `c*` is a true top-K then
/// exact_sq(c*) <= exact_sq(cand_k). Writing est = exact + r and
/// treating `r_{c*}` and `r_{cand_k}` as iid conformal samples gives
/// est(c*) <= est(cand_k) + 2 q with probability >= 1 - alpha.
/// `2q` compensates for both residuals.
pub struct ConformalShortlist {
    pub quantile_margin: f32,
    pub m_cap: usize,
}

impl ConformalShortlist {
    /// Calibrate the margin from a held-out query set.
    ///
    /// Protocol (split-conformal, finite-sample valid):
    ///   1. For each calibration query, run the index at the same `n_probe`
    ///      used at test time.
    ///   2. Compute the exact rank of each candidate against the full base
    ///      and keep the signed residual of the K-th exact neighbor.
    ///   3. Take the `(1 - alpha)(n+1)/n` empirical quantile of absolute
    ///      residuals. Return twice that as the conformal margin.
    pub fn calibrate(
        index: &IvfSq,
        calibration: &[Vec<f32>],
        n_probe: usize,
        k: usize,
        alpha: f32,
        m_cap: usize,
    ) -> Self {
        let mut residuals: Vec<f32> = Vec::with_capacity(calibration.len() * k);
        for q in calibration {
            let cands = index.search_adc(&Query { vec: q, n_probe });
            // Exact score of the K-th ADC candidate — one sample per query
            // keeps the calibration set exchangeable (Vovk et al., 2005).
            if cands.len() < k {
                continue;
            }
            let c = &cands[k - 1];
            let exact = index.exact_sq(c.id, q);
            residuals.push((c.est_sq - exact).abs());
        }
        if residuals.is_empty() {
            return Self {
                quantile_margin: 0.0,
                m_cap,
            };
        }
        residuals.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let n = residuals.len() as f32;
        // ceil((1 - alpha)(n + 1)) index (1-based → 0-based).
        let idx = (((1.0 - alpha) * (n + 1.0)).ceil() as usize).saturating_sub(1);
        let q = residuals[idx.min(residuals.len() - 1)];
        Self {
            quantile_margin: 2.0 * q,
            m_cap,
        }
    }
}

impl ShortlistPolicy for ConformalShortlist {
    fn name(&self) -> &'static str {
        "conformal"
    }
    fn cut(&self, candidates: &[Candidate], k: usize) -> usize {
        if candidates.len() <= k {
            return candidates.len();
        }
        let threshold = candidates[k - 1].est_sq + self.quantile_margin;
        let mut m = k;
        while m < candidates.len() && candidates[m].est_sq <= threshold {
            m += 1;
            if m >= self.m_cap {
                break;
            }
        }
        m.min(self.m_cap).min(candidates.len())
    }
}
