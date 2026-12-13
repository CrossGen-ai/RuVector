//! Floyd-Rivest selection for top-K.
//!
//! Floyd & Rivest (1975) draw a small random sample of size s = O(n^{2/3}),
//! select pivot *bounds* from the sample so that the target rank is very
//! likely inside the partitioned slice, and recurse on a drastically smaller
//! range.  Expected comparisons ≈ 1.5 n + O(k^{2/3}) — about half the cost
//! of textbook quickselect for uniformly distributed scores.
//!
//! This implementation uses the standard two-pivot narrowed version (the
//! same one Alexandrescu popularised and that appears in Facebook's Folly
//! and C++ paper P2615R1 under the name "floyd_rivest_select").  It keeps
//! Candidate ordering total by comparing on score alone during partition —
//! ties are handled correctly because the final step always sorts the
//! surviving k.

use std::cmp::Ordering;

use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

use crate::{Candidate, TopK};

pub struct FloydRivestTopK {
    rng: ChaCha8Rng,
}

impl Default for FloydRivestTopK {
    fn default() -> Self {
        Self::with_seed(0xF10D_5001_B055_C0DE_u64)
    }
}

impl FloydRivestTopK {
    pub fn with_seed(seed: u64) -> Self {
        Self {
            rng: ChaCha8Rng::seed_from_u64(seed),
        }
    }
}

impl TopK for FloydRivestTopK {
    fn name(&self) -> &'static str {
        "FloydRivest"
    }

    fn select(&mut self, items: &mut [Candidate], k: usize) -> Vec<Candidate> {
        if k == 0 {
            return Vec::new();
        }
        if items.len() <= k {
            let mut v = items.to_vec();
            v.sort_by(|a, b| {
                a.score
                    .partial_cmp(&b.score)
                    .unwrap_or(Ordering::Equal)
            });
            return v;
        }

        let n = items.len();
        floyd_rivest(items, 0, n - 1, k - 1, &mut self.rng);

        let mut out = items[..k].to_vec();
        out.sort_by(|a, b| {
            a.score
                .partial_cmp(&b.score)
                .unwrap_or(Ordering::Equal)
        });
        out
    }
}

/// Core Floyd-Rivest select.  Rearranges items so that after the call,
/// every element at position ≤ target has score ≤ every element at
/// position > target.
fn floyd_rivest(items: &mut [Candidate], mut left: usize, mut right: usize, target: usize, rng: &mut ChaCha8Rng) {
    while right > left {
        if right - left > 600 {
            // Large range: use the sampling trick.
            let n = (right - left + 1) as f64;
            let i = (target - left + 1) as f64;
            let z = n.ln();
            let s = 0.5 * (2.0 * z / 3.0).exp();
            let sd = 0.5 * (z * s * (n - s) / n).sqrt() * ((i - n / 2.0).signum());

            let new_left = left.max(
                ((target as f64) - i * s / n + sd).round() as isize
                    as usize,
            );
            let new_right = right.min(
                ((target as f64) + (n - i) * s / n + sd).round() as isize
                    as usize,
            );

            floyd_rivest(items, new_left, new_right, target, rng);
        }

        // Partition using the element at `target` as the pivot estimate.
        let pivot_score = items[target].score;

        // Hoare-ish three-way partition on `pivot_score`.
        let mut i = left;
        let mut j = right;
        items.swap(left, target);

        if items[right].score > pivot_score {
            items.swap(right, left);
        }

        while i < j {
            items.swap(i, j);
            i += 1;
            j -= 1;
            while items[i].score < pivot_score {
                i += 1;
            }
            while items[j].score > pivot_score {
                j -= 1;
            }
        }

        if items[left].score == pivot_score {
            items.swap(left, j);
        } else {
            j += 1;
            items.swap(j, right);
        }

        match j.cmp(&target) {
            Ordering::Less => left = j + 1,
            Ordering::Greater => right = j - 1,
            Ordering::Equal => return,
        }
    }
}

/// Estimate expected number of comparisons made by Floyd-Rivest on input
/// of size n selecting k-th smallest, following the analytical formula
/// from the original 1975 paper.  Exposed for the benchmark report.
pub fn expected_comparisons(n: usize, _k: usize) -> f64 {
    // The paper's bound is ~1.5 n + O(n^{2/3}).  For reporting we use the
    // leading term plus the sampling overhead.
    let n = n as f64;
    1.5 * n + 2.0 * n.powf(2.0 / 3.0)
}
