//! Quickselect top-K with Lomuto partition and median-of-three pivot.
//!
//! Partitions the slice in place so the k smallest elements sit in the
//! first k positions (unordered), then sorts just those k.  Expected
//! comparisons ≈ 3n for random input.

use std::cmp::Ordering;

use crate::{score_lt, Candidate, TopK};

pub struct QuickselectTopK;

impl Default for QuickselectTopK {
    fn default() -> Self {
        Self
    }
}

impl TopK for QuickselectTopK {
    fn name(&self) -> &'static str {
        "Quickselect"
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
        quickselect(items, 0, n - 1, k - 1);

        let mut out = items[..k].to_vec();
        out.sort_by(|a, b| {
            a.score
                .partial_cmp(&b.score)
                .unwrap_or(Ordering::Equal)
        });
        out
    }
}

/// Partition items[left..=right] so that after the call, every element at
/// position ≤ target has score ≤ every element at position > target.
fn quickselect(items: &mut [Candidate], mut left: usize, mut right: usize, target: usize) {
    while left < right {
        // Small ranges: insertion sort pays off vs recursive partitioning.
        if right - left < 16 {
            insertion_sort(items, left, right);
            return;
        }

        // Median-of-three pivot choice reduces worst-case recursion depth.
        let mid = left + (right - left) / 2;
        median_of_three(items, left, mid, right);
        // After median_of_three, items[mid] is the median; move it to right-1
        // as a sentinel (cheap: Hoare-style trick).
        items.swap(mid, right);

        let p = lomuto_partition(items, left, right);
        match p.cmp(&target) {
            Ordering::Equal => return,
            Ordering::Less => left = p + 1,
            Ordering::Greater => right = p - 1,
        }
    }
}

#[inline]
fn lomuto_partition(items: &mut [Candidate], left: usize, right: usize) -> usize {
    let pivot_score = items[right].score;
    let mut i = left;
    for j in left..right {
        if items[j].score < pivot_score {
            items.swap(i, j);
            i += 1;
        }
    }
    items.swap(i, right);
    i
}

#[inline]
fn median_of_three(items: &mut [Candidate], a: usize, b: usize, c: usize) {
    if score_lt(&items[b], &items[a]) {
        items.swap(a, b);
    }
    if score_lt(&items[c], &items[a]) {
        items.swap(a, c);
    }
    if score_lt(&items[c], &items[b]) {
        items.swap(b, c);
    }
    // Now items[a] ≤ items[b] ≤ items[c]; items[b] is the median.
}

fn insertion_sort(items: &mut [Candidate], left: usize, right: usize) {
    for i in (left + 1)..=right {
        let mut j = i;
        while j > left && score_lt(&items[j], &items[j - 1]) {
            items.swap(j, j - 1);
            j -= 1;
        }
    }
}
