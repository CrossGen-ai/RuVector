//! Scan a posting for a query, tracking top-k by squared L2 distance.

use crate::posting::Posting;

#[derive(Clone, Copy, Debug)]
pub struct Hit {
    pub id: u32,
    pub dist: f32,
}

/// Dense L2 scan of a single posting; returns indices into `posting.ids` of
/// the top-k by ascending distance, plus distances. Simple heap-free fixed-k.
pub fn scan_topk(posting: &Posting, query: &[f32], k: usize) -> Vec<Hit> {
    assert_eq!(query.len(), posting.d);
    let n = posting.len();
    let mut top: Vec<Hit> = Vec::with_capacity(k);
    let mut worst = f32::INFINITY;

    for i in 0..n {
        let row = posting.row(i);
        let d = l2_sq(row, query);
        if top.len() < k {
            top.push(Hit {
                id: posting.ids[i],
                dist: d,
            });
            if top.len() == k {
                worst = top.iter().map(|h| h.dist).fold(0.0_f32, f32::max);
            }
        } else if d < worst {
            // replace worst
            let mut worst_i = 0;
            let mut worst_v = top[0].dist;
            for (j, h) in top.iter().enumerate().skip(1) {
                if h.dist > worst_v {
                    worst_v = h.dist;
                    worst_i = j;
                }
            }
            top[worst_i] = Hit {
                id: posting.ids[i],
                dist: d,
            };
            worst = top.iter().map(|h| h.dist).fold(0.0_f32, f32::max);
        }
    }
    top.sort_by(|a, b| a.dist.partial_cmp(&b.dist).unwrap());
    top
}

#[inline]
pub fn l2_sq(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    // Autovectorized loop. Avoid simsimd to keep the crate standalone.
    let mut s = 0.0_f32;
    let n = a.len();
    let mut i = 0;
    // Unrolled x4 to encourage vectorization.
    while i + 4 <= n {
        let d0 = a[i] - b[i];
        let d1 = a[i + 1] - b[i + 1];
        let d2 = a[i + 2] - b[i + 2];
        let d3 = a[i + 3] - b[i + 3];
        s += d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3;
        i += 4;
    }
    while i < n {
        let d = a[i] - b[i];
        s += d * d;
        i += 1;
    }
    s
}

/// Partial-L2 scan with early abandon when running sum exceeds `tau`.
/// Useful mainly for high-dim; enabled behind `early_abandon`.
pub fn scan_topk_early_abandon(posting: &Posting, query: &[f32], k: usize) -> Vec<Hit> {
    assert_eq!(query.len(), posting.d);
    let n = posting.len();
    let mut top: Vec<Hit> = Vec::with_capacity(k);
    let mut worst = f32::INFINITY;

    for i in 0..n {
        let row = posting.row(i);
        let d = partial_l2_sq(row, query, worst);
        if top.len() < k {
            top.push(Hit {
                id: posting.ids[i],
                dist: d,
            });
            if top.len() == k {
                worst = top.iter().map(|h| h.dist).fold(0.0_f32, f32::max);
            }
        } else if d < worst {
            let mut worst_i = 0;
            let mut worst_v = top[0].dist;
            for (j, h) in top.iter().enumerate().skip(1) {
                if h.dist > worst_v {
                    worst_v = h.dist;
                    worst_i = j;
                }
            }
            top[worst_i] = Hit {
                id: posting.ids[i],
                dist: d,
            };
            worst = top.iter().map(|h| h.dist).fold(0.0_f32, f32::max);
        }
    }
    top.sort_by(|a, b| a.dist.partial_cmp(&b.dist).unwrap());
    top
}

/// Partial L2 that returns early with a bound >= the full sum once it
/// exceeds tau. Returned value is >= tau when abandoned, else exact.
#[inline]
pub fn partial_l2_sq(a: &[f32], b: &[f32], tau: f32) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let n = a.len();
    let mut s = 0.0_f32;
    let step = 16.min(n);
    let mut i = 0;
    while i < n {
        let end = (i + step).min(n);
        while i < end {
            let d = a[i] - b[i];
            s += d * d;
            i += 1;
        }
        if s > tau {
            return s;
        }
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::posting::{Layout, Posting};

    #[test]
    fn scan_topk_identifies_closest() {
        let ids = vec![1, 2, 3];
        let vs = vec![vec![1.0, 0.0], vec![0.0, 1.0], vec![0.1, 0.1]];
        let p = Posting::build(vec![0.0, 0.0], ids, vs, Layout::Random, None);
        let hits = scan_topk(&p, &[0.0, 0.0], 2);
        assert_eq!(hits.len(), 2);
        assert_eq!(hits[0].id, 3);
    }

    #[test]
    fn early_abandon_matches_full() {
        let ids = vec![1, 2, 3, 4];
        let vs = vec![
            vec![1.0, 0.0, 0.0, 0.0],
            vec![0.0, 1.0, 0.0, 0.0],
            vec![0.1, 0.1, 0.1, 0.1],
            vec![0.5, 0.5, 0.5, 0.5],
        ];
        let p = Posting::build(vec![0.0; 4], ids, vs, Layout::Random, None);
        let q = vec![0.0; 4];
        let full = scan_topk(&p, &q, 2);
        let ea = scan_topk_early_abandon(&p, &q, 2);
        let full_ids: Vec<u32> = full.iter().map(|h| h.id).collect();
        let ea_ids: Vec<u32> = ea.iter().map(|h| h.id).collect();
        assert_eq!(full_ids, ea_ids);
    }
}
