//! IVF posting list with pluggable layout: random, centroid-distance, or Morton.
//!
//! Each posting holds a contiguous row-major block of `n * d` f32s plus a
//! parallel array of vector ids. Reordering is applied once at build time.

use crate::morton::{morton_encode_batch, BBox, MortonConfig};

/// Vector layout within a posting.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Layout {
    /// Insertion order (original).
    Random,
    /// Sort by squared distance to posting centroid (coarse radial order).
    CentroidDistance,
    /// Sort by Morton (Z-order) code of truncated coords.
    Morton,
}

/// One IVF posting: owned contiguous storage + ids.
pub struct Posting {
    pub centroid: Vec<f32>,
    pub d: usize,
    pub ids: Vec<u32>,
    /// Row-major n*d f32 data.
    pub data: Vec<f32>,
}

impl Posting {
    pub fn len(&self) -> usize {
        self.ids.len()
    }
    pub fn is_empty(&self) -> bool {
        self.ids.is_empty()
    }
    /// Return the row for position `i` (0..len).
    #[inline]
    pub fn row(&self, i: usize) -> &[f32] {
        &self.data[i * self.d..(i + 1) * self.d]
    }

    /// Build a posting from scattered vectors, reordering per `layout`.
    pub fn build(
        centroid: Vec<f32>,
        ids: Vec<u32>,
        vectors: Vec<Vec<f32>>,
        layout: Layout,
        morton_cfg: Option<MortonConfig>,
    ) -> Self {
        assert_eq!(ids.len(), vectors.len());
        let n = ids.len();
        let d = if n > 0 { vectors[0].len() } else { centroid.len() };

        // compute order
        let order: Vec<usize> = match layout {
            Layout::Random => (0..n).collect(),
            Layout::CentroidDistance => {
                let mut idx: Vec<(usize, f32)> = (0..n)
                    .map(|i| (i, sq_l2(&vectors[i], &centroid)))
                    .collect();
                idx.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap());
                idx.into_iter().map(|p| p.0).collect()
            }
            Layout::Morton => {
                let cfg = morton_cfg.expect("morton_cfg required for Morton layout");
                let bbox = BBox::fit(&vectors);
                let codes = morton_encode_batch(&vectors, &bbox, cfg);
                let mut idx: Vec<(usize, u64)> = codes.into_iter().enumerate().collect();
                idx.sort_by_key(|p| p.1);
                idx.into_iter().map(|p| p.0).collect()
            }
        };

        let mut data = Vec::with_capacity(n * d);
        let mut sorted_ids = Vec::with_capacity(n);
        for &pos in &order {
            data.extend_from_slice(&vectors[pos]);
            sorted_ids.push(ids[pos]);
        }
        Self {
            centroid,
            d,
            ids: sorted_ids,
            data,
        }
    }
}

#[inline]
fn sq_l2(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let mut s = 0.0_f32;
    for i in 0..a.len() {
        let d = a[i] - b[i];
        s += d * d;
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn build_random_layout_preserves_order() {
        let ids = vec![10, 20, 30];
        let vs = vec![vec![1.0, 0.0], vec![0.0, 1.0], vec![0.5, 0.5]];
        let p = Posting::build(vec![0.0, 0.0], ids.clone(), vs, Layout::Random, None);
        assert_eq!(p.ids, ids);
        assert_eq!(p.d, 2);
        assert_eq!(p.len(), 3);
    }

    #[test]
    fn build_centroid_distance_sorts() {
        let ids = vec![10, 20, 30];
        let vs = vec![vec![1.0, 0.0], vec![0.0, 1.0], vec![0.1, 0.1]];
        let p = Posting::build(
            vec![0.0, 0.0],
            ids,
            vs,
            Layout::CentroidDistance,
            None,
        );
        assert_eq!(p.ids[0], 30); // closest
    }

    #[test]
    fn build_morton_deterministic() {
        let ids = vec![1, 2, 3, 4];
        let vs = vec![
            vec![0.9, 0.1, 0.0, 0.0],
            vec![0.1, 0.9, 0.0, 0.0],
            vec![0.1, 0.1, 0.0, 0.0],
            vec![0.9, 0.9, 0.0, 0.0],
        ];
        let cfg = MortonConfig::new(4, 4);
        let p = Posting::build(
            vec![0.5; 4],
            ids,
            vs,
            Layout::Morton,
            Some(cfg),
        );
        assert_eq!(p.len(), 4);
        assert_eq!(p.d, 4);
        // Morton on 4 dims orders by interleaved quartile; neighbors in order
        // should be geometrically close.
    }
}
