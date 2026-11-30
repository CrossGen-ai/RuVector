//! ADC scan: precompute per-lane distance tables and accumulate across
//! subspaces per database vector.
//!
//! The lane buffers are column-major within each lane class, so for a single
//! subspace we walk a contiguous stream. We allocate the running accumulator
//! `acc[row]` once and sum into it per lane class.

use crate::codebook::Codebook;
use crate::mixed::MixedWidthPq;
use crate::{EncodedDb, LaneWidth};

/// Per-lane distance tables (one `Vec<f32>` per subspace, length = codebook_size).
fn build_tables(query: &[f32], pq: &MixedWidthPq) -> Vec<Vec<f32>> {
    let mut tables = Vec::with_capacity(pq.m);
    for s in 0..pq.m {
        let book: &Codebook = &pq.books[s];
        let qs = &query[s * pq.dsub..(s + 1) * pq.dsub];
        let mut row = Vec::with_capacity(book.k);
        for c in 0..book.k {
            let centroid = book.centroid(c);
            let mut d = 0.0f32;
            for i in 0..pq.dsub {
                let delta = qs[i] - centroid[i];
                d += delta * delta;
            }
            row.push(d);
        }
        tables.push(row);
    }
    tables
}

/// Run the ADC scan and return top-k `(id, approx_distance)`.
pub fn scan_top_k(
    pq: &MixedWidthPq,
    db: &EncodedDb,
    query: &[f32],
    k: usize,
) -> Vec<(u32, f32)> {
    let tables = build_tables(query, pq);
    let n = db.n;
    let mut acc = vec![0.0f32; n];
    let u4_col_bytes = (n + 1) / 2;

    for s in 0..pq.m {
        let w = db.widths[s];
        let off = db.lane_offsets[s];
        let table = &tables[s];
        match w {
            LaneWidth::B4 => {
                let col = &db.u4_codes[off * u4_col_bytes..(off + 1) * u4_col_bytes];
                for row in 0..n {
                    let byte = col[row >> 1];
                    let code = if (row & 1) == 1 {
                        (byte >> 4) & 0xF
                    } else {
                        byte & 0xF
                    };
                    acc[row] += table[code as usize];
                }
            }
            LaneWidth::B8 => {
                let col = &db.u8_codes[off * n..(off + 1) * n];
                for row in 0..n {
                    acc[row] += table[col[row] as usize];
                }
            }
            LaneWidth::B16 => {
                let col = &db.u16_codes[off * n..(off + 1) * n];
                for row in 0..n {
                    acc[row] += table[col[row] as usize];
                }
            }
        }
    }

    // Partial top-k via a bounded max-heap.
    use std::cmp::Ordering;
    use std::collections::BinaryHeap;

    #[derive(PartialEq)]
    struct Entry(f32, u32);
    impl Eq for Entry {}
    impl Ord for Entry {
        fn cmp(&self, other: &Self) -> Ordering {
            // Max-heap on distance so the worst candidate is on top.
            self.0.partial_cmp(&other.0).unwrap_or(Ordering::Equal)
        }
    }
    impl PartialOrd for Entry {
        fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
            Some(self.cmp(other))
        }
    }

    let mut heap: BinaryHeap<Entry> = BinaryHeap::with_capacity(k + 1);
    for (id, &d) in acc.iter().enumerate() {
        if heap.len() < k {
            heap.push(Entry(d, id as u32));
        } else if let Some(top) = heap.peek() {
            if d < top.0 {
                heap.pop();
                heap.push(Entry(d, id as u32));
            }
        }
    }
    let mut out: Vec<(u32, f32)> = heap.into_iter().map(|Entry(d, id)| (id, d)).collect();
    out.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(Ordering::Equal));
    out
}
