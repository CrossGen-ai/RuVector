//! The mixed-width PQ index plus the three uniform-width baselines.

use crate::codebook::{encode_row, mean_residual, train_subspace_pq, Codebook};
use crate::scan::scan_top_k;
use crate::{EncodedDb, LaneLayout, LaneWidth, Mode, QuantizedIndex};
use rand::rngs::StdRng;

/// Shared PQ structure parameterised by the lane layout.
#[derive(Debug, Clone)]
pub struct MixedWidthPq {
    pub m: usize,
    pub dsub: usize,
    pub layout: LaneLayout,
    pub books: Vec<Codebook>,
    pub mode: Mode,
    /// Pilot-pass knobs for `MixedWidth`: `(p16, p4)` fractions.
    pub mix_knobs: (f32, f32),
}

impl MixedWidthPq {
    /// Build a uniform-width index (every subspace uses `width`).
    pub fn uniform(d: usize, m: usize, width: LaneWidth, mode: Mode) -> Self {
        assert_eq!(d % m, 0, "D must be divisible by M");
        let dsub = d / m;
        let layout = LaneLayout {
            widths: vec![width; m],
        };
        Self {
            m,
            dsub,
            layout,
            books: Vec::new(),
            mode,
            mix_knobs: (0.0, 0.0),
        }
    }

    /// Build a mixed-width index. During `train`, an 8-bit pilot measures
    /// per-subspace residuals and the top `p16` fraction is promoted to 16
    /// bits while the bottom `p4` is demoted to 4 bits.
    pub fn mixed(d: usize, m: usize, p16: f32, p4: f32) -> Self {
        assert_eq!(d % m, 0, "D must be divisible by M");
        let dsub = d / m;
        Self {
            m,
            dsub,
            layout: LaneLayout {
                widths: vec![LaneWidth::B8; m],
            },
            books: Vec::new(),
            mode: Mode::MixedWidth,
            mix_knobs: (p16, p4),
        }
    }

    fn split_rows(&self, data: &[Vec<f32>]) -> Vec<Vec<Vec<f32>>> {
        let mut sub = vec![Vec::with_capacity(data.len()); self.m];
        for v in data {
            for s in 0..self.m {
                let base = s * self.dsub;
                sub[s].push(v[base..base + self.dsub].to_vec());
            }
        }
        sub
    }
}

impl QuantizedIndex for MixedWidthPq {
    fn train(&mut self, data: &[Vec<f32>], rng: &mut StdRng) {
        let sub = self.split_rows(data);

        match self.mode {
            Mode::Pq4Uniform | Mode::Pq8Uniform | Mode::Pq16Uniform => {
                let k = self.layout.widths[0].codebook_size();
                let iters = if k == 65_536 { 4 } else { 12 };
                self.books = sub
                    .iter()
                    .map(|rows| train_subspace_pq(rows, k, iters, rng))
                    .collect();
            }
            Mode::MixedWidth => {
                // Pilot at 8 bits.
                let pilot_books: Vec<Codebook> = sub
                    .iter()
                    .map(|rows| train_subspace_pq(rows, 256, 10, rng))
                    .collect();
                let residuals: Vec<f32> = sub
                    .iter()
                    .zip(pilot_books.iter())
                    .map(|(rows, bk)| mean_residual(rows, bk))
                    .collect();
                let (p16, p4) = self.mix_knobs;
                self.layout = LaneLayout::balanced(&residuals, p16, p4);

                let mut books = Vec::with_capacity(self.m);
                for s in 0..self.m {
                    let w = self.layout.widths[s];
                    let k = w.codebook_size();
                    if k == 256 {
                        books.push(pilot_books[s].clone());
                    } else {
                        let iters = if k == 65_536 { 4 } else { 10 };
                        books.push(train_subspace_pq(&sub[s], k, iters, rng));
                    }
                }
                self.books = books;
            }
        }
    }

    fn encode(&self, data: &[Vec<f32>]) -> EncodedDb {
        let n = data.len();
        let m = self.m;
        let widths = self.layout.widths.clone();

        let mut n_u4 = 0usize;
        let mut n_u8 = 0usize;
        let mut n_u16 = 0usize;
        for &w in &widths {
            match w {
                LaneWidth::B4 => n_u4 += 1,
                LaneWidth::B8 => n_u8 += 1,
                LaneWidth::B16 => n_u16 += 1,
            }
        }

        let u4_col_bytes = (n + 1) / 2;
        let mut u4_codes = vec![0u8; n_u4 * u4_col_bytes];
        let mut u8_codes = vec![0u8; n_u8 * n];
        let mut u16_codes = vec![0u16; n_u16 * n];

        let mut lane_offsets = Vec::with_capacity(m);
        let mut u4_idx = 0usize;
        let mut u8_idx = 0usize;
        let mut u16_idx = 0usize;

        for s in 0..m {
            let w = widths[s];
            lane_offsets.push(match w {
                LaneWidth::B4 => u4_idx,
                LaneWidth::B8 => u8_idx,
                LaneWidth::B16 => u16_idx,
            });
            let book = &self.books[s];
            for (row_idx, v) in data.iter().enumerate() {
                let sub = &v[s * self.dsub..(s + 1) * self.dsub];
                let code = encode_row(sub, book);
                match w {
                    LaneWidth::B4 => {
                        let col_base = u4_idx * u4_col_bytes;
                        let byte = row_idx >> 1;
                        let hi = (row_idx & 1) == 1;
                        let shift = if hi { 4 } else { 0 };
                        let mask = if hi { 0x0Fu8 } else { 0xF0u8 };
                        let b = &mut u4_codes[col_base + byte];
                        *b = (*b & mask) | ((code as u8 & 0xF) << shift);
                    }
                    LaneWidth::B8 => {
                        u8_codes[u8_idx * n + row_idx] = code as u8;
                    }
                    LaneWidth::B16 => {
                        u16_codes[u16_idx * n + row_idx] = code as u16;
                    }
                }
            }
            match w {
                LaneWidth::B4 => u4_idx += 1,
                LaneWidth::B8 => u8_idx += 1,
                LaneWidth::B16 => u16_idx += 1,
            }
        }

        EncodedDb {
            n,
            m,
            widths,
            u4_codes,
            u8_codes,
            u16_codes,
            lane_offsets,
        }
    }

    fn search(&self, query: &[f32], db: &EncodedDb, k: usize) -> Vec<(u32, f32)> {
        scan_top_k(self, db, query, k)
    }

    fn bytes_per_vector(&self) -> usize {
        self.layout.bytes_per_code()
    }

    fn mode(&self) -> Mode {
        self.mode
    }
}
