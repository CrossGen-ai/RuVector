//! Full product quantizer: tile `m` independent sub-quantizers across the
//! dimensions of a vector, then search by asymmetric ADC against uncompressed
//! queries.

use crate::codebook::{SubQuantizer, D_SUB};

/// Per-encoder statistics captured during a benchmark run.
#[derive(Debug, Clone)]
pub struct PqStats {
    pub encoder: &'static str,
    /// Nanoseconds to encode one full vector, averaged over `n` encodings.
    pub encode_ns_per_vec: f64,
    /// Average L2 reconstruction error per vector.
    pub mse_per_vec: f64,
    /// Average recall@k against true top-k nearest neighbours (brute-force L2).
    pub recall_at_k: f64,
    /// Number of codes stored per vector (= m).
    pub codes_per_vec: usize,
    /// Memory per vector in bytes.
    pub bytes_per_vec: usize,
}

/// Product quantizer that owns `m` sub-quantizers. Data vectors are
/// re-laid-out as `[n][m][D_SUB]` during training and encoding.
pub struct ProductQuantizer<Q: SubQuantizer> {
    pub subq: Vec<Q>,
    pub d: usize,
    pub m: usize,
}

impl<Q: SubQuantizer + Default> ProductQuantizer<Q> {
    pub fn new(d: usize) -> Self {
        assert!(d % D_SUB == 0, "d must be a multiple of {D_SUB}");
        let m = d / D_SUB;
        let mut subq = Vec::with_capacity(m);
        for _ in 0..m {
            subq.push(Q::default());
        }
        Self { subq, d, m }
    }

    /// Fit each sub-quantizer independently on its slice of the training set.
    pub fn fit(&mut self, train: &[f32]) {
        let n = train.len() / self.d;
        let mut buf = vec![0f32; n * D_SUB];
        for sub in 0..self.m {
            for i in 0..n {
                let src = i * self.d + sub * D_SUB;
                let dst = i * D_SUB;
                buf[dst..dst + D_SUB].copy_from_slice(&train[src..src + D_SUB]);
            }
            self.subq[sub].fit(&buf);
        }
    }

    /// Encode a batch of vectors. Output is `[n * m]` bytes, row-major by n.
    pub fn encode_batch(&self, data: &[f32]) -> Vec<u8> {
        let n = data.len() / self.d;
        let mut codes = vec![0u8; n * self.m];
        for i in 0..n {
            for sub in 0..self.m {
                let off = i * self.d + sub * D_SUB;
                codes[i * self.m + sub] = self.subq[sub].encode(&data[off..off + D_SUB]);
            }
        }
        codes
    }

    /// Reconstruct one vector from its m-byte code.
    pub fn decode(&self, code: &[u8]) -> Vec<f32> {
        let mut out = vec![0f32; self.d];
        for sub in 0..self.m {
            let d = self.subq[sub].decode(code[sub]);
            let off = sub * D_SUB;
            out[off..off + D_SUB].copy_from_slice(&d);
        }
        out
    }

    /// Asymmetric L2 distance between an uncompressed query and an encoded
    /// vector, built from a precomputed lookup table (LUT).
    ///
    /// `lut` has shape `[m * 256]`: `lut[sub * 256 + code]` is the squared L2
    /// distance between `q[sub]` and `subq[sub].decode(code)`.
    pub fn build_lut(&self, query: &[f32]) -> Vec<f32> {
        let mut lut = vec![0f32; self.m * 256];
        for sub in 0..self.m {
            let qoff = sub * D_SUB;
            let q = &query[qoff..qoff + D_SUB];
            for code in 0u32..256 {
                let c = self.subq[sub].decode(code as u8);
                let d0 = q[0] - c[0];
                let d1 = q[1] - c[1];
                let d2 = q[2] - c[2];
                let d3 = q[3] - c[3];
                lut[sub * 256 + code as usize] = d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3;
            }
        }
        lut
    }

    /// Scan n encoded vectors against a prebuilt LUT and return top-`k`
    /// indices with their estimated squared L2 distances. Simple linear scan;
    /// the goal of this crate is to compare the *encoders*, not to showcase
    /// a fancy ADC traversal.
    pub fn search_adc(&self, codes: &[u8], lut: &[f32], k: usize) -> Vec<(u32, f32)> {
        let n = codes.len() / self.m;
        let mut heap: Vec<(u32, f32)> = Vec::with_capacity(k + 1);
        for i in 0..n {
            let mut d = 0f32;
            let base = i * self.m;
            for sub in 0..self.m {
                d += lut[sub * 256 + codes[base + sub] as usize];
            }
            if heap.len() < k {
                heap.push((i as u32, d));
                heap.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap());
            } else if d < heap[k - 1].1 {
                heap[k - 1] = (i as u32, d);
                heap.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap());
            }
        }
        heap
    }
}
