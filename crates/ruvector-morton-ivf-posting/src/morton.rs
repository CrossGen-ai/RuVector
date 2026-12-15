//! Morton (Z-order) code generation for vectors.
//!
//! Given a float vector in R^d, we quantize each coordinate to `bits_per_dim`
//! bits (uniform across a fitted min/max), then bit-interleave the first
//! `n_dims_used` dimensions to produce a 64-bit Morton code.
//!
//! For d > 64/bits_per_dim we truncate the interleaving to the leading
//! dimensions, which is sufficient for ordering: the leading dimensions
//! dominate the geometric partition.

/// Bounding box used to normalize coordinates into [0, 2^bits_per_dim).
#[derive(Clone, Debug)]
pub struct BBox {
    pub mins: Vec<f32>,
    pub maxs: Vec<f32>,
}

impl BBox {
    pub fn fit(vectors: &[Vec<f32>]) -> Self {
        assert!(!vectors.is_empty());
        let d = vectors[0].len();
        let mut mins = vec![f32::INFINITY; d];
        let mut maxs = vec![f32::NEG_INFINITY; d];
        for v in vectors {
            debug_assert_eq!(v.len(), d);
            for i in 0..d {
                if v[i] < mins[i] {
                    mins[i] = v[i];
                }
                if v[i] > maxs[i] {
                    maxs[i] = v[i];
                }
            }
        }
        // guard against zero-range dims
        for i in 0..d {
            if (maxs[i] - mins[i]).abs() < 1e-12 {
                maxs[i] = mins[i] + 1.0;
            }
        }
        Self { mins, maxs }
    }
}

/// Morton encoder config.
#[derive(Clone, Copy, Debug)]
pub struct MortonConfig {
    pub bits_per_dim: u32,
    pub n_dims_used: usize,
}

impl MortonConfig {
    pub fn new(bits_per_dim: u32, n_dims_used: usize) -> Self {
        assert!(bits_per_dim >= 1 && bits_per_dim <= 16);
        assert!(bits_per_dim as usize * n_dims_used <= 64);
        Self {
            bits_per_dim,
            n_dims_used,
        }
    }
}

/// Quantize one coordinate to [0, 2^bits).
#[inline]
pub fn quantize_dim(x: f32, lo: f32, hi: f32, bits: u32) -> u32 {
    let cap = (1u32 << bits) - 1;
    let t = ((x - lo) / (hi - lo)).clamp(0.0, 1.0);
    let q = (t * cap as f32).round() as u32;
    q.min(cap)
}

/// Interleave bits of `codes`, the ith code using `bits` bits, producing the
/// Morton code. For d coords with b bits each, bits used = d*b (<= 64).
#[inline]
pub fn interleave(codes: &[u32], bits: u32) -> u64 {
    let mut out: u64 = 0;
    for b in 0..bits {
        for (i, &c) in codes.iter().enumerate() {
            let bit = ((c >> b) & 1) as u64;
            out |= bit << (b as usize * codes.len() + i);
        }
    }
    out
}

/// Encode a vector to a Morton code using the given bbox and config.
pub fn morton_encode(v: &[f32], bbox: &BBox, cfg: MortonConfig) -> u64 {
    let d = cfg.n_dims_used.min(v.len()).min(bbox.mins.len());
    let mut qs = Vec::with_capacity(d);
    for i in 0..d {
        qs.push(quantize_dim(v[i], bbox.mins[i], bbox.maxs[i], cfg.bits_per_dim));
    }
    interleave(&qs, cfg.bits_per_dim)
}

/// Encode a batch of vectors; parallelism intentionally left to caller.
pub fn morton_encode_batch(vectors: &[Vec<f32>], bbox: &BBox, cfg: MortonConfig) -> Vec<u64> {
    vectors.iter().map(|v| morton_encode(v, bbox, cfg)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quantize_edges() {
        assert_eq!(quantize_dim(0.0, 0.0, 1.0, 4), 0);
        assert_eq!(quantize_dim(1.0, 0.0, 1.0, 4), 15);
        assert_eq!(quantize_dim(0.5, 0.0, 1.0, 4), 8); // round(0.5*15)=8
    }

    #[test]
    fn interleave_2d_2bit() {
        // x = 11, y = 10 -> bits: x0=1,y0=0,x1=1,y1=1
        // interleaved by bit-plane then dim: b0:(y0,x0)=0,1 b1:(y1,x1)=1,1
        // pos = b*2 + i  => bit(0)=x0=1, bit(1)=y0=0, bit(2)=x1=1, bit(3)=y1=1
        // result = 0b1101 = 13
        let v = interleave(&[0b11, 0b10], 2);
        assert_eq!(v, 0b1101);
    }

    #[test]
    fn locality_simple() {
        // Two near points get Morton codes that differ in low bits.
        let bbox = BBox {
            mins: vec![0.0; 4],
            maxs: vec![1.0; 4],
        };
        let cfg = MortonConfig::new(4, 4);
        let a = morton_encode(&[0.5, 0.5, 0.5, 0.5], &bbox, cfg);
        let b = morton_encode(&[0.51, 0.49, 0.5, 0.5], &bbox, cfg);
        let c = morton_encode(&[0.9, 0.1, 0.9, 0.1], &bbox, cfg);
        let d_ab = (a as i64 - b as i64).unsigned_abs();
        let d_ac = (a as i64 - c as i64).unsigned_abs();
        assert!(d_ab < d_ac);
    }
}
