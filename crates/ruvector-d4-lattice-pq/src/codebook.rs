//! Sub-quantizer codebooks: `ScalarZ4`, `LatticeD4`, and `KMeansPq`.
//!
//! Each implements `SubQuantizer`, a tiny trait over a single 4-D subspace:
//! fit a codebook to training data, encode a sub-vector to a `u8`, and
//! reconstruct back to `[f32; 4]`. The parent `ProductQuantizer` just stacks
//! `m` of these.

use crate::d4::{closest_d4_point, enumerate_d4_shell, D4Point};

/// Sub-vector dimensionality. D4 is fundamentally 4-D; the other quantizers
/// are also configured for 4-D so the comparison is apples-to-apples.
pub const D_SUB: usize = 4;

pub trait SubQuantizer: Send + Sync {
    /// Train the codebook on a slice of sub-vectors. `train` has shape
    /// `[n_train * D_SUB]` row-major.
    fn fit(&mut self, train: &[f32]);

    /// Encode one 4-D sub-vector to a byte index.
    fn encode(&self, x: &[f32]) -> u8;

    /// Reconstruct one 4-D sub-vector from its byte index.
    fn decode(&self, code: u8) -> [f32; D_SUB];

    /// Readable name for logging / reports.
    fn name(&self) -> &'static str;
}

// ---------------------------------------------------------------------------
// ScalarZ4: round each coordinate independently (the "cubic" baseline).
// ---------------------------------------------------------------------------

/// Independent 2-bit scalar quantizer per coordinate — i.e. the Z^4 cubic
/// lattice. 4 coords × 2 bits = 8 bits, 256 codes total.
pub struct ScalarZ4 {
    /// Per-coordinate scale factor: raw value is scaled by 1/scale before
    /// rounding and multiplied by scale after decoding.
    scales: [f32; D_SUB],
    /// Codebook table for fast decoding (256 entries of 4 f32s).
    table: [[f32; D_SUB]; 256],
}

impl Default for ScalarZ4 {
    fn default() -> Self {
        Self {
            scales: [1.0; D_SUB],
            table: [[0.0; D_SUB]; 256],
        }
    }
}

impl SubQuantizer for ScalarZ4 {
    fn fit(&mut self, train: &[f32]) {
        // Scale each coordinate so its 99th-percentile absolute value maps to
        // the quantization bin at index 1 (i.e. ±1.5 scales), which is a
        // standard rule-of-thumb for 2-bit scalar quantization.
        let n = train.len() / D_SUB;
        for d in 0..D_SUB {
            let mut abs_vals: Vec<f32> = (0..n).map(|i| train[i * D_SUB + d].abs()).collect();
            abs_vals.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let p99 = abs_vals[(n as f32 * 0.99) as usize];
            // 4-level signed quantizer with centers at {-1.5, -0.5, 0.5, 1.5}:
            // choose scale so p99 → 1.5.
            self.scales[d] = (p99 / 1.5).max(1e-6);
        }
        // Precompute the decoding table.
        for b in 0u32..256 {
            let code = b as u8;
            let q0 = ((code >> 6) & 0x3) as i32 - 2;
            let q1 = ((code >> 4) & 0x3) as i32 - 2;
            let q2 = ((code >> 2) & 0x3) as i32 - 2;
            let q3 = (code & 0x3) as i32 - 2;
            self.table[b as usize] = [
                (q0 as f32 + 0.5) * self.scales[0],
                (q1 as f32 + 0.5) * self.scales[1],
                (q2 as f32 + 0.5) * self.scales[2],
                (q3 as f32 + 0.5) * self.scales[3],
            ];
        }
    }

    #[inline]
    fn encode(&self, x: &[f32]) -> u8 {
        let mut code: u8 = 0;
        for d in 0..D_SUB {
            let scaled = x[d] / self.scales[d];
            // Map to {-2,-1,0,1} via floor((scaled + 2) / 1) with clamp.
            let raw = (scaled + 2.0).floor() as i32;
            let q = raw.clamp(0, 3) as u8;
            code = (code << 2) | q;
        }
        code
    }

    #[inline]
    fn decode(&self, code: u8) -> [f32; D_SUB] {
        self.table[code as usize]
    }

    fn name(&self) -> &'static str {
        "ScalarZ4 (cubic, 2b/dim)"
    }
}

// ---------------------------------------------------------------------------
// LatticeD4: Conway-Sloane closest-point into a 256-entry D4 codebook.
// ---------------------------------------------------------------------------

/// D4 lattice sub-quantizer. Builds a fixed codebook of 256 D4 points nearest
/// the origin, then encodes every sub-vector by (a) scaling, (b) Conway-Sloane
/// closest-point, (c) looking up the index in the codebook via nearest match.
pub struct LatticeD4 {
    scale: f32,
    codebook: Vec<D4Point>,
    // Fast index table: map from D4Point coords to codebook index, if present.
    // Keyed on (a+8, b+8, c+8, d+8) packed into a u16 for shells of radius ≤ 8.
    index: std::collections::HashMap<[i8; 4], u8>,
    decoded: [[f32; D_SUB]; 256],
}

impl Default for LatticeD4 {
    fn default() -> Self {
        Self {
            scale: 1.0,
            codebook: Vec::new(),
            index: std::collections::HashMap::new(),
            decoded: [[0.0; D_SUB]; 256],
        }
    }
}

impl SubQuantizer for LatticeD4 {
    fn fit(&mut self, train: &[f32]) {
        // Scale so the training set's RMS norm maps to about 1.5 lattice units.
        // That keeps most inputs inside the first few D4 shells we enumerate.
        let n = train.len() / D_SUB;
        let mut sum_sq = 0f64;
        for v in train {
            sum_sq += (*v as f64) * (*v as f64);
        }
        let rms = (sum_sq / train.len() as f64).sqrt() as f32;
        // Per-sub-vector expected norm is rms * sqrt(D_SUB).
        let expected_norm = rms * (D_SUB as f32).sqrt();
        self.scale = (expected_norm / 1.75).max(1e-6);

        // Enumerate 256 D4 points nearest origin.
        self.codebook = enumerate_d4_shell(3, 256);
        // Just in case radius 3 doesn't produce 256, widen.
        if self.codebook.len() < 256 {
            self.codebook = enumerate_d4_shell(4, 256);
        }
        self.index.clear();
        for (i, p) in self.codebook.iter().enumerate() {
            self.index.insert(p.0, i as u8);
        }
        // Pre-decode the table.
        for i in 0..256 {
            let p = self.codebook[i];
            let f = p.to_f32();
            self.decoded[i] = [
                f[0] * self.scale,
                f[1] * self.scale,
                f[2] * self.scale,
                f[3] * self.scale,
            ];
        }
        let _ = n; // used indirectly for rms
    }

    #[inline]
    fn encode(&self, x: &[f32]) -> u8 {
        let xs = [
            x[0] / self.scale,
            x[1] / self.scale,
            x[2] / self.scale,
            x[3] / self.scale,
        ];
        let p = closest_d4_point(xs);
        if let Some(&i) = self.index.get(&p.0) {
            return i;
        }
        // Out-of-codebook: fall back to brute-force nearest among the 256
        // entries. This only happens for outliers past the enumerated shell.
        let mut best = 0u8;
        let mut best_d2 = f32::INFINITY;
        for (i, c) in self.codebook.iter().enumerate() {
            let cf = c.to_f32();
            let d2 = (xs[0] - cf[0]).powi(2)
                + (xs[1] - cf[1]).powi(2)
                + (xs[2] - cf[2]).powi(2)
                + (xs[3] - cf[3]).powi(2);
            if d2 < best_d2 {
                best_d2 = d2;
                best = i as u8;
            }
        }
        best
    }

    #[inline]
    fn decode(&self, code: u8) -> [f32; D_SUB] {
        self.decoded[code as usize]
    }

    fn name(&self) -> &'static str {
        "LatticeD4 (Conway-Sloane)"
    }
}

// ---------------------------------------------------------------------------
// KMeansPq: Lloyd k-means with k = 256 — the classical PQ baseline.
// ---------------------------------------------------------------------------

pub struct KMeansPq {
    centroids: Vec<[f32; D_SUB]>,
}

impl Default for KMeansPq {
    fn default() -> Self {
        Self {
            centroids: vec![[0.0; D_SUB]; 256],
        }
    }
}

impl SubQuantizer for KMeansPq {
    fn fit(&mut self, train: &[f32]) {
        let n = train.len() / D_SUB;
        assert!(n >= 256, "need at least 256 training sub-vectors for k=256");

        // k-means++ init: first centroid is random, each subsequent one is
        // sampled proportional to squared distance from the chosen set.
        let mut rng_state: u32 = 0xA5A5_1234;
        let mut next_rand = move || {
            rng_state ^= rng_state << 13;
            rng_state ^= rng_state >> 17;
            rng_state ^= rng_state << 5;
            rng_state
        };

        let first = (next_rand() as usize) % n;
        let mut centroids: Vec<[f32; D_SUB]> = Vec::with_capacity(256);
        centroids.push([
            train[first * D_SUB],
            train[first * D_SUB + 1],
            train[first * D_SUB + 2],
            train[first * D_SUB + 3],
        ]);

        let mut d2: Vec<f32> = vec![f32::INFINITY; n];
        for _ in 1..256 {
            let last = *centroids.last().unwrap();
            for i in 0..n {
                let off = i * D_SUB;
                let dx = train[off] - last[0];
                let dy = train[off + 1] - last[1];
                let dz = train[off + 2] - last[2];
                let dw = train[off + 3] - last[3];
                let d = dx * dx + dy * dy + dz * dz + dw * dw;
                if d < d2[i] {
                    d2[i] = d;
                }
            }
            let total: f64 = d2.iter().map(|&x| x as f64).sum();
            let mut target = (next_rand() as f64 / u32::MAX as f64) * total;
            let mut pick = 0usize;
            for i in 0..n {
                target -= d2[i] as f64;
                if target <= 0.0 {
                    pick = i;
                    break;
                }
            }
            centroids.push([
                train[pick * D_SUB],
                train[pick * D_SUB + 1],
                train[pick * D_SUB + 2],
                train[pick * D_SUB + 3],
            ]);
        }

        // Lloyd iterations.
        let iters = 25;
        let mut assign = vec![0u8; n];
        for _ in 0..iters {
            // Assignment.
            for i in 0..n {
                let off = i * D_SUB;
                let mut best = 0u8;
                let mut best_d = f32::INFINITY;
                for (k, c) in centroids.iter().enumerate() {
                    let dx = train[off] - c[0];
                    let dy = train[off + 1] - c[1];
                    let dz = train[off + 2] - c[2];
                    let dw = train[off + 3] - c[3];
                    let d = dx * dx + dy * dy + dz * dz + dw * dw;
                    if d < best_d {
                        best_d = d;
                        best = k as u8;
                    }
                }
                assign[i] = best;
            }
            // Update.
            let mut sums = vec![[0f32; D_SUB]; 256];
            let mut counts = vec![0u32; 256];
            for i in 0..n {
                let k = assign[i] as usize;
                let off = i * D_SUB;
                sums[k][0] += train[off];
                sums[k][1] += train[off + 1];
                sums[k][2] += train[off + 2];
                sums[k][3] += train[off + 3];
                counts[k] += 1;
            }
            for k in 0..256 {
                if counts[k] > 0 {
                    let c = counts[k] as f32;
                    centroids[k] = [
                        sums[k][0] / c,
                        sums[k][1] / c,
                        sums[k][2] / c,
                        sums[k][3] / c,
                    ];
                }
            }
        }

        self.centroids = centroids;
    }

    #[inline]
    fn encode(&self, x: &[f32]) -> u8 {
        let mut best = 0u8;
        let mut best_d = f32::INFINITY;
        for (k, c) in self.centroids.iter().enumerate() {
            let dx = x[0] - c[0];
            let dy = x[1] - c[1];
            let dz = x[2] - c[2];
            let dw = x[3] - c[3];
            let d = dx * dx + dy * dy + dz * dz + dw * dw;
            if d < best_d {
                best_d = d;
                best = k as u8;
            }
        }
        best
    }

    #[inline]
    fn decode(&self, code: u8) -> [f32; D_SUB] {
        self.centroids[code as usize]
    }

    fn name(&self) -> &'static str {
        "KMeansPq (Lloyd, k=256)"
    }
}
