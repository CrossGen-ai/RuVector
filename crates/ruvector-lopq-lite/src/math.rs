//! Small deterministic math helpers: PRNG, L2 distances, k-means.

#[derive(Clone)]
pub struct Rng {
    state: u64,
}

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self {
            state: seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(0xBF58_476D_1CE4_E5B9),
        }
    }
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    pub fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) / (1u64 << 24) as f32
    }
    pub fn gauss(&mut self) -> f32 {
        // Box–Muller
        let u1 = self.next_f32().max(1e-9);
        let u2 = self.next_f32();
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f32::consts::PI * u2).cos()
    }
    pub fn range(&mut self, n: usize) -> usize {
        (self.next_u64() as usize) % n.max(1)
    }
}

#[inline]
pub fn l2_sq(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let mut s = 0.0f32;
    for i in 0..a.len() {
        let d = a[i] - b[i];
        s += d * d;
    }
    s
}

#[inline]
pub fn l2_sq_strided(a: &[f32], b: &[f32], off: usize, len: usize) -> f32 {
    let mut s = 0.0f32;
    for i in 0..len {
        let d = a[off + i] - b[off + i];
        s += d * d;
    }
    s
}

/// Lloyd k-means (L2). Returns centroids flattened as [k * d] and the
/// assignment vector of length `n`.
pub fn kmeans(
    data: &[f32],
    n: usize,
    d: usize,
    k: usize,
    iters: usize,
    seed: u64,
) -> (Vec<f32>, Vec<u32>) {
    let mut rng = Rng::new(seed);
    // k-means++ init
    let mut centroids = vec![0.0f32; k * d];
    let first = rng.range(n);
    centroids[..d].copy_from_slice(&data[first * d..first * d + d]);
    let mut dists = vec![f32::INFINITY; n];
    for c in 1..k {
        let base = (c - 1) * d;
        let cent = &centroids[base..base + d];
        let mut total = 0.0f32;
        for i in 0..n {
            let dd = l2_sq(&data[i * d..(i + 1) * d], cent);
            if dd < dists[i] {
                dists[i] = dd;
            }
            total += dists[i];
        }
        if total <= 0.0 {
            let pick = rng.range(n);
            centroids[c * d..(c + 1) * d].copy_from_slice(&data[pick * d..(pick + 1) * d]);
            continue;
        }
        let r = rng.next_f32() * total;
        let mut acc = 0.0f32;
        let mut pick = n - 1;
        for i in 0..n {
            acc += dists[i];
            if acc >= r {
                pick = i;
                break;
            }
        }
        centroids[c * d..(c + 1) * d].copy_from_slice(&data[pick * d..(pick + 1) * d]);
    }

    let mut assign = vec![0u32; n];
    for _ in 0..iters {
        // Assign
        for i in 0..n {
            let x = &data[i * d..(i + 1) * d];
            let mut best = 0u32;
            let mut bd = f32::INFINITY;
            for c in 0..k {
                let cc = &centroids[c * d..(c + 1) * d];
                let dd = l2_sq(x, cc);
                if dd < bd {
                    bd = dd;
                    best = c as u32;
                }
            }
            assign[i] = best;
        }
        // Update
        let mut sums = vec![0.0f32; k * d];
        let mut counts = vec![0u32; k];
        for i in 0..n {
            let c = assign[i] as usize;
            counts[c] += 1;
            let x = &data[i * d..(i + 1) * d];
            for j in 0..d {
                sums[c * d + j] += x[j];
            }
        }
        for c in 0..k {
            if counts[c] > 0 {
                let inv = 1.0 / counts[c] as f32;
                for j in 0..d {
                    centroids[c * d + j] = sums[c * d + j] * inv;
                }
            } else {
                // reseed empty cluster
                let pick = rng.range(n);
                centroids[c * d..(c + 1) * d]
                    .copy_from_slice(&data[pick * d..(pick + 1) * d]);
            }
        }
    }
    (centroids, assign)
}
