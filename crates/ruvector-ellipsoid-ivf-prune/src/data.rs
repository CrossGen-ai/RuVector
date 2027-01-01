//! Deterministic synthetic data generator.
//!
//! We emit anisotropic Gaussian clusters: each cluster has its own random
//! orthonormal basis and per-axis standard deviations drawn from a log-uniform
//! range, so within-cell covariance is markedly anisotropic.  This is exactly
//! the regime where an ellipsoid bound helps.

/// Tiny splitmix64-backed PRNG so the bench is reproducible without adding
/// a `rand` dependency.  Not cryptographic; only used to fabricate data.
#[derive(Clone)]
pub struct Rng {
    state: u64,
}

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self {
            state: seed.wrapping_add(0x9E3779B97F4A7C15),
        }
    }
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E3779B97F4A7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        z ^ (z >> 31)
    }
    pub fn uniform(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / (1u32 << 24) as f32
    }
    /// Box-Muller standard normal sample.
    pub fn normal(&mut self) -> f32 {
        let u1 = (self.uniform() + 1e-7).min(1.0 - 1e-7);
        let u2 = self.uniform();
        (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos()
    }
}

/// Build an anisotropic Gaussian mixture.  Returns `(points, labels)` where
/// `points.len() == n`, each of dim `d`, and `labels[i]` is the index of the
/// generating cluster.
pub fn anisotropic_gmm(
    n: usize,
    d: usize,
    k: usize,
    seed: u64,
) -> (Vec<Vec<f32>>, Vec<usize>) {
    let mut rng = Rng::new(seed);

    // Cluster centers: uniform in [-5, 5]^d.
    let centers: Vec<Vec<f32>> = (0..k)
        .map(|_| (0..d).map(|_| (rng.uniform() - 0.5) * 10.0).collect())
        .collect();

    // Per-cluster principal basis (Gram-Schmidt of random Gaussians) + stds.
    let bases: Vec<Vec<Vec<f32>>> = (0..k)
        .map(|_| random_orthobasis(d, d.min(16), &mut rng))
        .collect();
    let stds: Vec<Vec<f32>> = (0..k)
        .map(|_| {
            let r = d.min(16);
            (0..r)
                .map(|j| {
                    // Log-uniform: exp(uniform in [log 0.1, log 3])
                    let lo = (0.1f32).ln();
                    let hi = (3.0f32).ln();
                    let t = rng.uniform();
                    (lo + (hi - lo) * t).exp()
                        * if j == 0 { 3.0 } else { 1.0 } // accentuate top axis
                })
                .collect()
        })
        .collect();

    let mut points = Vec::with_capacity(n);
    let mut labels = Vec::with_capacity(n);
    for i in 0..n {
        let c = i % k; // round-robin assignment
        labels.push(c);
        let mut p = centers[c].clone();
        let basis = &bases[c];
        let std = &stds[c];
        for (j, axis) in basis.iter().enumerate() {
            let z = rng.normal() * std[j];
            for dim_i in 0..d {
                p[dim_i] += z * axis[dim_i];
            }
        }
        points.push(p);
    }
    (points, labels)
}

/// Build `m` query vectors with the same generator (but a different seed) as
/// the index data.  Queries are sampled from the same mixture so they are
/// semantically in-distribution.
pub fn make_queries(m: usize, d: usize, k: usize, seed: u64) -> Vec<Vec<f32>> {
    let (q, _) = anisotropic_gmm(m, d, k, seed);
    q
}

fn random_orthobasis(d: usize, r: usize, rng: &mut Rng) -> Vec<Vec<f32>> {
    let mut vs: Vec<Vec<f32>> = (0..r)
        .map(|_| (0..d).map(|_| rng.normal()).collect())
        .collect();
    // Modified Gram-Schmidt.
    for i in 0..r {
        for j in 0..i {
            let proj: f32 = vs[i].iter().zip(vs[j].iter()).map(|(a, b)| a * b).sum();
            for k in 0..d {
                vs[i][k] -= proj * vs[j][k];
            }
        }
        let n: f32 = vs[i].iter().map(|&x| x * x).sum::<f32>().sqrt();
        if n < 1e-9 {
            // Degenerate; replace with e_i.
            for k in 0..d {
                vs[i][k] = if k == i { 1.0 } else { 0.0 };
            }
        } else {
            for k in 0..d {
                vs[i][k] /= n;
            }
        }
    }
    vs
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rng_is_deterministic() {
        let mut a = Rng::new(42);
        let mut b = Rng::new(42);
        for _ in 0..100 {
            assert_eq!(a.next_u64(), b.next_u64());
        }
    }

    #[test]
    fn gmm_produces_right_shape() {
        let (pts, labels) = anisotropic_gmm(200, 16, 8, 123);
        assert_eq!(pts.len(), 200);
        assert_eq!(labels.len(), 200);
        assert!(pts.iter().all(|p| p.len() == 16));
    }
}
