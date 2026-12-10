//! Count-Sketch projection for approximate inner-product prefiltering.
//!
//! Signed Count-Sketch (Charikar/Weinberger) hashes each input dimension `i`
//! into one of `m` output buckets `h(i)` with a random sign `s(i) ∈ {-1,+1}`.
//! Projection is O(d): a single pass, one add per input dim, zero multiplies.
//! `E[<Pa, Pb>] = <a, b>` (unbiased inner-product estimator).
//!
//! Backends share a [`Projector`] trait so a database can swap sketch width,
//! hash family, or an orthogonal projector (Gaussian baseline here) without
//! changing scan code.

use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha12Rng;

/// Any d → m projector that preserves inner-product in expectation.
pub trait Projector: Send + Sync {
    fn input_dim(&self) -> usize;
    fn output_dim(&self) -> usize;
    /// Project `x` (length `input_dim`) into `out` (length `output_dim`).
    fn project(&self, x: &[f32], out: &mut [f32]);
}

/// Signed Count-Sketch: O(d) projection, zero multiplies.
///
/// `bucket[i]` ∈ [0, m) and `sign[i]` ∈ {-1,+1} for each input dimension `i`.
pub struct CountSketch {
    d: usize,
    m: usize,
    bucket: Vec<u32>,
    sign: Vec<i8>,
    /// Normalizer so that E[<Pa,Pb>] = <a,b>. For Count-Sketch the raw
    /// estimator is already unbiased, so scale = 1.0. Kept explicit for
    /// symmetry with Gaussian backend.
    scale: f32,
}

impl CountSketch {
    pub fn new(d: usize, m: usize, seed: u64) -> Self {
        assert!(d > 0 && m > 0);
        let mut rng = ChaCha12Rng::seed_from_u64(seed);
        let mut bucket = Vec::with_capacity(d);
        let mut sign = Vec::with_capacity(d);
        for _ in 0..d {
            bucket.push(rng.gen_range(0..m as u32));
            sign.push(if rng.gen::<bool>() { 1 } else { -1 });
        }
        Self { d, m, bucket, sign, scale: 1.0 }
    }
}

impl Projector for CountSketch {
    #[inline]
    fn input_dim(&self) -> usize { self.d }
    #[inline]
    fn output_dim(&self) -> usize { self.m }

    #[inline]
    fn project(&self, x: &[f32], out: &mut [f32]) {
        debug_assert_eq!(x.len(), self.d);
        debug_assert_eq!(out.len(), self.m);
        for v in out.iter_mut() { *v = 0.0; }
        // One add per input dim. No multiplies on the sign path:
        // we fuse sign into add/sub.
        for i in 0..self.d {
            let b = unsafe { *self.bucket.get_unchecked(i) } as usize;
            let s = unsafe { *self.sign.get_unchecked(i) };
            let xi = unsafe { *x.get_unchecked(i) };
            // Branch-predictable: sign is ±1 chosen at build time.
            let slot = unsafe { out.get_unchecked_mut(b) };
            if s > 0 { *slot += xi; } else { *slot -= xi; }
        }
        if self.scale != 1.0 {
            for v in out.iter_mut() { *v *= self.scale; }
        }
    }
}

/// Dense Gaussian JL projection (baseline): P ∈ R^{m×d} with entries
/// ~ N(0, 1/m). Unbiased IP estimator, O(d·m) projection cost.
pub struct GaussianJL {
    d: usize,
    m: usize,
    mat: Vec<f32>, // row-major, m rows × d cols
}

impl GaussianJL {
    pub fn new(d: usize, m: usize, seed: u64) -> Self {
        assert!(d > 0 && m > 0);
        let mut rng = ChaCha12Rng::seed_from_u64(seed);
        let scale = (1.0f32 / m as f32).sqrt();
        let mut mat = Vec::with_capacity(m * d);
        for _ in 0..(m * d) {
            // Box-Muller
            let u1: f32 = rng.gen_range(f32::EPSILON..1.0);
            let u2: f32 = rng.gen();
            let z = (-2.0 * u1.ln()).sqrt() * (2.0 * std::f32::consts::PI * u2).cos();
            mat.push(z * scale);
        }
        Self { d, m, mat }
    }
}

impl Projector for GaussianJL {
    #[inline] fn input_dim(&self) -> usize { self.d }
    #[inline] fn output_dim(&self) -> usize { self.m }

    #[inline]
    fn project(&self, x: &[f32], out: &mut [f32]) {
        debug_assert_eq!(x.len(), self.d);
        debug_assert_eq!(out.len(), self.m);
        for (j, slot) in out.iter_mut().enumerate() {
            let row = &self.mat[j * self.d..(j + 1) * self.d];
            let mut acc = 0.0f32;
            for i in 0..self.d { acc += row[i] * x[i]; }
            *slot = acc;
        }
    }
}

/// Sparse Rademacher (Achlioptas-style, density 1/3): each matrix entry
/// is +sqrt(3), -sqrt(3) with prob 1/6 each, 0 with prob 2/3. Projection
/// sees only the nonzero entries, giving a middle-ground cost.
pub struct SparseRademacher {
    d: usize,
    m: usize,
    /// For each output bucket j, list of (input_i, sign) with sign ∈ {-1,+1}.
    nz: Vec<Vec<(u32, i8)>>,
    scale: f32,
}

impl SparseRademacher {
    pub fn new(d: usize, m: usize, seed: u64) -> Self {
        let mut rng = ChaCha12Rng::seed_from_u64(seed);
        let mut nz = vec![Vec::new(); m];
        for j in 0..m {
            for i in 0..d {
                let r: f32 = rng.gen();
                if r < 1.0 / 6.0 {
                    nz[j].push((i as u32, 1));
                } else if r < 1.0 / 3.0 {
                    nz[j].push((i as u32, -1));
                }
            }
        }
        // entries are ±sqrt(3), rescaled by 1/sqrt(m) to make IP unbiased.
        let scale = (3.0f32 / m as f32).sqrt();
        Self { d, m, nz, scale }
    }
}

impl Projector for SparseRademacher {
    #[inline] fn input_dim(&self) -> usize { self.d }
    #[inline] fn output_dim(&self) -> usize { self.m }

    #[inline]
    fn project(&self, x: &[f32], out: &mut [f32]) {
        debug_assert_eq!(x.len(), self.d);
        debug_assert_eq!(out.len(), self.m);
        for (j, row_nz) in self.nz.iter().enumerate() {
            let mut acc = 0.0f32;
            for &(i, s) in row_nz {
                let xi = x[i as usize];
                if s > 0 { acc += xi; } else { acc -= xi; }
            }
            out[j] = acc * self.scale;
        }
    }
}

/// Plain dot product on `f32` slices (no SIMD; LLVM autovectorizes).
#[inline]
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let mut acc = 0.0f32;
    for i in 0..a.len() { acc += a[i] * b[i]; }
    acc
}

/// Build the sketch table: project each row of `vecs` once.
/// `vecs` is row-major (`n × d`). Returns an `n × m` row-major table.
pub fn build_table(p: &dyn Projector, vecs: &[f32], n: usize) -> Vec<f32> {
    let d = p.input_dim();
    let m = p.output_dim();
    assert_eq!(vecs.len(), n * d);
    let mut out = vec![0.0f32; n * m];
    for k in 0..n {
        let x = &vecs[k * d..(k + 1) * d];
        let y = &mut out[k * m..(k + 1) * m];
        p.project(x, y);
    }
    out
}

/// Score every database vector against a projected query, return top-k
/// indices. Used as a *prefilter*: pass the shortlist to an exact rerank.
pub fn topk_approx(table: &[f32], m: usize, query_sketch: &[f32], k: usize) -> Vec<(usize, f32)> {
    assert_eq!(query_sketch.len(), m);
    let n = table.len() / m;
    let mut scored: Vec<(usize, f32)> = (0..n)
        .map(|i| (i, dot(&table[i * m..(i + 1) * m], query_sketch)))
        .collect();
    // Partial sort, descending.
    let k = k.min(n);
    scored.select_nth_unstable_by(k.saturating_sub(1).min(n - 1), |a, b| {
        b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal)
    });
    scored.truncate(k);
    scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    scored
}

/// Exact top-k on raw vectors. Used as an oracle for recall measurement
/// and as the rerank step after `topk_approx` returns a shortlist.
pub fn topk_exact(vecs: &[f32], d: usize, query: &[f32], k: usize) -> Vec<(usize, f32)> {
    let n = vecs.len() / d;
    let mut scored: Vec<(usize, f32)> = (0..n)
        .map(|i| (i, dot(&vecs[i * d..(i + 1) * d], query)))
        .collect();
    let k = k.min(n);
    scored.select_nth_unstable_by(k.saturating_sub(1).min(n - 1), |a, b| {
        b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal)
    });
    scored.truncate(k);
    scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    scored
}

/// Recall@k of a shortlist against the ground-truth top-k.
pub fn recall_at_k(approx: &[(usize, f32)], exact: &[(usize, f32)], k: usize) -> f32 {
    let truth: std::collections::HashSet<usize> =
        exact.iter().take(k).map(|(i, _)| *i).collect();
    let hits = approx.iter().take(k).filter(|(i, _)| truth.contains(i)).count();
    hits as f32 / k as f32
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::{Rng, SeedableRng};
    use rand_chacha::ChaCha12Rng;

    fn gen_vecs(n: usize, d: usize, seed: u64) -> Vec<f32> {
        let mut rng = ChaCha12Rng::seed_from_u64(seed);
        (0..n * d).map(|_| rng.gen::<f32>() * 2.0 - 1.0).collect()
    }

    #[test]
    fn count_sketch_ip_is_unbiased() {
        let d = 128;
        let m = 256;
        let x = gen_vecs(1, d, 1);
        let y = gen_vecs(1, d, 2);
        let truth = dot(&x, &y);

        let mut est = 0.0f64;
        let trials = 64;
        for s in 0..trials {
            let p = CountSketch::new(d, m, 100 + s);
            let mut px = vec![0.0f32; m];
            let mut py = vec![0.0f32; m];
            p.project(&x, &mut px);
            p.project(&y, &mut py);
            est += dot(&px, &py) as f64;
        }
        est /= trials as f64;
        let err = (est - truth as f64).abs();
        // With 64 trials of CS at m=256, bias should be well under |<x,y>|.
        assert!(err < truth.abs() as f64 * 0.5 + 0.5,
                "biased: est={est} truth={truth} err={err}");
    }

    #[test]
    fn gaussian_shapes_match() {
        let p = GaussianJL::new(32, 16, 7);
        assert_eq!(p.input_dim(), 32);
        assert_eq!(p.output_dim(), 16);
        let x = vec![1.0; 32];
        let mut y = vec![0.0; 16];
        p.project(&x, &mut y);
    }

    #[test]
    fn sparse_rademacher_projects() {
        let p = SparseRademacher::new(64, 32, 11);
        let x = gen_vecs(1, 64, 3);
        let mut y = vec![0.0f32; 32];
        p.project(&x, &mut y);
        // not all zero on random input
        assert!(y.iter().any(|v| v.abs() > 1e-6));
    }

    fn normalize(v: &mut [f32]) {
        let n = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-12);
        for x in v.iter_mut() { *x /= n; }
    }

    #[test]
    fn prefilter_recall_beats_random() {
        // Build a clustered dataset: 20 clusters * 100 members with jitter.
        // This mirrors the real workload — sketches need geometric structure
        // to beat random, and i.i.d. uniform noise in 128-d has essentially
        // none.
        let d = 128;
        let m = 256;
        let n_centers = 20;
        let per = 100;
        let n = n_centers * per;
        let k = 10;
        let shortlist = 100;

        let mut rng = ChaCha12Rng::seed_from_u64(42);
        let centers: Vec<Vec<f32>> = (0..n_centers).map(|_| {
            let mut v: Vec<f32> = (0..d).map(|_| rng.gen::<f32>() * 2.0 - 1.0).collect();
            normalize(&mut v);
            v
        }).collect();
        let mut db = Vec::with_capacity(n * d);
        for c in &centers {
            for _ in 0..per {
                let mut row: Vec<f32> = c.iter()
                    .map(|v| v + 0.1 * (rng.gen::<f32>() * 2.0 - 1.0)).collect();
                normalize(&mut row);
                db.extend_from_slice(&row);
            }
        }
        // Query near a center.
        let mut q: Vec<f32> = centers[3].iter()
            .map(|v| v + 0.05 * (rng.gen::<f32>() * 2.0 - 1.0)).collect();
        normalize(&mut q);

        let p = CountSketch::new(d, m, 99);
        let table = build_table(&p, &db, n);
        let mut qs = vec![0.0f32; m];
        p.project(&q, &mut qs);

        let approx = topk_approx(&table, m, &qs, shortlist);
        let exact = topk_exact(&db, d, &q, k);

        // Prefilter metric: does the top-`shortlist` sketch result
        // CONTAIN the exact top-`k`? Random would give shortlist/n = 5%.
        let truth: std::collections::HashSet<usize> = exact.iter().map(|(i,_)| *i).collect();
        let hits = approx.iter().filter(|(i,_)| truth.contains(i)).count();
        let r = hits as f32 / k as f32;
        assert!(r >= 0.8, "shortlist contained {hits}/{k} of true top: {r}");
    }
}
