//! Property tests covering all three projectors.

use ruvector_fastjl_sparse_projection::{
    sq_dist, DenseGaussianJL, FastJL, JLProjector, SparseAchlioptasJL,
};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha20Rng;

fn make_vec(d: usize, seed: u64) -> Vec<f32> {
    let mut rng = ChaCha20Rng::seed_from_u64(seed);
    let mut v: Vec<f32> = (0..d).map(|_| rng.gen_range(-1.0f32..1.0)).collect();
    let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    for x in &mut v { *x /= norm; }
    v
}

fn jl_distances_approx<P: JLProjector>(p: &P, d: usize, trials: usize, tol: f32) {
    // Over `trials` random pairs, the mean squared-distance ratio should be
    // within `tol` of 1.0.  With trials=200 the law of large numbers gives
    // us tight enough bands that tol=0.15 is safe.
    let mut sum_ratio = 0.0f64;
    for t in 0..trials {
        let a = make_vec(d, 1000 + t as u64);
        let b = make_vec(d, 2000 + t as u64);
        let pa = p.project(&a);
        let pb = p.project(&b);
        let d_orig = sq_dist(&a, &b).max(1e-12);
        let d_proj = sq_dist(&pa, &pb);
        sum_ratio += (d_proj / d_orig) as f64;
    }
    let mean = (sum_ratio / trials as f64) as f32;
    assert!(
        (mean - 1.0).abs() < tol,
        "mean sq-dist ratio {} outside 1.0 ± {}", mean, tol
    );
}

#[test]
fn dense_gaussian_preserves_distances() {
    let p = DenseGaussianJL::new(128, 64, 1);
    jl_distances_approx(&p, 128, 200, 0.15);
}

#[test]
fn sparse_achlioptas_preserves_distances() {
    let p = SparseAchlioptasJL::new(128, 64, 1);
    jl_distances_approx(&p, 128, 200, 0.15);
}

#[test]
fn fastjl_preserves_distances() {
    let p = FastJL::new(128, 64, 0.15, 1);
    jl_distances_approx(&p, 128, 200, 0.20);
}

fn assert_deterministic<F: Fn() -> Vec<f32>>(name: &str, f: F) {
    let a = f();
    let b = f();
    assert_eq!(a.len(), b.len(), "{} length mismatch", name);
    for (i, (x, y)) in a.iter().zip(b.iter()).enumerate() {
        assert_eq!(x.to_bits(), y.to_bits(), "{} index {} differs", name, i);
    }
}

#[test]
fn deterministic_given_seed() {
    let x = make_vec(64, 7);
    assert_deterministic("dense", || DenseGaussianJL::new(64, 32, 42).project(&x));
    assert_deterministic("sparse", || SparseAchlioptasJL::new(64, 32, 42).project(&x));
    assert_deterministic("fastjl", || FastJL::new(64, 32, 0.25, 42).project(&x));
}

#[test]
fn panics_on_dim_mismatch() {
    let p = DenseGaussianJL::new(10, 4, 0);
    let bad = vec![0.0; 11];
    let result = std::panic::catch_unwind(|| p.project(&bad));
    assert!(result.is_err());
}

#[test]
fn fastjl_handles_non_power_of_two() {
    let p = FastJL::new(100, 32, 0.2, 0);
    let v = make_vec(100, 0);
    let y = p.project(&v);
    assert_eq!(y.len(), 32);
    let s = y.iter().map(|x| x * x).sum::<f32>();
    assert!(s.is_finite() && s > 0.0);
}
