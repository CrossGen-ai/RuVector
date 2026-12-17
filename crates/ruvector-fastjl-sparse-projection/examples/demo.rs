//! Tiny end-to-end demo: build each projector, project a random vector,
//! print output dim and projected norm.

use ruvector_fastjl_sparse_projection::{
    DenseGaussianJL, FastJL, JLProjector, SparseAchlioptasJL,
};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha20Rng;

fn main() {
    let d = 256;
    let k = 64;
    let mut rng = ChaCha20Rng::seed_from_u64(1);
    let mut x: Vec<f32> = (0..d).map(|_| rng.gen_range(-1.0f32..1.0)).collect();
    let norm = x.iter().map(|v| v * v).sum::<f32>().sqrt();
    for v in &mut x { *v /= norm; }
    println!("input dim={} k={} ‖x‖=1", d, k);

    let projectors: Vec<Box<dyn JLProjector>> = vec![
        Box::new(DenseGaussianJL::new(d, k, 1)),
        Box::new(SparseAchlioptasJL::new(d, k, 1)),
        Box::new(FastJL::new(d, k, 0.1, 1)),
    ];
    for p in &projectors {
        let y = p.project(&x);
        let sq = y.iter().map(|v| v * v).sum::<f32>();
        println!("  {:<18}  out_dim={}  ‖y‖²={:.4}", p.name(), y.len(), sq);
    }
}
