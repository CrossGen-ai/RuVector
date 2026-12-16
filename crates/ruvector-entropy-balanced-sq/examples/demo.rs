//! Minimal walkthrough: fit EBSQ on synthetic mixed-tail data, print entropy.

use ruvector_entropy_balanced_sq::{EntropyBalancedSq, Quantizer, UniformSq, LloydMaxSq};

fn mixed_data(n: usize, d: usize, seed: u64) -> Vec<f32> {
    // Heavy-tailed: mixture of N(0,1) and N(0, 5^2) 10% outliers.
    let mut v = Vec::with_capacity(n * d);
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    let mut nxt = || {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((s >> 32) as u32 as f64) / (u32::MAX as f64 + 1.0)
    };
    for _ in 0..(n * d / 2) {
        let u1 = (nxt()).max(1e-12);
        let u2 = nxt();
        let r = (-2.0 * u1.ln()).sqrt();
        let th = 2.0 * std::f64::consts::PI * u2;
        let is_tail = nxt() < 0.10;
        let scale = if is_tail { 5.0 } else { 1.0 };
        v.push((scale * r * th.cos()) as f32);
        v.push((scale * r * th.sin()) as f32);
    }
    v
}

fn main() {
    let d = 32;
    let n = 8192;
    let data = mixed_data(n, d, 7);

    for &lvl in &[4usize, 16, 256] {
        let eb = EntropyBalancedSq::fit(d, &data, lvl);
        let un = UniformSq::fit(d, &data, lvl);
        let ll = LloydMaxSq::fit(d, &data, lvl);

        let eb_mse = eb.reconstruction_mse(&data);
        let un_mse = un.reconstruction_mse(&data);
        let ll_mse = ll.reconstruction_mse(&data);
        let eb_h = eb.code_entropy(&data);

        println!(
            "L={:>3} bits={}  EBSQ mse={:.5}  entropy={:.3}/{}  UniformSq mse={:.5}  LloydMax mse={:.5}",
            lvl,
            eb.bits(),
            eb_mse,
            eb_h,
            (lvl as f64).log2(),
            un_mse,
            ll_mse,
        );
    }
}
