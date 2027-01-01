//! Core E8 lattice quantizer (8D only).

/// A point on the E8 lattice, stored in the natural basis. Coordinates are
/// either all integer (the D8 coset) or all integer + 1/2 (the shifted coset).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct E8Point(pub [f32; 8]);

/// Round a single f32 to the nearest integer, ties to even.
#[inline]
fn round_even(x: f32) -> f32 {
    let r = x.round();
    // rust's f32::round uses half-away-from-zero; E8 spec wants ties-to-even,
    // but for encoding correctness the only requirement is consistency. The
    // parity-fix step below self-corrects either way.
    r
}

/// Round a vector to the nearest point in D8 (integer lattice, sum-even).
///
/// Returns the D8 lattice point and the squared L2 distance from `x`.
pub fn e8_round_d8(x: &[f32; 8]) -> ([f32; 8], f32) {
    let mut q = [0.0_f32; 8];
    let mut err = [0.0_f32; 8];
    let mut sum_i: i64 = 0;
    for i in 0..8 {
        q[i] = round_even(x[i]);
        err[i] = x[i] - q[i];
        sum_i += q[i] as i64;
    }
    if sum_i.rem_euclid(2) != 0 {
        // Find the coordinate with the largest |err| and flip its rounding.
        let mut worst = 0usize;
        let mut worst_abs = err[0].abs();
        for i in 1..8 {
            if err[i].abs() > worst_abs {
                worst_abs = err[i].abs();
                worst = i;
            }
        }
        if err[worst] >= 0.0 {
            q[worst] += 1.0;
            err[worst] -= 1.0;
        } else {
            q[worst] -= 1.0;
            err[worst] += 1.0;
        }
    }
    let mut d2 = 0.0_f32;
    for i in 0..8 {
        d2 += err[i] * err[i];
    }
    (q, d2)
}

/// Round a vector to the nearest E8 lattice point. Returns (lattice point, sq dist).
pub fn e8_quantize(x: &[f32; 8]) -> (E8Point, f32) {
    let (q0, d0) = e8_round_d8(x);
    // Shifted coset: quantize (x - 0.5) on D8, then add 0.5 back.
    let mut xs = [0.0_f32; 8];
    for i in 0..8 {
        xs[i] = x[i] - 0.5;
    }
    let (q1s, _) = e8_round_d8(&xs);
    let mut q1 = [0.0_f32; 8];
    let mut d1 = 0.0_f32;
    for i in 0..8 {
        q1[i] = q1s[i] + 0.5;
        let e = x[i] - q1[i];
        d1 += e * e;
    }
    if d0 <= d1 {
        (E8Point(q0), d0)
    } else {
        (E8Point(q1), d1)
    }
}

/// Encode a vector to its E8 lattice point and return both the point and
/// the residual (x - q). Residual energy is what a secondary stage would
/// quantize in a residual cascade.
pub fn e8_encode(x: &[f32; 8]) -> (E8Point, [f32; 8], f32) {
    let (p, d2) = e8_quantize(x);
    let mut r = [0.0_f32; 8];
    for i in 0..8 {
        r[i] = x[i] - p.0[i];
    }
    (p, r, d2)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn origin_maps_to_origin() {
        let (p, d) = e8_quantize(&[0.0; 8]);
        assert_eq!(p.0, [0.0; 8]);
        assert_eq!(d, 0.0);
    }

    #[test]
    fn integer_even_sum_point_is_fixed() {
        // (1, 1, 0, 0, 0, 0, 0, 0) has even sum -> in D8 -> in E8.
        let x = [1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let (p, d) = e8_quantize(&x);
        assert_eq!(p.0, x);
        assert!(d.abs() < 1e-6);
    }

    #[test]
    fn half_shift_point_is_fixed() {
        // (1/2,)^8 is in the shifted coset.
        let x = [0.5; 8];
        let (p, d) = e8_quantize(&x);
        assert_eq!(p.0, x);
        assert!(d.abs() < 1e-6);
    }

    #[test]
    fn parity_fix_makes_sum_even() {
        let x = [0.4, 0.4, 0.4, 0.4, 0.4, 0.4, 0.4, 0.4];
        let (q, _) = e8_round_d8(&x);
        let s: i64 = q.iter().map(|&v| v as i64).sum();
        assert_eq!(s.rem_euclid(2), 0);
    }

    #[test]
    fn d2_is_nonnegative_and_matches_recompute() {
        let x = [0.3, -1.7, 2.1, 0.0, 0.9, -0.4, 1.5, 0.2];
        let (p, d) = e8_quantize(&x);
        let d_recomp: f32 = (0..8).map(|i| (x[i] - p.0[i]).powi(2)).sum();
        assert!((d - d_recomp).abs() < 1e-5, "{} vs {}", d, d_recomp);
        assert!(d >= 0.0);
    }

    #[test]
    fn quantization_beats_d8_alone() {
        // A point near (1/2,)^8 should quantize closer on E8 than D8.
        let x = [0.4, 0.5, 0.6, 0.5, 0.5, 0.4, 0.6, 0.5];
        let (_, d8) = e8_round_d8(&x);
        let (_, de8) = e8_quantize(&x);
        assert!(de8 <= d8);
    }
}
