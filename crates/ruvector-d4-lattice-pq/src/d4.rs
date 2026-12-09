//! D4 lattice primitives and Conway-Sloane closest-point algorithm.
//!
//! D4 = {x ∈ Z^4 : x1 + x2 + x3 + x4 ≡ 0 (mod 2)} is the densest sphere
//! packing in four dimensions (Schläfli lattice, aka the 4-D checkerboard).
//! Its packing density is π²/16 ≈ 0.6169, versus π²/32 for the cubic lattice
//! Z^4 — exactly twice as dense, which corresponds to a ~0.37 bit/dim gain in
//! uniform-source quantization. (Conway & Sloane, "Sphere Packings, Lattices
//! and Groups," 3rd ed., chapter 4.)
//!
//! Conway & Sloane's 1982 fast closest-point algorithm for D4:
//!   1. Round each coordinate of x independently to the nearest integer → g.
//!   2. If the coordinates of g sum to an even integer, g is already the
//!      nearest D4 point. Return g.
//!   3. Otherwise, let d_i = x_i - g_i. Find i* = argmax |d_i| and flip g_{i*}
//!      by ±1 so that the new rounding is "second-best" at that coordinate.
//!      That single flip toggles the sum parity, so the result is in D4.
//!
//! This runs in O(1) ops per 4-D subvector (four rounds, four comparisons,
//! one conditional flip). Compare to Lloyd-style PQ encoding, which needs
//! k=256 full L2 distance computations at d_sub=4 — roughly 1024 flops.

/// A quantized point on the D4 lattice, stored as four signed 8-bit ints.
/// Range ±128 is plenty for any practical subspace scaling.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct D4Point(pub [i8; 4]);

impl D4Point {
    /// Decode to the matching float representation.
    #[inline]
    pub fn to_f32(self) -> [f32; 4] {
        [
            self.0[0] as f32,
            self.0[1] as f32,
            self.0[2] as f32,
            self.0[3] as f32,
        ]
    }

    /// Check the D4 defining relation (sum of coordinates is even).
    #[inline]
    pub fn is_valid(self) -> bool {
        let s: i32 =
            self.0[0] as i32 + self.0[1] as i32 + self.0[2] as i32 + self.0[3] as i32;
        s & 1 == 0
    }
}

/// Conway-Sloane fast closest-point algorithm for D4.
///
/// Returns the integer D4 lattice point nearest to `x` in Euclidean distance.
/// O(1) time, no branches on the hot path after the parity check.
#[inline]
pub fn closest_d4_point(x: [f32; 4]) -> D4Point {
    // Step 1: independent round to nearest integer (banker's rounding is fine;
    // we pick round-half-away-from-zero to match the Conway-Sloane presentation).
    let mut g = [
        round_half_away(x[0]),
        round_half_away(x[1]),
        round_half_away(x[2]),
        round_half_away(x[3]),
    ];

    // Step 2: check parity.
    let sum = g[0] as i32 + g[1] as i32 + g[2] as i32 + g[3] as i32;
    if sum & 1 == 0 {
        return D4Point([
            clamp_i8(g[0]),
            clamp_i8(g[1]),
            clamp_i8(g[2]),
            clamp_i8(g[3]),
        ]);
    }

    // Step 3: find the coordinate with the largest rounding error and flip it
    // toward the "second-nearest" integer so that parity toggles.
    let d = [
        x[0] - g[0] as f32,
        x[1] - g[1] as f32,
        x[2] - g[2] as f32,
        x[3] - g[3] as f32,
    ];

    let mut i_max = 0usize;
    let mut a_max = d[0].abs();
    for i in 1..4 {
        let a = d[i].abs();
        if a > a_max {
            a_max = a;
            i_max = i;
        }
    }

    // Move toward the direction of the residual. If d_{i_max} > 0, x lies above
    // g at that coordinate, so increment; otherwise decrement.
    if d[i_max] >= 0.0 {
        g[i_max] = g[i_max].saturating_add(1);
    } else {
        g[i_max] = g[i_max].saturating_sub(1);
    }

    D4Point([
        clamp_i8(g[0]),
        clamp_i8(g[1]),
        clamp_i8(g[2]),
        clamp_i8(g[3]),
    ])
}

/// Independent round-to-nearest for each coordinate (reference baseline for
/// the Z^4 cubic lattice). This is what naive per-dimension scalar
/// quantization does inside each 4-D subspace.
#[inline]
pub fn closest_z4_point(x: [f32; 4]) -> [i32; 4] {
    [
        round_half_away(x[0]),
        round_half_away(x[1]),
        round_half_away(x[2]),
        round_half_away(x[3]),
    ]
}

#[inline]
fn round_half_away(v: f32) -> i32 {
    // Round half away from zero so the algorithm matches the Conway-Sloane
    // derivation, which assumes "closest integer" with ties broken outward.
    if v >= 0.0 {
        (v + 0.5).floor() as i32
    } else {
        -((-v + 0.5).floor() as i32)
    }
}

#[inline]
fn clamp_i8(v: i32) -> i8 {
    if v > i8::MAX as i32 {
        i8::MAX
    } else if v < i8::MIN as i32 {
        i8::MIN
    } else {
        v as i8
    }
}

/// Enumerate the K lattice points of D4 closest to the origin, sorted by
/// squared norm. Used to build a fixed-size D4 codebook for the quantizer:
/// larger scale → fewer points fit in a given index range, so we trim by norm.
///
/// `radius` is the maximum absolute coordinate value to search (inclusive).
/// We filter to the D4 parity condition and keep the `k` points with the
/// smallest squared norms.
pub fn enumerate_d4_shell(radius: i32, k: usize) -> Vec<D4Point> {
    let mut pts: Vec<(i32, [i8; 4])> = Vec::new();
    for a in -radius..=radius {
        for b in -radius..=radius {
            for c in -radius..=radius {
                for d in -radius..=radius {
                    if (a + b + c + d) & 1 != 0 {
                        continue;
                    }
                    let n2 = a * a + b * b + c * c + d * d;
                    pts.push((n2, [a as i8, b as i8, c as i8, d as i8]));
                }
            }
        }
    }
    pts.sort_by_key(|p| p.0);
    pts.into_iter().take(k).map(|(_, v)| D4Point(v)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn origin_is_fixed_point() {
        let p = closest_d4_point([0.0, 0.0, 0.0, 0.0]);
        assert_eq!(p, D4Point([0, 0, 0, 0]));
        assert!(p.is_valid());
    }

    #[test]
    fn integer_lattice_points_are_their_own_closest() {
        // (1,1,0,0) ∈ D4 (sum=2, even).
        let p = closest_d4_point([1.0, 1.0, 0.0, 0.0]);
        assert_eq!(p, D4Point([1, 1, 0, 0]));
        // (1,0,0,0) is NOT in D4 (sum=1). Closest D4 point should be either
        // (0,0,0,0) or (1,1,0,0)/(1,-1,0,0)/(1,0,1,0)/(1,0,0,1)/(1,0,-1,0) etc.
        // — one of the ±1 neighbors with the same first coord, parity-corrected.
        let p = closest_d4_point([1.0, 0.0, 0.0, 0.0]);
        assert!(p.is_valid());
    }

    #[test]
    fn all_outputs_satisfy_parity() {
        let mut rng_state: u32 = 0xDEADBEEF;
        for _ in 0..1000 {
            let mut v = [0f32; 4];
            for x in &mut v {
                // xorshift to avoid any dep weirdness in the parity test
                rng_state ^= rng_state << 13;
                rng_state ^= rng_state >> 17;
                rng_state ^= rng_state << 5;
                *x = (rng_state as i32 as f32) / (i32::MAX as f32) * 4.0;
            }
            let p = closest_d4_point(v);
            assert!(p.is_valid(), "D4 point {:?} failed parity for input {:?}", p, v);
        }
    }

    #[test]
    fn d4_beats_z4_at_matched_density() {
        // D4 has twice the packing density of Z4, so a fair comparison fixes
        // the number of lattice points per unit volume: scale D4 up by
        // 2^(1/4) ≈ 1.1892 so one unit cell of D4 has the same volume as one
        // unit cell of Z4. At matched density, D4's quantization MSE on
        // uniform random inputs should be lower than Z4's (the normalized
        // second moment of D4 is ≈ 0.0766 vs Z4 ≈ 0.0833, a ~8% improvement).
        // D4's fundamental region has volume 2 (relative to Z^4's volume 1).
        // To match densities (same number of codewords per unit volume) we
        // must shrink D4's fundamental region to volume 1, i.e. scale every
        // coordinate down by 2^(-1/4) ≈ 0.8409.
        let scale_d4 = 2.0f32.powf(-0.25);
        let mut rng_state: u32 = 0xC0DEC0DE;
        let mut d4_mse = 0f64;
        let mut z4_mse = 0f64;
        let n = 20_000;
        for _ in 0..n {
            let mut v = [0f32; 4];
            for x in &mut v {
                rng_state ^= rng_state << 13;
                rng_state ^= rng_state >> 17;
                rng_state ^= rng_state << 5;
                *x = (rng_state as i32 as f32) / (i32::MAX as f32) * 4.0;
            }
            // Z4 at step 1.
            let z4 = closest_z4_point(v);
            for i in 0..4 {
                let e = (v[i] - z4[i] as f32) as f64;
                z4_mse += e * e;
            }
            // D4 at step `scale_d4`: scale input down, quantize, scale up.
            let vs = [
                v[0] / scale_d4,
                v[1] / scale_d4,
                v[2] / scale_d4,
                v[3] / scale_d4,
            ];
            let d4 = closest_d4_point(vs);
            let d4f = d4.to_f32();
            for i in 0..4 {
                let e = (v[i] - d4f[i] * scale_d4) as f64;
                d4_mse += e * e;
            }
        }
        d4_mse /= (4 * n) as f64;
        z4_mse /= (4 * n) as f64;
        println!("D4 MSE (matched density) = {}, Z4 MSE = {}", d4_mse, z4_mse);
        assert!(
            d4_mse < z4_mse,
            "D4 should beat Z4 at matched density: {} vs {}",
            d4_mse,
            z4_mse
        );
    }

    #[test]
    fn shell_enumeration_is_sorted_and_valid() {
        let pts = enumerate_d4_shell(3, 128);
        assert_eq!(pts.len(), 128);
        for p in &pts {
            assert!(p.is_valid());
        }
        // First entry should always be origin.
        assert_eq!(pts[0], D4Point([0, 0, 0, 0]));
    }
}
