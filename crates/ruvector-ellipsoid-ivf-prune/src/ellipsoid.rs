//! Fit a low-rank ellipsoid to a cell of points via deflated power iteration.
//!
//! For each axis we run power iteration on the within-cell covariance (implicit,
//! never materialised) until it converges, record the dominant unit axis and
//! the largest absolute projection as its semi-axis length, then deflate the
//! residuals by subtracting the projection.  After `rank` passes, the
//! orthogonal radius is the max remaining residual norm.

use crate::bound::EllipsoidBound;

/// Fit an `EllipsoidBound` to `points` (each of dim `dim`) around `centroid`.
///
/// `rank` is the number of principal axes to keep (typically 2..=16).  More
/// axes = tighter bound and more bytes per cell.  `iters` is the power
/// iteration cap per axis (10 is enough in practice for 4-significant-digit
/// convergence on well-conditioned data).
pub fn fit_ellipsoid(
    points: &[&[f32]],
    centroid: &[f32],
    rank: usize,
    iters: usize,
) -> EllipsoidBound {
    let dim = centroid.len();
    if points.is_empty() {
        return EllipsoidBound {
            axes: Vec::new(),
            semi_axes: Vec::new(),
            orthogonal_radius: 0.0,
        };
    }

    // Working residuals, centered on centroid.  Deflation mutates them.
    let mut residuals: Vec<Vec<f32>> = points
        .iter()
        .map(|p| {
            debug_assert_eq!(p.len(), dim);
            let mut r = vec![0.0f32; dim];
            for i in 0..dim {
                r[i] = p[i] - centroid[i];
            }
            r
        })
        .collect();

    let mut axes: Vec<Vec<f32>> = Vec::with_capacity(rank);
    let mut semi_axes: Vec<f32> = Vec::with_capacity(rank);

    for _ in 0..rank {
        let axis = power_iteration(&residuals, dim, iters);
        let Some(axis) = axis else {
            break;
        };

        // Record max absolute projection as semi-axis length.
        let mut max_abs_proj = 0.0f32;
        for r in &residuals {
            let proj: f32 = axis.iter().zip(r.iter()).map(|(a, x)| a * x).sum();
            if proj.abs() > max_abs_proj {
                max_abs_proj = proj.abs();
            }
        }

        // Deflate: r <- r - <r, a> a  for every residual.
        for r in residuals.iter_mut() {
            let proj: f32 = axis.iter().zip(r.iter()).map(|(a, x)| a * x).sum();
            for i in 0..dim {
                r[i] -= proj * axis[i];
            }
        }

        axes.push(axis);
        semi_axes.push(max_abs_proj);
    }

    // Orthogonal radius = max remaining norm.
    let mut orth = 0.0f32;
    for r in &residuals {
        let n2: f32 = r.iter().map(|&x| x * x).sum();
        let n = n2.sqrt();
        if n > orth {
            orth = n;
        }
    }

    EllipsoidBound {
        axes,
        semi_axes,
        orthogonal_radius: orth,
    }
}

/// Power iteration on the covariance X^T X / n (implicitly) returning the
/// dominant unit axis, or None if the residuals are effectively zero.
fn power_iteration(residuals: &[Vec<f32>], dim: usize, iters: usize) -> Option<Vec<f32>> {
    // Seed with deterministic direction: sum of signs of first coordinate etc.
    let mut v = vec![0.0f32; dim];
    for (i, r) in residuals.iter().enumerate() {
        let sign = if (i & 1) == 0 { 1.0 } else { -1.0 };
        for j in 0..dim {
            v[j] += sign * r[j];
        }
    }
    let n0 = norm(&v);
    if n0 < 1e-12 {
        // Fallback: use the longest residual directly.
        let best = residuals
            .iter()
            .max_by(|a, b| {
                let na: f32 = a.iter().map(|&x| x * x).sum();
                let nb: f32 = b.iter().map(|&x| x * x).sum();
                na.partial_cmp(&nb).unwrap_or(std::cmp::Ordering::Equal)
            })?;
        let nb = norm(best);
        if nb < 1e-12 {
            return None;
        }
        return Some(best.iter().map(|x| x / nb).collect());
    }
    for i in 0..dim {
        v[i] /= n0;
    }

    let mut w = vec![0.0f32; dim];
    for _ in 0..iters {
        // w = sum_r (<r, v> * r)  (X^T X v)
        for wi in w.iter_mut() {
            *wi = 0.0;
        }
        for r in residuals {
            let proj: f32 = r.iter().zip(v.iter()).map(|(x, y)| x * y).sum();
            for j in 0..dim {
                w[j] += proj * r[j];
            }
        }
        let nw = norm(&w);
        if nw < 1e-12 {
            return None;
        }
        for i in 0..dim {
            v[i] = w[i] / nw;
        }
    }
    Some(v)
}

#[inline]
fn norm(v: &[f32]) -> f32 {
    v.iter().map(|&x| x * x).sum::<f32>().sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fit_recovers_axis_for_rank_one_data() {
        // Points along (1,0): (1,0), (2,0), (-3,0). Centroid at origin.
        let p1 = [1.0f32, 0.0];
        let p2 = [2.0f32, 0.0];
        let p3 = [-3.0f32, 0.0];
        let pts: Vec<&[f32]> = vec![&p1, &p2, &p3];
        let c = [0.0f32, 0.0];
        let ell = fit_ellipsoid(&pts, &c, 1, 20);
        assert_eq!(ell.axes.len(), 1);
        // Axis should be +/- (1, 0).
        assert!((ell.axes[0][0].abs() - 1.0).abs() < 1e-3);
        assert!(ell.axes[0][1].abs() < 1e-3);
        // Semi-axis should be max |proj| = 3.
        assert!((ell.semi_axes[0] - 3.0).abs() < 1e-3);
        // Orthogonal radius should be ~0.
        assert!(ell.orthogonal_radius < 1e-3);
    }

    #[test]
    fn fit_captures_two_axes_on_stretched_plane() {
        // Genuinely rank-2 data: spread along x (large) and y (small),
        // zero along z. Both axes must be recovered.
        let pts_owned: Vec<Vec<f32>> = vec![
            vec![10.0, 0.0, 0.0],
            vec![-10.0, 0.0, 0.0],
            vec![0.0, 1.0, 0.0],
            vec![0.0, -1.0, 0.0],
            vec![5.0, 0.5, 0.0],
            vec![-5.0, -0.5, 0.0],
        ];
        let pts: Vec<&[f32]> = pts_owned.iter().map(|v| v.as_slice()).collect();
        let c = [0.0f32, 0.0, 0.0];
        let ell = fit_ellipsoid(&pts, &c, 2, 30);
        assert_eq!(ell.axes.len(), 2);
        // First axis should dominate (large semi-axis), orthogonal should be ~0.
        assert!(ell.semi_axes[0] > ell.semi_axes[1]);
        assert!(ell.orthogonal_radius < 1e-2);
    }
}
