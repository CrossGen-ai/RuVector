//! Per-cell lower-bound models.
//!
//! The scanner probes a cell only if `bound(q, cell) <= current_kth_best`, so
//! anything that returns a valid *lower bound* on `min_{x in cell} ||q - x||`
//! keeps recall intact.

/// Lower bound on the distance from a query to any member of a cell.
pub trait CellBound {
    /// Return a squared-distance lower bound (cheaper to compare against the
    /// squared-distance heap kept by the scanner).
    fn lower_bound_sq(&self, query: &[f32], centroid: &[f32]) -> f32;

    /// Storage cost (bytes) of this bound, reported for budgeting.
    fn bytes(&self) -> usize;
}

/// Classical IVF ball bound: `max(0, ||q-c|| - R_max)` where `R_max` is the
/// largest residual norm within the cell.  One scalar per cell.
#[derive(Clone, Debug)]
pub struct SphericalBound {
    pub max_radius: f32,
}

impl CellBound for SphericalBound {
    fn lower_bound_sq(&self, query: &[f32], centroid: &[f32]) -> f32 {
        let d2 = sq_dist(query, centroid);
        let d = d2.sqrt();
        let gap = (d - self.max_radius).max(0.0);
        gap * gap
    }

    fn bytes(&self) -> usize {
        std::mem::size_of::<f32>()
    }
}

/// Low-rank anisotropic ellipsoid bound.
///
/// The cell is modelled as points that lie inside an axis-aligned ellipsoid
/// in a learned orthonormal basis of `rank` directions, plus an orthogonal
/// residual ball of radius `orthogonal_radius`.  The lower bound shrinks the
/// query residual component-wise by each axis semi-axis and the orthogonal
/// component by the orthogonal radius, then returns the remaining norm.
#[derive(Clone, Debug)]
pub struct EllipsoidBound {
    /// Orthonormal axes, length `rank`, each of dim `d`.
    pub axes: Vec<Vec<f32>>,
    /// Semi-axis lengths along each axis (max absolute projection).
    pub semi_axes: Vec<f32>,
    /// Max norm of the residual orthogonal to the axis span (single scalar).
    pub orthogonal_radius: f32,
}

impl CellBound for EllipsoidBound {
    fn lower_bound_sq(&self, query: &[f32], centroid: &[f32]) -> f32 {
        // r = q - c
        let d = query.len();
        debug_assert_eq!(d, centroid.len());
        let mut r = vec![0.0f32; d];
        for i in 0..d {
            r[i] = query[i] - centroid[i];
        }

        let mut bound_sq = 0.0f32;
        let mut proj_sq_sum = 0.0f32;
        let r_norm_sq: f32 = r.iter().map(|&x| x * x).sum();

        // Along each learned axis, clamp the projection by the semi-axis.
        for (axis, &s) in self.axes.iter().zip(self.semi_axes.iter()) {
            let proj: f32 = axis.iter().zip(r.iter()).map(|(a, x)| a * x).sum();
            proj_sq_sum += proj * proj;
            let gap = proj.abs() - s;
            if gap > 0.0 {
                bound_sq += gap * gap;
            }
        }

        // Residual perpendicular to all axes, clamped by orthogonal_radius.
        let perp_sq = (r_norm_sq - proj_sq_sum).max(0.0);
        let perp = perp_sq.sqrt();
        let perp_gap = perp - self.orthogonal_radius;
        if perp_gap > 0.0 {
            bound_sq += perp_gap * perp_gap;
        }

        bound_sq
    }

    fn bytes(&self) -> usize {
        // axes: rank * d * 4 bytes, semi_axes: rank * 4, ortho: 4.
        let d = self.axes.first().map(|a| a.len()).unwrap_or(0);
        self.axes.len() * d * 4 + self.semi_axes.len() * 4 + 4
    }
}

#[inline]
fn sq_dist(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let mut s = 0.0f32;
    for i in 0..a.len() {
        let d = a[i] - b[i];
        s += d * d;
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spherical_bound_is_zero_inside_ball() {
        let b = SphericalBound { max_radius: 2.0 };
        let q = vec![0.0; 4];
        let c = vec![1.0, 0.0, 0.0, 0.0];
        // ||q-c|| = 1, radius 2, gap = 0.
        assert_eq!(b.lower_bound_sq(&q, &c), 0.0);
    }

    #[test]
    fn spherical_bound_positive_outside_ball() {
        let b = SphericalBound { max_radius: 1.0 };
        let q = vec![0.0; 4];
        let c = vec![3.0, 0.0, 0.0, 0.0];
        // ||q-c|| = 3, radius 1, gap^2 = 4.
        assert!((b.lower_bound_sq(&q, &c) - 4.0).abs() < 1e-5);
    }

    #[test]
    fn ellipsoid_bound_zero_when_projection_within_semi_axis() {
        // Axis aligned with x, semi-axis 3; query 1 unit along x; orth radius 0.
        let b = EllipsoidBound {
            axes: vec![vec![1.0, 0.0, 0.0]],
            semi_axes: vec![3.0],
            orthogonal_radius: 0.0,
        };
        let q = vec![0.0, 0.0, 0.0];
        let c = vec![1.0, 0.0, 0.0];
        assert_eq!(b.lower_bound_sq(&q, &c), 0.0);
    }

    #[test]
    fn ellipsoid_bound_tighter_than_spherical_on_anisotropic_data() {
        // Cell stretched along x (semi=3), narrow on y (orth radius 0.1).
        // Spherical would use max_radius = 3.
        let ell = EllipsoidBound {
            axes: vec![vec![1.0, 0.0]],
            semi_axes: vec![3.0],
            orthogonal_radius: 0.1,
        };
        let sph = SphericalBound { max_radius: 3.0 };
        // Query 2 units along y from centroid.
        let q = vec![0.0, 2.0];
        let c = vec![0.0, 0.0];
        let e = ell.lower_bound_sq(&q, &c);
        let s = sph.lower_bound_sq(&q, &c);
        assert!(
            e > s,
            "ellipsoid should prune harder: sph={s} ell={e}"
        );
    }
}
