//! LOPQ-lite IVF+PQ index with swappable per-cell rotation strategies.
//!
//! Variants:
//! - `Baseline`: IVF + global-codebook PQ (no rotation).
//! - `OpqNpGlobal`: IVF + global OPQ-NP (one dimension permutation
//!    learned over all residuals, applied globally).
//! - `LopqLitePermute`: **this crate's contribution.** IVF + shared
//!    codebook + per-cell dimension permutation computed from each
//!    cell's own residual-variance profile. Cost: `K * D` bytes extra.
//! - `LopqLiteJacobi`: IVF + shared codebook + per-cell orthonormal
//!    rotation learned via Jacobi eigendecomposition on each cell's
//!    residual covariance (PCA rotation). Cost: `K * D * D * 4` bytes —
//!    heavier than permute, but still ≪ per-cell codebooks of full LOPQ.

use crate::ivf::{posting_lists, IvfCoarse};
use crate::math::Rng;
use crate::pq::ProductQuantizer;

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum IndexVariant {
    Baseline,
    OpqNpGlobal,
    LopqLitePermute,
    LopqLiteJacobi,
}

#[derive(Clone)]
pub struct BuildParams {
    pub d: usize,
    pub k: usize,      // IVF cells
    pub m: usize,      // PQ subspaces
    pub ks: usize,     // centroids per subspace
    pub kmeans_iters: usize,
    pub pq_iters: usize,
    pub seed: u64,
}

#[derive(Default, Debug, Clone)]
pub struct SearchStats {
    pub probed_cells: usize,
    pub candidates_scanned: usize,
}

/// Per-cell transform: a dimension permutation OR a full rotation matrix.
#[derive(Clone)]
enum CellTransform {
    None,
    Permute(Vec<u16>),       // perm[i] = source dim for dst index i
    Rotation(Vec<f32>),      // D x D row-major; x' = R * x
}

pub struct LopqLiteIndex {
    pub variant: IndexVariant,
    pub params: BuildParams,
    pub ivf: IvfCoarse,
    pub pq: ProductQuantizer,
    cell_xforms: Vec<CellTransform>,       // len = K
    posting: Vec<Vec<u32>>,                // len = K, each is vector indices
    codes: Vec<u8>,                        // n * m byte codes, laid out by posting order
    code_row_of: Vec<u32>,                 // vector-id -> row in `codes`
    pub n: usize,
}

impl LopqLiteIndex {
    /// Train+encode. `data` is `n * d`, row-major f32.
    pub fn build(variant: IndexVariant, data: &[f32], n: usize, p: BuildParams) -> Self {
        let d = p.d;
        assert_eq!(data.len(), n * d);

        // 1. Coarse quantizer
        let ivf = IvfCoarse::train(data, n, d, p.k, p.kmeans_iters, p.seed);
        let assign = ivf.assign_all(data, n);
        let residuals = ivf.residuals(data, n, &assign);

        // 2. Determine per-cell transforms
        let mut cell_xforms: Vec<CellTransform> = Vec::with_capacity(p.k);
        for _ in 0..p.k {
            cell_xforms.push(CellTransform::None);
        }

        match variant {
            IndexVariant::Baseline => {
                // leave as None
            }
            IndexVariant::OpqNpGlobal => {
                // One global permutation learned from pooled residuals.
                let perm = variance_balanced_permutation(&residuals, n, d, p.m);
                for c in 0..p.k {
                    cell_xforms[c] = CellTransform::Permute(perm.clone());
                }
            }
            IndexVariant::LopqLitePermute => {
                // Per-cell permutation learned from that cell's residuals.
                for c in 0..p.k {
                    let idxs: Vec<usize> = (0..n).filter(|&i| assign[i] as usize == c).collect();
                    let perm = if idxs.len() >= p.m {
                        let mut cell_res = Vec::with_capacity(idxs.len() * d);
                        for &i in &idxs {
                            cell_res.extend_from_slice(&residuals[i * d..(i + 1) * d]);
                        }
                        variance_balanced_permutation(&cell_res, idxs.len(), d, p.m)
                    } else {
                        (0..d as u16).collect() // identity
                    };
                    cell_xforms[c] = CellTransform::Permute(perm);
                }
            }
            IndexVariant::LopqLiteJacobi => {
                // Per-cell PCA rotation via Jacobi eigendecomposition.
                for c in 0..p.k {
                    let idxs: Vec<usize> = (0..n).filter(|&i| assign[i] as usize == c).collect();
                    let rot = if idxs.len() >= d {
                        let mut cell_res = Vec::with_capacity(idxs.len() * d);
                        for &i in &idxs {
                            cell_res.extend_from_slice(&residuals[i * d..(i + 1) * d]);
                        }
                        let mut r = pca_rotation(&cell_res, idxs.len(), d);
                        // Variance-balance across subspaces: permute the
                        // eigenvector columns by interleaving so each of
                        // the M subspaces gets a mix of principal axes.
                        interleave_axes(&mut r, d, p.m);
                        r
                    } else {
                        identity(d)
                    };
                    cell_xforms[c] = CellTransform::Rotation(rot);
                }
            }
        }

        // 3. Apply transforms to residuals, then train one global PQ on them.
        let mut xformed = vec![0.0f32; n * d];
        for i in 0..n {
            let c = assign[i] as usize;
            apply_transform(
                &cell_xforms[c],
                &residuals[i * d..(i + 1) * d],
                &mut xformed[i * d..(i + 1) * d],
            );
        }
        let pq = ProductQuantizer::train(&xformed, n, d, p.m, p.ks, p.pq_iters, p.seed ^ 0xBEEF);

        // 4. Encode and lay out codes by posting
        let posting = posting_lists(&assign, p.k);
        let mut codes = vec![0u8; n * p.m];
        let mut code_row_of = vec![0u32; n];
        let mut cursor = 0usize;
        for c in 0..p.k {
            for &vid in &posting[c] {
                let v = vid as usize;
                let mut row = vec![0u8; p.m];
                pq.encode(&xformed[v * d..(v + 1) * d], &mut row);
                codes[cursor * p.m..(cursor + 1) * p.m].copy_from_slice(&row);
                code_row_of[v] = cursor as u32;
                cursor += 1;
            }
        }

        Self {
            variant,
            params: p,
            ivf,
            pq,
            cell_xforms,
            posting,
            codes,
            code_row_of,
            n,
        }
    }

    /// IVF+ADC search. Returns (vector_id, estimated_distance) pairs sorted asc.
    pub fn search(
        &self,
        query: &[f32],
        k_result: usize,
        nprobe: usize,
    ) -> (Vec<(u32, f32)>, SearchStats) {
        let d = self.params.d;
        let m = self.params.m;
        let cells = self.ivf.probe(query, nprobe);
        let mut stats = SearchStats {
            probed_cells: cells.len(),
            candidates_scanned: 0,
        };

        // For each probed cell: compute residual q' = T_c (q - c_c), then
        // build the PQ LUT in that cell's transformed space.
        let mut heap: Vec<(u32, f32)> = Vec::new();
        for (cell_id, _) in cells {
            let cell_id = cell_id as usize;
            let mut q_res = vec![0.0f32; d];
            for j in 0..d {
                q_res[j] = query[j] - self.ivf.centroids[cell_id * d + j];
            }
            let mut q_x = vec![0.0f32; d];
            apply_transform(&self.cell_xforms[cell_id], &q_res, &mut q_x);
            let lut = self.pq.adc_lut(&q_x);
            for &vid in &self.posting[cell_id] {
                let row = self.code_row_of[vid as usize] as usize;
                let code = &self.codes[row * m..(row + 1) * m];
                let dist = self.pq.adc_distance(&lut, code);
                heap.push((vid, dist));
                stats.candidates_scanned += 1;
            }
        }
        heap.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap());
        heap.truncate(k_result);
        (heap, stats)
    }

    /// Total bytes for all per-cell transforms and the IVF+PQ structure.
    pub fn memory_bytes(&self) -> usize {
        let mut t = 0usize;
        for x in &self.cell_xforms {
            match x {
                CellTransform::None => {}
                CellTransform::Permute(p) => t += p.len() * 2,
                CellTransform::Rotation(r) => t += r.len() * 4,
            }
        }
        t + self.ivf.memory_bytes() + self.pq.codebook_bytes() + self.codes.len()
    }

    /// Breakdown: (ivf, pq_codebook, per_cell_xform, codes).
    pub fn memory_breakdown(&self) -> (usize, usize, usize, usize) {
        let mut t = 0usize;
        for x in &self.cell_xforms {
            match x {
                CellTransform::None => {}
                CellTransform::Permute(p) => t += p.len() * 2,
                CellTransform::Rotation(r) => t += r.len() * 4,
            }
        }
        (self.ivf.memory_bytes(), self.pq.codebook_bytes(), t, self.codes.len())
    }
}

fn apply_transform(t: &CellTransform, x: &[f32], out: &mut [f32]) {
    let d = x.len();
    match t {
        CellTransform::None => out.copy_from_slice(x),
        CellTransform::Permute(perm) => {
            for i in 0..d {
                out[i] = x[perm[i] as usize];
            }
        }
        CellTransform::Rotation(r) => {
            // out = R * x (row-major, D x D)
            for i in 0..d {
                let mut s = 0.0f32;
                for j in 0..d {
                    s += r[i * d + j] * x[j];
                }
                out[i] = s;
            }
        }
    }
}

/// Variance-balanced permutation (OPQ-NP / Ge 2013):
/// 1. Compute variance of each dim.
/// 2. Sort dims by variance descending.
/// 3. Interleave into M subspaces round-robin so each subspace gets
///    a balanced mix of high/low variance dims.
fn variance_balanced_permutation(data: &[f32], n: usize, d: usize, m: usize) -> Vec<u16> {
    let mut mean = vec![0.0f32; d];
    for i in 0..n {
        for j in 0..d {
            mean[j] += data[i * d + j];
        }
    }
    for j in 0..d {
        mean[j] /= n as f32;
    }
    let mut var = vec![0.0f32; d];
    for i in 0..n {
        for j in 0..d {
            let e = data[i * d + j] - mean[j];
            var[j] += e * e;
        }
    }
    // Sort dims by variance descending.
    let mut order: Vec<usize> = (0..d).collect();
    order.sort_by(|&a, &b| var[b].partial_cmp(&var[a]).unwrap());

    // Interleave into M subspaces: position (sub * ds + slot).
    let ds = d / m;
    let mut perm = vec![0u16; d];
    // Snake pattern: fill subspace[s][0], then subspace[s][1], ... with the
    // sorted dims, but alternating direction every round so the top-k vars
    // don't all pile in the same subspace.
    let mut ptr = 0usize;
    for slot in 0..ds {
        if slot % 2 == 0 {
            for s in 0..m {
                perm[s * ds + slot] = order[ptr] as u16;
                ptr += 1;
            }
        } else {
            for s in (0..m).rev() {
                perm[s * ds + slot] = order[ptr] as u16;
                ptr += 1;
            }
        }
    }
    perm
}

fn identity(d: usize) -> Vec<f32> {
    let mut r = vec![0.0f32; d * d];
    for i in 0..d {
        r[i * d + i] = 1.0;
    }
    r
}

/// Rotate the rows of R so that eigenvectors are interleaved across the M
/// subspaces (variance balancing in the rotated space).
fn interleave_axes(r: &mut [f32], d: usize, m: usize) {
    // Rows of `r` are the principal axes, sorted by eigenvalue desc.
    // We rebuild `r` so that row (s * ds + slot) = original row (slot * m + s)
    // for a snake order; this spreads high-variance directions across subspaces.
    let ds = d / m;
    let order: Vec<usize> = (0..d).collect();
    let mut ptr = 0usize;
    let mut dst = vec![0usize; d];
    for slot in 0..ds {
        if slot % 2 == 0 {
            for s in 0..m {
                dst[s * ds + slot] = order[ptr];
                ptr += 1;
            }
        } else {
            for s in (0..m).rev() {
                dst[s * ds + slot] = order[ptr];
                ptr += 1;
            }
        }
    }
    let orig = r.to_vec();
    for new_row in 0..d {
        let src = dst[new_row];
        r[new_row * d..(new_row + 1) * d].copy_from_slice(&orig[src * d..(src + 1) * d]);
    }
}

/// Compute a PCA rotation (rows = principal axes) using Jacobi
/// eigendecomposition on the sample covariance of `data` (centered).
pub fn pca_rotation(data: &[f32], n: usize, d: usize) -> Vec<f32> {
    // Center
    let mut mean = vec![0.0f32; d];
    for i in 0..n {
        for j in 0..d {
            mean[j] += data[i * d + j];
        }
    }
    for j in 0..d {
        mean[j] /= n as f32;
    }
    // Sample covariance
    let mut cov = vec![0.0f32; d * d];
    for i in 0..n {
        for p in 0..d {
            let xp = data[i * d + p] - mean[p];
            for q in 0..d {
                cov[p * d + q] += xp * (data[i * d + q] - mean[q]);
            }
        }
    }
    let scale = 1.0 / (n as f32 - 1.0).max(1.0);
    for v in &mut cov {
        *v *= scale;
    }
    // Jacobi eigen
    let mut v = identity(d);
    let max_sweeps = 30;
    for _ in 0..max_sweeps {
        let mut off = 0.0f32;
        for p in 0..d - 1 {
            for q in p + 1..d {
                off += cov[p * d + q].abs();
            }
        }
        if off < 1e-6 {
            break;
        }
        for p in 0..d - 1 {
            for q in p + 1..d {
                let apq = cov[p * d + q];
                if apq.abs() < 1e-9 {
                    continue;
                }
                let app = cov[p * d + p];
                let aqq = cov[q * d + q];
                let theta = (aqq - app) / (2.0 * apq);
                let t = if theta.abs() > 1e8 {
                    1.0 / (2.0 * theta)
                } else {
                    let sign = if theta >= 0.0 { 1.0 } else { -1.0 };
                    sign / (theta.abs() + (theta * theta + 1.0).sqrt())
                };
                let c = 1.0 / (t * t + 1.0).sqrt();
                let s = t * c;
                cov[p * d + p] = app - t * apq;
                cov[q * d + q] = aqq + t * apq;
                cov[p * d + q] = 0.0;
                cov[q * d + p] = 0.0;
                for i in 0..d {
                    if i != p && i != q {
                        let aip = cov[i * d + p];
                        let aiq = cov[i * d + q];
                        cov[i * d + p] = c * aip - s * aiq;
                        cov[p * d + i] = cov[i * d + p];
                        cov[i * d + q] = s * aip + c * aiq;
                        cov[q * d + i] = cov[i * d + q];
                    }
                }
                for i in 0..d {
                    let vip = v[i * d + p];
                    let viq = v[i * d + q];
                    v[i * d + p] = c * vip - s * viq;
                    v[i * d + q] = s * vip + c * viq;
                }
            }
        }
    }
    // Rows of returned matrix = eigenvectors, sorted by eigenvalue desc.
    let mut eig: Vec<(f32, usize)> = (0..d).map(|i| (cov[i * d + i], i)).collect();
    eig.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
    let mut rot = vec![0.0f32; d * d];
    for (new_row, (_, col)) in eig.iter().enumerate() {
        for i in 0..d {
            // eigenvector column `col` of v becomes row `new_row` of rot.
            rot[new_row * d + i] = v[i * d + *col];
        }
    }
    rot
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::Rng;

    fn synthetic_data(n: usize, d: usize, seed: u64) -> Vec<f32> {
        // Cluster-y data: 8 clusters with anisotropic variance
        let mut rng = Rng::new(seed);
        let n_clusters = 8;
        let centers: Vec<Vec<f32>> = (0..n_clusters)
            .map(|_| (0..d).map(|_| rng.gauss() * 5.0).collect())
            .collect();
        // Per-cluster per-dim scale
        let scales: Vec<Vec<f32>> = (0..n_clusters)
            .map(|_| (0..d).map(|_| 0.3 + rng.next_f32() * 1.7).collect())
            .collect();
        let mut data = vec![0.0f32; n * d];
        for i in 0..n {
            let c = rng.range(n_clusters);
            for j in 0..d {
                data[i * d + j] = centers[c][j] + scales[c][j] * rng.gauss();
            }
        }
        data
    }

    fn brute_topk(data: &[f32], n: usize, d: usize, q: &[f32], k: usize) -> Vec<u32> {
        let mut dists: Vec<(u32, f32)> = (0..n as u32)
            .map(|i| {
                let mut s = 0.0f32;
                for j in 0..d {
                    let e = data[i as usize * d + j] - q[j];
                    s += e * e;
                }
                (i, s)
            })
            .collect();
        dists.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap());
        dists.iter().take(k).map(|p| p.0).collect()
    }

    fn recall_at_k(gold: &[u32], got: &[(u32, f32)], k: usize) -> f32 {
        let set: std::collections::HashSet<u32> = gold.iter().copied().take(k).collect();
        let hits = got.iter().take(k).filter(|p| set.contains(&p.0)).count();
        hits as f32 / k as f32
    }

    #[test]
    fn index_builds_and_recall_is_better_than_random() {
        let d = 32;
        let n = 2000;
        let data = synthetic_data(n, d, 7);
        let p = BuildParams {
            d,
            k: 16,
            m: 8,
            ks: 32,
            kmeans_iters: 8,
            pq_iters: 6,
            seed: 11,
        };
        let idx = LopqLiteIndex::build(IndexVariant::Baseline, &data, n, p.clone());
        let mut rng = Rng::new(99);
        let mut recall = 0.0f32;
        let queries = 20;
        for _ in 0..queries {
            let qi = rng.range(n);
            let q: Vec<f32> = (0..d).map(|j| data[qi * d + j] + 0.2 * rng.gauss()).collect();
            let gold = brute_topk(&data, n, d, &q, 10);
            let (res, _) = idx.search(&q, 10, 4);
            recall += recall_at_k(&gold, &res, 10);
        }
        recall /= queries as f32;
        assert!(recall > 0.2, "recall@10 should beat 0.2 random baseline, got {}", recall);
    }

    #[test]
    fn lopq_lite_permute_recall_not_worse_than_baseline() {
        let d = 32;
        let n = 2500;
        let data = synthetic_data(n, d, 21);
        let p = BuildParams {
            d,
            k: 16,
            m: 8,
            ks: 64,
            kmeans_iters: 10,
            pq_iters: 8,
            seed: 13,
        };
        let base = LopqLiteIndex::build(IndexVariant::Baseline, &data, n, p.clone());
        let lite = LopqLiteIndex::build(IndexVariant::LopqLitePermute, &data, n, p.clone());
        let mut rng = Rng::new(199);
        let queries = 30;
        let (mut rb, mut rl) = (0.0f32, 0.0f32);
        for _ in 0..queries {
            let qi = rng.range(n);
            let q: Vec<f32> = (0..d).map(|j| data[qi * d + j] + 0.15 * rng.gauss()).collect();
            let gold = brute_topk(&data, n, d, &q, 10);
            let (resb, _) = base.search(&q, 10, 4);
            let (resl, _) = lite.search(&q, 10, 4);
            rb += recall_at_k(&gold, &resb, 10);
            rl += recall_at_k(&gold, &resl, 10);
        }
        rb /= queries as f32;
        rl /= queries as f32;
        // Permute should at least tie baseline on cluster-y data.
        assert!(rl + 0.03 >= rb, "lopq-permute regressed: baseline={} lopq={}", rb, rl);
    }
}
