//! Kronecker Product Quantization (KPQ) for ANN vector search.
//!
//! Standard Product Quantization factors a vector into M subspaces and learns a
//! codebook of K centroids per subspace. Storage per subspace is `K * (D/M)`
//! floats and the ADC LUT costs `K` floats per query per subspace.
//!
//! KPQ replaces the K × d_m centroid matrix of one subspace with a *Kronecker
//! product* of two tiny codebooks A ∈ R^(K1 × d1) and B ∈ R^(K2 × d2) with
//! K = K1·K2 and d_m = d1·d2. Every centroid is:
//!
//!   c_{(i,j)} = vec( a_i ⊗ b_j )                  (treat as a d1·d2 vector)
//!
//! Storage drops from K·d_m to K1·d1 + K2·d2 floats — e.g. 256·16 = 4096 →
//! 16·4 + 16·4 = 128, a 32× shrink on the centroid table. Asymmetric distance
//! computation (ADC) decomposes exactly:
//!
//!   ||q - c_{(i,j)}||² = ||q||² - 2 q·(a_i ⊗ b_j) + ||a_i||²·||b_j||²
//!
//! so the LUT factors into two small tables of size K1 and K2 instead of one of
//! size K.
//!
//! Three backends are provided behind a common trait:
//!   * `Flat`  — f32 baseline (recall truth).
//!   * `PqM`   — classic PQ with full K-centroid codebook per subspace.
//!   * `KpqM`  — Kronecker product quantization with (K1, K2) factorisation.
//!
//! See `docs/research/nightly/2026-12-02-kronecker-product-quantization/README.md`.

use rand::Rng;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

/// Swappable vector-quantization backend.
pub trait VectorQuantizer: Sync {
    fn name(&self) -> &'static str;
    fn bytes_per_vector(&self) -> usize;
    fn codebook_bytes(&self) -> usize;
    /// Encode `vectors[i*dim..(i+1)*dim]` into the backend's internal storage.
    fn add(&mut self, vectors: &[f32]);
    /// Return indices of the top-`k` nearest vectors by L2 distance to `query`.
    fn search(&self, query: &[f32], k: usize) -> Vec<u32>;
    fn len(&self) -> usize;
    fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

// =====================================================================
// Flat f32 baseline — the recall truth.
// =====================================================================

pub struct Flat {
    dim: usize,
    data: Vec<f32>,
}

impl Flat {
    pub fn new(dim: usize) -> Self {
        Self { dim, data: Vec::new() }
    }
}

impl VectorQuantizer for Flat {
    fn name(&self) -> &'static str {
        "flat-f32"
    }
    fn bytes_per_vector(&self) -> usize {
        self.dim * 4
    }
    fn codebook_bytes(&self) -> usize {
        0
    }
    fn add(&mut self, vectors: &[f32]) {
        self.data.extend_from_slice(vectors);
    }
    fn search(&self, query: &[f32], k: usize) -> Vec<u32> {
        let n = self.data.len() / self.dim;
        let mut scored: Vec<(f32, u32)> = (0..n)
            .map(|i| {
                let base = i * self.dim;
                let mut s = 0.0f32;
                for d in 0..self.dim {
                    let v = query[d] - self.data[base + d];
                    s += v * v;
                }
                (s, i as u32)
            })
            .collect();
        scored.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
        scored.truncate(k);
        scored.into_iter().map(|(_, i)| i).collect()
    }
    fn len(&self) -> usize {
        self.data.len() / self.dim
    }
}

// =====================================================================
// Shared helpers.
// =====================================================================

/// k-means++ init + Lloyd iterations on a 2-D view of `data` with row length
/// `dim`. Returns a flat `k*dim` centroid buffer.
fn kmeans(data: &[f32], dim: usize, k: usize, iters: usize, rng: &mut ChaCha8Rng) -> Vec<f32> {
    let n = data.len() / dim;
    assert!(n >= k, "kmeans needs n>=k (n={}, k={})", n, k);
    // k-means++ seeding.
    let mut centroids = vec![0f32; k * dim];
    let first = rng.gen_range(0..n);
    centroids[..dim].copy_from_slice(&data[first * dim..(first + 1) * dim]);
    let mut dsq = vec![f32::INFINITY; n];
    for c in 1..k {
        let cc = &centroids[(c - 1) * dim..c * dim];
        for i in 0..n {
            let base = i * dim;
            let mut s = 0.0f32;
            for d in 0..dim {
                let v = data[base + d] - cc[d];
                s += v * v;
            }
            if s < dsq[i] {
                dsq[i] = s;
            }
        }
        let total: f32 = dsq.iter().sum();
        if total <= 0.0 {
            let pick = rng.gen_range(0..n);
            centroids[c * dim..(c + 1) * dim]
                .copy_from_slice(&data[pick * dim..(pick + 1) * dim]);
            continue;
        }
        let mut t: f32 = rng.gen::<f32>() * total;
        let mut pick = n - 1;
        for i in 0..n {
            t -= dsq[i];
            if t <= 0.0 {
                pick = i;
                break;
            }
        }
        centroids[c * dim..(c + 1) * dim]
            .copy_from_slice(&data[pick * dim..(pick + 1) * dim]);
    }

    // Lloyd iterations.
    let mut assign = vec![0u32; n];
    let mut sums = vec![0f32; k * dim];
    let mut counts = vec![0u32; k];
    for _ in 0..iters {
        // Assign.
        for i in 0..n {
            let base = i * dim;
            let mut best = 0usize;
            let mut best_d = f32::INFINITY;
            for c in 0..k {
                let cb = c * dim;
                let mut s = 0.0f32;
                for d in 0..dim {
                    let v = data[base + d] - centroids[cb + d];
                    s += v * v;
                }
                if s < best_d {
                    best_d = s;
                    best = c;
                }
            }
            assign[i] = best as u32;
        }
        // Accumulate.
        sums.iter_mut().for_each(|v| *v = 0.0);
        counts.iter_mut().for_each(|v| *v = 0);
        for i in 0..n {
            let c = assign[i] as usize;
            counts[c] += 1;
            let sb = c * dim;
            let db = i * dim;
            for d in 0..dim {
                sums[sb + d] += data[db + d];
            }
        }
        // Update.
        for c in 0..k {
            if counts[c] == 0 {
                // Re-seed empty cluster from a random sample.
                let pick = rng.gen_range(0..n);
                centroids[c * dim..(c + 1) * dim]
                    .copy_from_slice(&data[pick * dim..(pick + 1) * dim]);
            } else {
                let cb = c * dim;
                let inv = 1.0 / counts[c] as f32;
                for d in 0..dim {
                    centroids[cb + d] = sums[cb + d] * inv;
                }
            }
        }
    }
    centroids
}

fn topk_from_scores(scores: &[f32], k: usize) -> Vec<u32> {
    let mut idx: Vec<(f32, u32)> = scores
        .iter()
        .enumerate()
        .map(|(i, &s)| (s, i as u32))
        .collect();
    idx.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
    idx.truncate(k);
    idx.into_iter().map(|(_, i)| i).collect()
}

// =====================================================================
// Classic PQ-M backend (baseline comparison).
// =====================================================================

pub struct PqM {
    pub dim: usize,
    pub m: usize,          // subspaces
    pub k: usize,          // codes per subspace (<=256)
    sub_dim: usize,        // dim / m
    codebooks: Vec<Vec<f32>>, // per subspace: k * sub_dim
    codes: Vec<u8>,        // n * m
}

impl PqM {
    pub fn train(dim: usize, m: usize, k: usize, train: &[f32], iters: usize, seed: u64) -> Self {
        assert_eq!(dim % m, 0);
        assert!(k <= 256);
        let sub_dim = dim / m;
        let n = train.len() / dim;
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let mut codebooks = Vec::with_capacity(m);
        let mut sub_buf = vec![0f32; n * sub_dim];
        for sub in 0..m {
            for i in 0..n {
                let src = i * dim + sub * sub_dim;
                let dst = i * sub_dim;
                sub_buf[dst..dst + sub_dim].copy_from_slice(&train[src..src + sub_dim]);
            }
            codebooks.push(kmeans(&sub_buf, sub_dim, k, iters, &mut rng));
        }
        Self { dim, m, k, sub_dim, codebooks, codes: Vec::new() }
    }
}

impl VectorQuantizer for PqM {
    fn name(&self) -> &'static str {
        "pq-256"
    }
    fn bytes_per_vector(&self) -> usize {
        self.m
    }
    fn codebook_bytes(&self) -> usize {
        self.m * self.k * self.sub_dim * 4
    }
    fn add(&mut self, vectors: &[f32]) {
        let n = vectors.len() / self.dim;
        self.codes.reserve(n * self.m);
        for i in 0..n {
            for sub in 0..self.m {
                let src = i * self.dim + sub * self.sub_dim;
                let v = &vectors[src..src + self.sub_dim];
                let cb = &self.codebooks[sub];
                let mut best = 0u8;
                let mut best_d = f32::INFINITY;
                for c in 0..self.k {
                    let cb_off = c * self.sub_dim;
                    let mut s = 0.0f32;
                    for d in 0..self.sub_dim {
                        let x = v[d] - cb[cb_off + d];
                        s += x * x;
                    }
                    if s < best_d {
                        best_d = s;
                        best = c as u8;
                    }
                }
                self.codes.push(best);
            }
        }
    }
    fn search(&self, query: &[f32], k_topk: usize) -> Vec<u32> {
        // Build M LUTs of size k.
        let mut lut = vec![0f32; self.m * self.k];
        for sub in 0..self.m {
            let q = &query[sub * self.sub_dim..(sub + 1) * self.sub_dim];
            let cb = &self.codebooks[sub];
            let lb = sub * self.k;
            for c in 0..self.k {
                let cb_off = c * self.sub_dim;
                let mut s = 0.0f32;
                for d in 0..self.sub_dim {
                    let x = q[d] - cb[cb_off + d];
                    s += x * x;
                }
                lut[lb + c] = s;
            }
        }
        let n = self.len();
        let mut scores = vec![0f32; n];
        for i in 0..n {
            let base = i * self.m;
            let mut s = 0.0f32;
            for sub in 0..self.m {
                s += lut[sub * self.k + self.codes[base + sub] as usize];
            }
            scores[i] = s;
        }
        topk_from_scores(&scores, k_topk)
    }
    fn len(&self) -> usize {
        self.codes.len() / self.m
    }
}

// =====================================================================
// Kronecker Product Quantization (KPQ).
// =====================================================================

/// Per-subspace Kronecker factor pair. `a` has `k1 * d1` floats; `b` has
/// `k2 * d2` floats. The centroid c_{(i,j)} is the length-`d1*d2` vector
/// obtained by writing `a_i ⊗ b_j` row-major. We also cache ||a_i||² and
/// ||b_j||² to make ADC a two-term sum.
struct KFactor {
    k1: usize,
    k2: usize,
    d1: usize,
    d2: usize,
    a: Vec<f32>,
    b: Vec<f32>,
    norm_a: Vec<f32>, // ||a_i||^2, len k1
    norm_b: Vec<f32>, // ||b_j||^2, len k2
}

impl KFactor {
    fn total_codes(&self) -> usize {
        self.k1 * self.k2
    }
    fn sub_dim(&self) -> usize {
        self.d1 * self.d2
    }
    /// Materialise centroid index `c = i*k2 + j` into `out` of len d1*d2.
    fn centroid(&self, c: usize, out: &mut [f32]) {
        let i = c / self.k2;
        let j = c % self.k2;
        let a = &self.a[i * self.d1..(i + 1) * self.d1];
        let b = &self.b[j * self.d2..(j + 1) * self.d2];
        // Row-major: out[p*d2 + q] = a[p] * b[q]
        for p in 0..self.d1 {
            let ap = a[p];
            let row = p * self.d2;
            for q in 0..self.d2 {
                out[row + q] = ap * b[q];
            }
        }
    }
}

pub struct KpqM {
    pub dim: usize,
    pub m: usize,
    pub k1: usize,
    pub k2: usize,
    pub d1: usize,
    pub d2: usize,
    factors: Vec<KFactor>,
    codes: Vec<u16>, // per subspace: packed c = i*k2 + j, <= 65535
}

impl KpqM {
    /// Train by (a) running classic k-means with K=k1*k2 on each subspace, then
    /// (b) solving for the Kronecker factors A, B that best reconstruct the K
    /// centroids. The reconstruction step uses an alternating low-rank fit:
    /// for each centroid viewed as a d1×d2 matrix, we seek a_i b_j^T that
    /// approximates it; solved by SVD on the stacked matrices via power
    /// iteration (rank-1 per (i,j) pair). For a *shared-factor* KPQ (one A,
    /// one B explaining all K=k1*k2 centroids), we iterate:
    ///     fix A → solve each b_j as a least-squares average,
    ///     fix B → solve each a_i likewise.
    pub fn train(
        dim: usize,
        m: usize,
        k1: usize,
        k2: usize,
        d1: usize,
        d2: usize,
        train: &[f32],
        iters_km: usize,
        iters_fit: usize,
        seed: u64,
    ) -> Self {
        assert_eq!(dim % m, 0);
        let sub_dim = dim / m;
        assert_eq!(sub_dim, d1 * d2, "d1*d2 must equal dim/m");
        assert!(k1 * k2 <= 65535);
        let n = train.len() / dim;
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let mut factors = Vec::with_capacity(m);
        let mut sub_buf = vec![0f32; n * sub_dim];
        for sub in 0..m {
            for i in 0..n {
                let src = i * dim + sub * sub_dim;
                let dst = i * sub_dim;
                sub_buf[dst..dst + sub_dim].copy_from_slice(&train[src..src + sub_dim]);
            }
            let k = k1 * k2;
            let centroids = kmeans(&sub_buf, sub_dim, k, iters_km, &mut rng);
            // View each centroid c as a d1 x d2 matrix (row-major p*d2+q).
            // Fit shared A (k1 x d1), B (k2 x d2) so that centroid_c ≈ a_i ⊗ b_j
            // where c = i*k2 + j.
            let mut a = vec![0f32; k1 * d1];
            let mut b = vec![0f32; k2 * d2];
            // Init A rows and B rows from first centroids via truncated SVD-ish
            // rank-1 approximation (power iteration).
            for i in 0..k1 {
                for j in 0..k2 {
                    let c = i * k2 + j;
                    let cvec = &centroids[c * sub_dim..(c + 1) * sub_dim];
                    // Rank-1 power iteration on d1xd2 matrix.
                    let mut u = vec![1.0f32 / (d1 as f32).sqrt(); d1];
                    let mut v = vec![0f32; d2];
                    for _ in 0..8 {
                        // v = M^T u
                        for q in 0..d2 {
                            let mut s = 0.0f32;
                            for p in 0..d1 {
                                s += cvec[p * d2 + q] * u[p];
                            }
                            v[q] = s;
                        }
                        let nv = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-12);
                        for q in 0..d2 {
                            v[q] /= nv;
                        }
                        // u = M v
                        for p in 0..d1 {
                            let mut s = 0.0f32;
                            for q in 0..d2 {
                                s += cvec[p * d2 + q] * v[q];
                            }
                            u[p] = s;
                        }
                        let nu = u.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-12);
                        for p in 0..d1 {
                            u[p] /= nu;
                        }
                    }
                    // Absorb singular value into a_i (shared across j); keep running avg.
                    let sigma = {
                        let mut s = 0.0f32;
                        for p in 0..d1 {
                            for q in 0..d2 {
                                s += u[p] * cvec[p * d2 + q] * v[q];
                            }
                        }
                        s
                    };
                    for p in 0..d1 {
                        a[i * d1 + p] += sigma.sqrt().max(0.0) * u[p];
                    }
                    for q in 0..d2 {
                        b[j * d2 + q] += sigma.sqrt().max(0.0) * v[q];
                    }
                }
            }
            // Average: each a_i was summed over k2 j's, each b_j over k1 i's.
            for p in 0..a.len() {
                a[p] /= k2 as f32;
            }
            for q in 0..b.len() {
                b[q] /= k1 as f32;
            }

            // Alternating LS refit on the k centroid matrices.
            for _ in 0..iters_fit {
                // Fix A, solve each b_j: minimise Σ_i ||M_{ij} - a_i b_j^T||² over b_j.
                // Gradient zero gives: b_j = (Σ_i M_{ij}^T a_i) / (Σ_i ||a_i||²)
                for j in 0..k2 {
                    let mut num = vec![0f32; d2];
                    let mut den = 0f32;
                    for i in 0..k1 {
                        let ai = &a[i * d1..(i + 1) * d1];
                        let ai_sq: f32 = ai.iter().map(|x| x * x).sum();
                        den += ai_sq;
                        let c = i * k2 + j;
                        let cvec = &centroids[c * sub_dim..(c + 1) * sub_dim];
                        for q in 0..d2 {
                            let mut s = 0.0f32;
                            for p in 0..d1 {
                                s += cvec[p * d2 + q] * ai[p];
                            }
                            num[q] += s;
                        }
                    }
                    let inv = 1.0 / den.max(1e-12);
                    for q in 0..d2 {
                        b[j * d2 + q] = num[q] * inv;
                    }
                }
                // Fix B, solve each a_i: a_i = (Σ_j M_{ij} b_j) / (Σ_j ||b_j||²)
                for i in 0..k1 {
                    let mut num = vec![0f32; d1];
                    let mut den = 0f32;
                    for j in 0..k2 {
                        let bj = &b[j * d2..(j + 1) * d2];
                        let bj_sq: f32 = bj.iter().map(|x| x * x).sum();
                        den += bj_sq;
                        let c = i * k2 + j;
                        let cvec = &centroids[c * sub_dim..(c + 1) * sub_dim];
                        for p in 0..d1 {
                            let mut s = 0.0f32;
                            for q in 0..d2 {
                                s += cvec[p * d2 + q] * bj[q];
                            }
                            num[p] += s;
                        }
                    }
                    let inv = 1.0 / den.max(1e-12);
                    for p in 0..d1 {
                        a[i * d1 + p] = num[p] * inv;
                    }
                }
            }
            let norm_a: Vec<f32> = (0..k1)
                .map(|i| {
                    a[i * d1..(i + 1) * d1].iter().map(|x| x * x).sum::<f32>()
                })
                .collect();
            let norm_b: Vec<f32> = (0..k2)
                .map(|j| {
                    b[j * d2..(j + 1) * d2].iter().map(|x| x * x).sum::<f32>()
                })
                .collect();
            factors.push(KFactor { k1, k2, d1, d2, a, b, norm_a, norm_b });
        }
        Self {
            dim,
            m,
            k1,
            k2,
            d1,
            d2,
            factors,
            codes: Vec::new(),
        }
    }
}

impl VectorQuantizer for KpqM {
    fn name(&self) -> &'static str {
        "kpq"
    }
    fn bytes_per_vector(&self) -> usize {
        // On-disk the code fits in ceil(log2(K1*K2)/8) bytes; in-memory we hold
        // u16 for simplicity.
        let k = self.k1 * self.k2;
        self.m * if k <= 256 { 1 } else { 2 }
    }
    fn codebook_bytes(&self) -> usize {
        self.m * (self.k1 * self.d1 + self.k2 * self.d2) * 4
    }
    fn add(&mut self, vectors: &[f32]) {
        let n = vectors.len() / self.dim;
        let sub_dim = self.d1 * self.d2;
        self.codes.reserve(n * self.m);
        // Materialise centroids on the fly so we can pick the exact Kronecker
        // nearest. Memory cost is K*sub_dim per subspace, transient.
        let k = self.k1 * self.k2;
        let mut cent_buf = vec![0f32; k * sub_dim];
        for sub in 0..self.m {
            for c in 0..k {
                let (lo, hi) = (c * sub_dim, (c + 1) * sub_dim);
                self.factors[sub].centroid(c, &mut cent_buf[lo..hi]);
            }
            for i in 0..n {
                let src = i * self.dim + sub * sub_dim;
                let v = &vectors[src..src + sub_dim];
                let mut best = 0u16;
                let mut best_d = f32::INFINITY;
                for c in 0..k {
                    let cb_off = c * sub_dim;
                    let mut s = 0.0f32;
                    for d in 0..sub_dim {
                        let x = v[d] - cent_buf[cb_off + d];
                        s += x * x;
                    }
                    if s < best_d {
                        best_d = s;
                        best = c as u16;
                    }
                }
                // Interleave: codes laid out as [v0_sub0, v0_sub1, ..., v1_sub0, ...]
                let slot = i * self.m + sub;
                if self.codes.len() <= slot {
                    self.codes.resize(slot + 1, 0);
                }
                self.codes[slot] = best;
            }
        }
    }
    fn search(&self, query: &[f32], k_topk: usize) -> Vec<u32> {
        // For each subspace, build a *factored* LUT: (lut_a[k1], lut_b[k2]).
        // ADC score per centroid c=(i,j) is:
        //   ||q_sub||² - 2 * q_sub · (a_i ⊗ b_j) + ||a_i||²·||b_j||²
        // The cross-term is:
        //   q_sub · (a_i ⊗ b_j) = Σ_p a_i[p] * (Σ_q q_sub[p,q] * b_j[q])
        //                        = Σ_p a_i[p] * t_j[p]       where t_j[p] = (Q · b_j)[p]
        // So build t[j] = Q·b_j ∈ R^d1 for each j (K2 * d1 * d2 flops) and
        // then score c=(i,j) as a_i · t_j + ||a_i||²·||b_j||² in O(k1*k2*d1).
        let sub_dim = self.d1 * self.d2;
        let k = self.k1 * self.k2;
        let mut sub_lut = vec![0f32; self.m * k];
        for sub in 0..self.m {
            let f = &self.factors[sub];
            let q = &query[sub * sub_dim..(sub + 1) * sub_dim];
            let q_norm: f32 = q.iter().map(|x| x * x).sum();
            // Reshape q as d1 x d2 (row-major p*d2+q).
            // Compute t_j[p] = Σ_q q[p,q] * b_j[q] for each j, p.
            let mut t = vec![0f32; self.k2 * f.d1];
            for j in 0..self.k2 {
                let bj = &f.b[j * f.d2..(j + 1) * f.d2];
                for p in 0..f.d1 {
                    let mut s = 0.0f32;
                    let row = p * f.d2;
                    for qq in 0..f.d2 {
                        s += q[row + qq] * bj[qq];
                    }
                    t[j * f.d1 + p] = s;
                }
            }
            let base = sub * k;
            for i in 0..self.k1 {
                let ai = &f.a[i * f.d1..(i + 1) * f.d1];
                let na = f.norm_a[i];
                for j in 0..self.k2 {
                    let tj = &t[j * f.d1..(j + 1) * f.d1];
                    let mut dot = 0.0f32;
                    for p in 0..f.d1 {
                        dot += ai[p] * tj[p];
                    }
                    let nb = f.norm_b[j];
                    let score = q_norm - 2.0 * dot + na * nb;
                    sub_lut[base + i * self.k2 + j] = score;
                }
            }
        }
        let n = self.len();
        let mut scores = vec![0f32; n];
        for i in 0..n {
            let base = i * self.m;
            let mut s = 0.0f32;
            for sub in 0..self.m {
                s += sub_lut[sub * k + self.codes[base + sub] as usize];
            }
            scores[i] = s;
        }
        topk_from_scores(&scores, k_topk)
    }
    fn len(&self) -> usize {
        self.codes.len() / self.m
    }
}

// =====================================================================
// Synthetic data generation and recall metric (used by tests + bench).
// =====================================================================

pub fn gen_gaussian(n: usize, dim: usize, seed: u64) -> Vec<f32> {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut out = vec![0f32; n * dim];
    for x in &mut out {
        // Box–Muller.
        let u1: f32 = rng.gen::<f32>().max(1e-9);
        let u2: f32 = rng.gen::<f32>();
        *x = (-2.0 * u1.ln()).sqrt() * (2.0 * std::f32::consts::PI * u2).cos();
    }
    out
}

pub fn recall(truth: &[u32], got: &[u32]) -> f32 {
    let mut hits = 0;
    for g in got {
        if truth.contains(g) {
            hits += 1;
        }
    }
    hits as f32 / truth.len() as f32
}
