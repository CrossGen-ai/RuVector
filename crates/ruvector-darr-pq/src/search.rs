//! Three swappable search backends over identical PQ codes:
//!
//! * [`BaselineAdc`]      -- plain IVF-PQ-ADC.
//! * [`NormAugmentedAdc`] -- ADC + per-vector (||r||^2 - ||pq(r)||^2) correction.
//! * [`DarrAdc`]          -- ADC + per-vector dominant-axis exact-projection correction.
//!
//! All three share the SAME PQ codebook and the SAME coarse index; only the
//! shortlist rerank formula changes.  That keeps the comparison honest.

use crate::darr::{DarrPosting, NormPosting};
use crate::ivf::IvfIndex;
use crate::pq::{PqCodebook, PqCodes};

/// A single search hit: global vector id + corrected distance score.
#[derive(Clone, Debug)]
pub struct SearchResult {
    pub id: u32,
    pub dist: f32,
}

pub trait SearchBackend {
    fn search(&self, q: &[f32], k: usize, nprobe: usize) -> Vec<SearchResult>;
    /// Extra bytes per vector beyond the raw PQ codes.
    fn overhead_bytes_per_vec(&self) -> usize;
    fn name(&self) -> &'static str;
}

/// Shared between all three backends.
pub struct AdcCore<'a> {
    pub ivf: &'a IvfIndex,
    pub pq: &'a PqCodebook,
    pub codes: &'a PqCodes,
}

impl<'a> AdcCore<'a> {
    #[inline]
    fn code_of(&self, global_id: u32) -> &[u8] {
        let m = self.codes.m;
        let o = global_id as usize * m;
        &self.codes.codes[o..o + m]
    }
}

pub struct BaselineAdc<'a> {
    pub core: AdcCore<'a>,
}

impl<'a> SearchBackend for BaselineAdc<'a> {
    fn search(&self, q: &[f32], k: usize, nprobe: usize) -> Vec<SearchResult> {
        let probes = self.core.ivf.probe(q, nprobe);
        let mut heap: Vec<SearchResult> = Vec::new();
        for (pid, _) in probes {
            let q_resid = self.core.ivf.residual(q, pid);
            let lut = self.core.pq.build_lut(&q_resid);
            let posting = &self.core.ivf.postings[pid as usize];
            for &gid in &posting.ids {
                let code = self.core.code_of(gid);
                let d = lut.distance(code);
                push_topk(&mut heap, SearchResult { id: gid, dist: d }, k);
            }
        }
        heap.sort_by(|a, b| a.dist.partial_cmp(&b.dist).unwrap());
        heap
    }
    fn overhead_bytes_per_vec(&self) -> usize {
        0
    }
    fn name(&self) -> &'static str {
        "baseline-adc"
    }
}

pub struct NormAugmentedAdc<'a> {
    pub core: AdcCore<'a>,
    pub norms: &'a [NormPosting],
    /// Blend weight applied to (||r||^2 - ||pq(r)||^2).
    pub alpha: f32,
    /// Precomputed ||pq_centroid||^2 per (sub, code), shape m*256.
    pub centroid_sqnorms: Vec<f32>,
}

impl<'a> NormAugmentedAdc<'a> {
    pub fn build(core: AdcCore<'a>, norms: &'a [NormPosting], alpha: f32) -> Self {
        let m = core.pq.m;
        let sd = core.pq.sub_dim;
        let mut sq = vec![0.0f32; m * 256];
        for sub in 0..m {
            for c in 0..256 {
                let cs = sub * 256 * sd + c * sd;
                let mut s = 0.0f32;
                for j in 0..sd {
                    s += core.pq.centroids[cs + j] * core.pq.centroids[cs + j];
                }
                sq[sub * 256 + c] = s;
            }
        }
        Self {
            core,
            norms,
            alpha,
            centroid_sqnorms: sq,
        }
    }

    #[inline]
    fn pq_sqnorm(&self, code: &[u8]) -> f32 {
        let m = code.len();
        let mut s = 0.0f32;
        for sub in 0..m {
            s += self.centroid_sqnorms[sub * 256 + code[sub] as usize];
        }
        s
    }
}

impl<'a> SearchBackend for NormAugmentedAdc<'a> {
    fn search(&self, q: &[f32], k: usize, nprobe: usize) -> Vec<SearchResult> {
        let probes = self.core.ivf.probe(q, nprobe);
        let mut heap: Vec<SearchResult> = Vec::new();
        for (pid, _) in probes {
            let q_resid = self.core.ivf.residual(q, pid);
            let lut = self.core.pq.build_lut(&q_resid);
            let posting = &self.core.ivf.postings[pid as usize];
            let norm = &self.norms[pid as usize];
            for (i_in_p, &gid) in posting.ids.iter().enumerate() {
                let code = self.core.code_of(gid);
                let d_adc = lut.distance(code);
                let r_true = norm.deq(i_in_p);
                let r_pq = self.pq_sqnorm(code);
                let correction = self.alpha * (r_true - r_pq);
                let d = d_adc + correction;
                push_topk(&mut heap, SearchResult { id: gid, dist: d }, k);
            }
        }
        heap.sort_by(|a, b| a.dist.partial_cmp(&b.dist).unwrap());
        heap
    }
    fn overhead_bytes_per_vec(&self) -> usize {
        1
    }
    fn name(&self) -> &'static str {
        "norm-augmented-adc"
    }
}

/// DARR search: replaces the PQ-decoded projection onto v_P with the exact
/// 8-bit quantized projection stored per vector.
///
/// Derivation.  Let r = x - c_P, v = v_P (unit).  PQ decodes r_hat = pq(r).
/// Then ||q - c - r_hat||^2 is the ADC distance.  We replace the projection
/// of r_hat along v by the true projection a_x:
///   r_corrected = r_hat + (a_x - r_hat . v) v
/// and
///   d_corrected = ||(q - c - r_hat) - (a_x - r_hat . v) v||^2
///               = d_adc - 2 (a_x - r_hat_proj) (q_proj - r_hat_proj)
///                       + (a_x - r_hat_proj)^2
/// where q_proj = (q - c) . v and r_hat_proj = r_hat . v.
///
/// `proj_lut[m*256 + c]` is centroid_m[c] . v_P_m so r_hat_proj can be scanned
/// cheaply via the ordinary LUT-sum pattern.
pub struct DarrAdc<'a> {
    pub core: AdcCore<'a>,
    pub darr: &'a [DarrPosting],
}

impl<'a> SearchBackend for DarrAdc<'a> {
    fn search(&self, q: &[f32], k: usize, nprobe: usize) -> Vec<SearchResult> {
        let probes = self.core.ivf.probe(q, nprobe);
        let mut heap: Vec<SearchResult> = Vec::new();
        for (pid, _) in probes {
            let q_resid = self.core.ivf.residual(q, pid);
            let lut = self.core.pq.build_lut(&q_resid);
            let darr = &self.darr[pid as usize];
            if darr.quant.is_empty() {
                continue;
            }
            // q_proj in residual space == q_resid . v == (q - c) . v.
            let q_proj = dot_slow(&q_resid, &darr.v);
            // Precompute projection LUT (m*256) for this posting.
            let proj_lut = self.core.pq.project_centroids(&darr.v);
            let posting = &self.core.ivf.postings[pid as usize];
            for (i_in_p, &gid) in posting.ids.iter().enumerate() {
                let code = self.core.code_of(gid);
                let d_adc = lut.distance(code);
                // r_hat . v via proj_lut
                let mut r_hat_proj = 0.0f32;
                for sub in 0..self.core.pq.m {
                    r_hat_proj += proj_lut[sub * 256 + code[sub] as usize];
                }
                let a_x = darr.deq(i_in_p);
                let delta = a_x - r_hat_proj;
                let d = d_adc - 2.0 * delta * (q_proj - r_hat_proj) + delta * delta;
                push_topk(&mut heap, SearchResult { id: gid, dist: d }, k);
            }
        }
        heap.sort_by(|a, b| a.dist.partial_cmp(&b.dist).unwrap());
        heap
    }
    fn overhead_bytes_per_vec(&self) -> usize {
        1 // one byte per vector; v_P and range are per-posting and amortized
    }
    fn name(&self) -> &'static str {
        "darr-adc"
    }
}

#[inline]
fn push_topk(heap: &mut Vec<SearchResult>, r: SearchResult, k: usize) {
    if heap.len() < k {
        heap.push(r);
        if heap.len() == k {
            heap.sort_by(|a, b| b.dist.partial_cmp(&a.dist).unwrap());
        }
    } else if r.dist < heap[0].dist {
        heap[0] = r;
        // Maintain max-heap-by-dist invariant: simple linear re-find of max.
        let mut worst = 0usize;
        for i in 1..heap.len() {
            if heap[i].dist > heap[worst].dist {
                worst = i;
            }
        }
        heap.swap(0, worst);
    }
}

#[inline]
fn dot_slow(a: &[f32], b: &[f32]) -> f32 {
    let mut s = 0.0f32;
    for i in 0..a.len() {
        s += a[i] * b[i];
    }
    s
}
