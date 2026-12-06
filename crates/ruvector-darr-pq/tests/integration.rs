use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use ruvector_darr_pq::darr;
use ruvector_darr_pq::ivf::IvfIndex;
use ruvector_darr_pq::pq::PqCodebook;
use ruvector_darr_pq::search::{AdcCore, BaselineAdc, DarrAdc, NormAugmentedAdc, SearchBackend};
use ruvector_darr_pq::sqr_l2;

fn build_fixture(
    dim: usize,
    n: usize,
    n_coarse: usize,
    m_pq: usize,
    seed: u64,
) -> (Vec<f32>, IvfIndex, PqCodebook, ruvector_darr_pq::pq::PqCodes, Vec<f32>) {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    // Anisotropic clustered data (large variance along axis 0 of each blob).
    let mut vectors = vec![0.0f32; n * dim];
    let n_blobs = 10;
    let mut centers = vec![0.0f32; n_blobs * dim];
    for v in centers.iter_mut() {
        *v = (rng.gen::<f32>() - 0.5) * 10.0;
    }
    for i in 0..n {
        let b = rng.gen_range(0..n_blobs);
        let t = rng.gen::<f32>() * 3.0 - 1.5;
        for j in 0..dim {
            let noise = (rng.gen::<f32>() - 0.5) * 0.3;
            vectors[i * dim + j] =
                centers[b * dim + j] + (if j == 0 { t } else { 0.0 }) + noise;
        }
    }
    let (ivf, residuals) = IvfIndex::train_and_assign(&vectors, dim, n_coarse, 10, seed);
    let pq = PqCodebook::train(&residuals, dim, m_pq, 8, seed ^ 1);
    let codes = pq.encode(&residuals);
    (vectors, ivf, pq, codes, residuals)
}

#[test]
fn baseline_returns_self_for_training_vectors() {
    let dim = 32;
    let n = 1000;
    let (vectors, ivf, pq, codes, _) = build_fixture(dim, n, 8, 4, 100);
    let backend = BaselineAdc {
        core: AdcCore {
            ivf: &ivf,
            pq: &pq,
            codes: &codes,
        },
    };
    let mut found = 0;
    for i in 0..50 {
        let q = &vectors[i * dim..(i + 1) * dim];
        let hits = backend.search(q, 10, 8);
        if hits.iter().any(|h| h.id as usize == i) {
            found += 1;
        }
    }
    assert!(found >= 40, "baseline recall of self too low: {found}/50");
}

#[test]
fn darr_matches_or_beats_baseline_recall() {
    let dim = 32;
    let n = 3000;
    let (vectors, ivf, pq, codes, residuals) = build_fixture(dim, n, 16, 4, 200);
    let (darr_p, _) = darr::build(&residuals, dim, &ivf.postings, 8, 201);
    let base = BaselineAdc {
        core: AdcCore {
            ivf: &ivf,
            pq: &pq,
            codes: &codes,
        },
    };
    let dar = DarrAdc {
        core: AdcCore {
            ivf: &ivf,
            pq: &pq,
            codes: &codes,
        },
        darr: &darr_p,
    };
    // Ground truth: brute force top-10 for 100 queries drawn from the dataset.
    let nq = 100;
    let mut b_hits = 0usize;
    let mut d_hits = 0usize;
    let mut tot = 0usize;
    let mut rng = ChaCha8Rng::seed_from_u64(202);
    for _ in 0..nq {
        let qi = rng.gen_range(0..n);
        let q = &vectors[qi * dim..(qi + 1) * dim];
        let mut all: Vec<(f32, u32)> = (0..n)
            .map(|i| {
                (
                    sqr_l2(q, &vectors[i * dim..(i + 1) * dim]),
                    i as u32,
                )
            })
            .collect();
        all.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
        let gt: std::collections::HashSet<u32> = all.iter().take(10).map(|p| p.1).collect();
        let b_set: std::collections::HashSet<u32> =
            base.search(q, 10, 8).into_iter().map(|r| r.id).collect();
        let d_set: std::collections::HashSet<u32> =
            dar.search(q, 10, 8).into_iter().map(|r| r.id).collect();
        b_hits += gt.iter().filter(|g| b_set.contains(g)).count();
        d_hits += gt.iter().filter(|g| d_set.contains(g)).count();
        tot += 10;
    }
    let b_r = b_hits as f64 / tot as f64;
    let d_r = d_hits as f64 / tot as f64;
    eprintln!("baseline recall@10 = {b_r:.4}, darr recall@10 = {d_r:.4}");
    // DARR should not be worse than baseline by more than 1 pp of noise (and
    // we expect improvement on anisotropic data).
    assert!(d_r + 0.01 >= b_r, "DARR recall regressed: {d_r} < {b_r}");
}

#[test]
fn darr_posting_projections_are_quantized_round_trip_close() {
    let dim = 16;
    let n = 400;
    let (_, ivf, _, _, residuals) = build_fixture(dim, n, 4, 4, 300);
    let (darr_p, _) = darr::build(&residuals, dim, &ivf.postings, 8, 301);
    for (pid, p) in darr_p.iter().enumerate() {
        let posting = &ivf.postings[pid];
        if posting.ids.is_empty() {
            continue;
        }
        let mut max_err = 0.0f32;
        for (i_in_p, &id) in posting.ids.iter().enumerate() {
            let r = &residuals[id as usize * dim..(id as usize + 1) * dim];
            let true_proj: f32 = r.iter().zip(&p.v).map(|(a, b)| a * b).sum();
            let deq = p.deq(i_in_p);
            let err = (true_proj - deq).abs();
            if err > max_err {
                max_err = err;
            }
        }
        let span = (p.pmax - p.pmin).max(1e-12);
        // 8-bit quantization => worst abs err <= span/255 + rounding.
        assert!(
            max_err <= span / 255.0 * 2.0 + 1e-5,
            "posting {pid}: quant err {max_err} vs span {span}"
        );
    }
}
