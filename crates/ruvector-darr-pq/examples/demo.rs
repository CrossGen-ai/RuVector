//! Minimal end-to-end demo: build a small index, run a query, print top-k.
//!
//!   cargo run --release -p ruvector-darr-pq --example demo

use ruvector_darr_pq::darr;
use ruvector_darr_pq::ivf::IvfIndex;
use ruvector_darr_pq::pq::PqCodebook;
use ruvector_darr_pq::search::{AdcCore, DarrAdc, SearchBackend};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;

fn main() {
    let dim = 32;
    let n = 2000;
    let n_coarse = 8;
    let m_pq = 4;
    let mut rng = ChaCha8Rng::seed_from_u64(42);

    let mut vectors = vec![0.0f32; n * dim];
    for x in vectors.iter_mut() {
        *x = rng.gen::<f32>() - 0.5;
    }

    let (ivf, residuals) = IvfIndex::train_and_assign(&vectors, dim, n_coarse, 8, 42);
    let pq = PqCodebook::train(&residuals, dim, m_pq, 8, 43);
    let codes = pq.encode(&residuals);
    let (darr_postings, _) = darr::build(&residuals, dim, &ivf.postings, 8, 44);

    let backend = DarrAdc {
        core: AdcCore {
            ivf: &ivf,
            pq: &pq,
            codes: &codes,
        },
        darr: &darr_postings,
    };

    let q = &vectors[0..dim];
    let hits = backend.search(q, 5, 4);
    println!("top-5 hits for query=vector[0]:");
    for h in hits {
        println!("  id={:>4}  dist={:.4}", h.id, h.dist);
    }
    assert!(hits_contains_self(&backend, q), "self should appear in top-5");
    println!("demo OK");
}

fn hits_contains_self(backend: &DarrAdc, q: &[f32]) -> bool {
    backend.search(q, 5, 4).iter().any(|h| h.id == 0)
}
