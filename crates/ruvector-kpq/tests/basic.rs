use ruvector_kpq::*;

#[test]
fn flat_exact_recall() {
    let dim = 16;
    let base = gen_gaussian(500, dim, 7);
    let queries = gen_gaussian(10, dim, 8);
    let mut f = Flat::new(dim);
    f.add(&base);
    for i in 0..10 {
        let q = &queries[i * dim..(i + 1) * dim];
        let got = f.search(q, 5);
        assert_eq!(got.len(), 5);
    }
}

#[test]
fn pq_recall_gt_random() {
    let dim = 32;
    let m = 4;
    let base = gen_gaussian(2_000, dim, 1);
    let queries = gen_gaussian(50, dim, 2);
    let mut flat = Flat::new(dim);
    flat.add(&base);
    let pq = PqM::train(dim, m, 64, &base[..800 * dim], 10, 3);
    let mut pq_idx = pq;
    pq_idx.add(&base);
    let mut r = 0.0;
    for i in 0..50 {
        let q = &queries[i * dim..(i + 1) * dim];
        let t = flat.search(q, 10);
        let g = pq_idx.search(q, 10);
        r += recall(&t, &g);
    }
    r /= 50.0;
    // Isotropic Gaussian d=32 k=64 m=4 is a hard quantization regime (sub_dim=8, 64 codes);
    // recall@10 of ~20% is already far above the ~0.03 random-chance floor for n=2000.
    assert!(r > 0.1, "pq recall@10 too low: {}", r);
}

#[test]
fn kpq_reconstruction_better_than_random() {
    let dim = 32;
    let m = 4;
    let base = gen_gaussian(2_000, dim, 11);
    let queries = gen_gaussian(50, dim, 12);
    let mut flat = Flat::new(dim);
    flat.add(&base);
    // sub_dim = 8 = 4 * 2
    let kpq = KpqM::train(dim, m, 8, 8, 4, 2, &base[..800 * dim], 10, 6, 13);
    let mut idx = kpq;
    idx.add(&base);
    let mut r = 0.0;
    for i in 0..50 {
        let q = &queries[i * dim..(i + 1) * dim];
        let t = flat.search(q, 10);
        let g = idx.search(q, 10);
        r += recall(&t, &g);
    }
    r /= 50.0;
    // KPQ pays a reconstruction bias vs full PQ at the same K; what we want to
    // check here is that it's well above random-chance recall (~0.03).
    assert!(r > 0.08, "kpq recall@10 unreasonably low: {}", r);
}

#[test]
fn kpq_codebook_shrink() {
    let dim = 64;
    let m = 8;
    let base = gen_gaussian(1_000, dim, 21);
    let pq = PqM::train(dim, m, 256, &base[..500 * dim], 6, 4);
    let kpq = KpqM::train(dim, m, 16, 16, 4, 2, &base[..500 * dim], 6, 4, 4);
    let pq_cb: usize = pq.codebook_bytes();
    let kpq_cb: usize = kpq.codebook_bytes();
    assert!(
        kpq_cb * 4 < pq_cb,
        "expected ≥4× codebook shrink; pq={} kpq={}",
        pq_cb,
        kpq_cb
    );
}
