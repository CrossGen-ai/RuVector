use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use ruvector_fp8_e4m3::{
    f32_to_fp8_e4m3, fp8_e4m3_to_f32, recall_at_k, topk_by_dot, F32Flat, Fp8E4m3, Sq8,
    VectorQuantizer, E4M3_MAX,
};

#[test]
fn canonical_e4m3_values() {
    // +0
    assert_eq!(f32_to_fp8_e4m3(0.0), 0x00);
    // -0 maps to the signed zero byte 0x80 on encode; decode canonicalises to +0.
    assert_eq!(f32_to_fp8_e4m3(-0.0), 0x80);
    assert_eq!(fp8_e4m3_to_f32(0x80), 0.0);
    // 1.0: exp=7, mant=0 → 0b0_0111_000 = 0x38
    assert_eq!(f32_to_fp8_e4m3(1.0), 0x38);
    assert_eq!(fp8_e4m3_to_f32(0x38), 1.0);
    // -1.0
    assert_eq!(f32_to_fp8_e4m3(-1.0), 0xB8);
    // 448.0 saturation code 0x7E
    assert!((fp8_e4m3_to_f32(0x7E) - 448.0).abs() < 1e-3);
    assert_eq!(f32_to_fp8_e4m3(1000.0), 0x7E); // saturates
    assert_eq!(f32_to_fp8_e4m3(-1000.0), 0xFE);
    // NaN-safe
    assert_eq!(f32_to_fp8_e4m3(f32::NAN), 0x7F);
    assert!(fp8_e4m3_to_f32(0x7F).is_nan());
}

#[test]
fn roundtrip_small_values() {
    // Values in [-E4M3_MAX, E4M3_MAX] should round-trip with relative error
    // bounded by the format's precision (~2^-3 of the bucket).
    for v in [0.5f32, 1.0, 2.0, 7.0, 0.25, -0.125, 32.0, -256.0, 0.015625] {
        let b = f32_to_fp8_e4m3(v);
        let r = fp8_e4m3_to_f32(b);
        // Relative error ≤ 1/8 = 12.5% (mantissa 3 bits).
        let rel = (r - v).abs() / v.abs().max(1e-9);
        assert!(rel <= 0.13, "v={v} r={r} byte=0x{b:02X}");
    }
}

#[test]
fn never_encodes_nan_from_finite_input() {
    // Scan a grid of finite inputs; none should encode to the reserved NaN byte.
    let mut rng = StdRng::seed_from_u64(1);
    for _ in 0..10_000 {
        let x: f32 = rng.gen_range(-E4M3_MAX..E4M3_MAX);
        let b = f32_to_fp8_e4m3(x);
        // The only NaN pattern in E4M3 is 0x7F / 0xFF.
        assert!(b != 0x7F && b != 0xFF, "x={x} produced NaN byte 0x{b:02X}");
    }
}

#[test]
fn backends_agree_within_tolerance() {
    // On moderate-dimensional random unit vectors, FP8 recall@10 should be
    // substantially above zero, and both quantizers should roughly track f32.
    let mut rng = StdRng::seed_from_u64(42);
    const N: usize = 2_000;
    const D: usize = 128;
    const NQ: usize = 50;
    const K: usize = 10;

    let mut data = Vec::with_capacity(N * D);
    for _ in 0..N {
        let mut v: Vec<f32> = (0..D).map(|_| rng.gen_range(-1.0..1.0)).collect();
        let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-20);
        for x in &mut v {
            *x /= norm;
        }
        data.extend(v);
    }
    let mut queries = Vec::with_capacity(NQ * D);
    for _ in 0..NQ {
        let mut v: Vec<f32> = (0..D).map(|_| rng.gen_range(-1.0..1.0)).collect();
        let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-20);
        for x in &mut v {
            *x /= norm;
        }
        queries.extend(v);
    }

    let mut f32b = F32Flat::new();
    f32b.encode(&data, D);
    let mut sq8 = Sq8::new();
    sq8.encode(&data, D);
    let mut fp8 = Fp8E4m3::new();
    fp8.encode(&data, D);

    let mut gt = Vec::new();
    for qi in 0..NQ {
        let q = &queries[qi * D..(qi + 1) * D];
        let scores: Vec<f32> = (0..N).map(|i| f32b.dot(q, i)).collect();
        gt.push(topk_by_dot(&scores, K));
    }
    let mean_recall = |q: &dyn VectorQuantizer| -> f32 {
        let mut s = 0f32;
        for qi in 0..NQ {
            let qry = &queries[qi * D..(qi + 1) * D];
            let scores: Vec<f32> = (0..N).map(|i| q.dot(qry, i)).collect();
            let topk = topk_by_dot(&scores, K);
            s += recall_at_k(&topk, &gt[qi]);
        }
        s / NQ as f32
    };
    let r_sq8 = mean_recall(&sq8);
    let r_fp8 = mean_recall(&fp8);
    assert!(r_sq8 > 0.7, "sq8 recall too low: {r_sq8}");
    assert!(r_fp8 > 0.7, "fp8 recall too low: {r_fp8}");
}
