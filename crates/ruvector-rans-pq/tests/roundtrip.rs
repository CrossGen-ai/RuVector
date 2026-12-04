use ruvector_rans_pq::{CodeCodec, FixedCodec, HuffmanCodec, RansCodec, Pq};
use ruvector_rans_pq::codec::histogram;
use ruvector_rans_pq::pq::synth_skewed;

#[test]
fn roundtrip_per_vector() {
    let n = 2_000;
    let dim = 32;
    let m = 4;
    let data = synth_skewed(n, dim, 16, 42);
    let pq = Pq::train(&data, dim, m, 256, 3);
    let codes = pq.encode_all(&data, dim);
    let freqs = histogram(&codes, m);

    let fixed = FixedCodec;
    let huff = HuffmanCodec::fit(&freqs);
    let rans = RansCodec::fit(&freqs);

    for i in 0..n {
        let orig = &codes[i * m..(i + 1) * m];
        assert_eq!(fixed.decode(&fixed.encode(orig), m), orig, "fixed vec {}", i);
        assert_eq!(huff.decode(&huff.encode(orig), m), orig,   "huffman vec {}", i);
        assert_eq!(rans.decode(&rans.encode(orig), m), orig,   "rans vec {}", i);
    }
}

#[test]
fn scan_batch_matches_fixed_baseline() {
    let n = 5_000;
    let dim = 32;
    let m = 4;
    let data = synth_skewed(n, dim, 16, 11);
    let pq = Pq::train(&data, dim, m, 256, 3);
    let codes = pq.encode_all(&data, dim);
    let freqs = histogram(&codes, m);
    let query = data[0..dim].to_vec();
    let lut = pq.adc_lut(&query);

    let fixed = FixedCodec;
    let huff = HuffmanCodec::fit(&freqs);
    let rans = RansCodec::fit(&freqs);

    let f_enc = fixed.encode_batch(&codes, m);
    let h_enc = huff.encode_batch(&codes, m);
    let r_enc = rans.encode_batch(&codes, m);

    let (bf, if_) = fixed.scan_batch(&f_enc, n, &pq, &lut);
    let (bh, ih)  = huff.scan_batch(&h_enc, n, &pq, &lut);
    let (br, ir)  = rans.scan_batch(&r_enc, n, &pq, &lut);

    assert_eq!(if_, ih, "huffman winner != fixed");
    assert_eq!(if_, ir, "rans winner != fixed");
    assert!((bf - bh).abs() < 1e-5, "huffman best dist mismatch");
    assert!((bf - br).abs() < 1e-5, "rans best dist mismatch");
}

#[test]
fn rans_beats_fixed_on_skewed_batch() {
    let n = 10_000;
    let dim = 64;
    let m = 8;
    let data = synth_skewed(n, dim, 24, 7);
    let pq = Pq::train(&data, dim, m, 256, 4);
    let codes = pq.encode_all(&data, dim);
    let freqs = histogram(&codes, m);

    let rans = RansCodec::fit(&freqs);
    let huff = HuffmanCodec::fit(&freqs);
    let r_enc = rans.encode_batch(&codes, m);
    let h_enc = huff.encode_batch(&codes, m);
    let r_bits = r_enc.len() as f64 * 8.0 / n as f64;
    let h_bits = h_enc.len() as f64 * 8.0 / n as f64;
    let baseline = (m * 8) as f64;
    assert!(r_bits < baseline, "rANS {} not < fixed {}", r_bits, baseline);
    assert!(h_bits < baseline, "huffman {} not < fixed {}", h_bits, baseline);
    // rANS should at least match Huffman and typically beat it (fractional bits).
    assert!(r_bits <= h_bits + 0.05, "rANS {} notably worse than huffman {}", r_bits, h_bits);
}
