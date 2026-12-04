//! Repeated best-of-7 measurement of batch ADC scan throughput under
//! Zipf-distributed codes, which reflects what real text/image embedding
//! PQ trainings look like after many optimisation epochs.

use ruvector_rans_pq::{CodeCodec, FixedCodec, HuffmanCodec, RansCodec, Pq};
use ruvector_rans_pq::codec::histogram;
use ruvector_rans_pq::pq::{synth_skewed, synth_zipf_codes};
use std::time::Instant;

fn main() {
    let n: usize = std::env::var("N").ok().and_then(|s| s.parse().ok()).unwrap_or(200_000);
    let dim: usize = std::env::var("DIM").ok().and_then(|s| s.parse().ok()).unwrap_or(64);
    let m: usize = std::env::var("M").ok().and_then(|s| s.parse().ok()).unwrap_or(8);
    let k = 256usize;
    let alpha: f64 = std::env::var("ALPHA").ok().and_then(|s| s.parse().ok()).unwrap_or(1.5);

    // Build a real PQ for the LUT / adc_scan path.
    let data = synth_skewed(n.min(20_000), dim, 32, 0xDEAD_BEEF);
    let pq = Pq::train(&data, dim, m, k, 4);
    let query = data[0..dim].to_vec();
    let lut = pq.adc_lut(&query);
    let codes = synth_zipf_codes(n, m, alpha, 0xABCD_EF01);
    let freqs = histogram(&codes, m);

    let fixed = FixedCodec;
    let huff = HuffmanCodec::fit(&freqs);
    let rans = RansCodec::fit(&freqs);
    let f_enc = fixed.encode_batch(&codes, m);
    let h_enc = huff.encode_batch(&codes, m);
    let r_enc = rans.encode_batch(&codes, m);

    let repeats = 7;
    println!("n={} dim={} m={} k={} alpha={} repeats={}", n, dim, m, k, alpha, repeats);
    for (name, codec, enc) in [
        ("fixed8",  &fixed as &dyn CodeCodec, &f_enc),
        ("huffman", &huff  as &dyn CodeCodec, &h_enc),
        ("rans",    &rans  as &dyn CodeCodec, &r_enc),
    ] {
        let mut best = f64::INFINITY;
        for _ in 0..repeats {
            let t0 = Instant::now();
            let (bd, _bi) = codec.scan_batch(enc, n, &pq, &lut);
            std::hint::black_box(bd);
            let s = t0.elapsed().as_secs_f64();
            if s < best { best = s; }
        }
        let mvs = (n as f64 / best) / 1e6;
        let bits = enc.len() as f64 * 8.0 / n as f64;
        println!("{:8} bits/vec={:6.3}  scan={:7.2} Mvec/s  ({:.2} ms)",
            name, bits, mvs, best * 1000.0);
    }
}
