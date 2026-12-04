//! End-to-end demo with two scenarios:
//!
//!   A. PQ-trained on a synthetic Gaussian mixture. Lloyd k-means drives
//!      centroid usage toward uniform, so entropy ~= log2(k). Honest
//!      result: entropy coding barely helps here.
//!
//!   B. Zipf-distributed codes. Models real-world PQ-centroid usage on
//!      embeddings (text, image) where centroid usage is heavily skewed.
//!      Here rANS and Huffman produce real compression.
//!
//! Both scenarios build the three codecs and do a streaming ADC scan.

use ruvector_rans_pq::{CodeCodec, FixedCodec, HuffmanCodec, RansCodec, Pq};
use ruvector_rans_pq::codec::histogram;
use ruvector_rans_pq::pq::{synth_skewed, synth_zipf_codes};
use std::time::Instant;

fn main() {
    let n: usize = std::env::var("N").ok().and_then(|s| s.parse().ok()).unwrap_or(100_000);
    let dim: usize = std::env::var("DIM").ok().and_then(|s| s.parse().ok()).unwrap_or(64);
    let m: usize = std::env::var("M").ok().and_then(|s| s.parse().ok()).unwrap_or(8);
    let k = 256usize;
    let n_modes = 32usize;

    println!("\n================================================================");
    println!(" SCENARIO A: k-means-trained PQ on Gaussian mixture ({} modes)", n_modes);
    println!("================================================================");

    let data = synth_skewed(n, dim, n_modes, 0xC0DE_D00D);
    let pq = Pq::train(&data, dim, m, k, 5);
    let codes = pq.encode_all(&data, dim);
    let freqs = histogram(&codes, m);
    let query = data[0..dim].to_vec();
    let lut = pq.adc_lut(&query);
    report(&codes, &freqs, &pq, &lut, n, m);

    for alpha in [1.0f64, 1.5, 2.0] {
        println!("\n================================================================");
        println!(" SCENARIO B(alpha={}): Zipf-distributed PQ codes (real-world model)", alpha);
        println!("================================================================");
        let codes = synth_zipf_codes(n, m, alpha, 0xBEEF_F00D ^ ((alpha * 1000.0) as u64));
        let freqs = histogram(&codes, m);
        // ADC distances don't correspond to a real PQ here; still run scan
        // for throughput using the Gaussian PQ LUT (safe since codes are
        // just 0..=255 indices into a lut of width k=256).
        report(&codes, &freqs, &pq, &lut, n, m);
    }
}

fn report(codes: &[u8], freqs: &[[u32; 256]], pq: &Pq, lut: &[f32], n: usize, m: usize) {
    let entropy = subspace_entropy(freqs, n);
    println!("entropy: {:.3} bits/subcode  (min {:.2} bits/vec)   fixed8: {} bits/vec",
        entropy, entropy * m as f64, m * 8);

    let fixed = FixedCodec;
    let huff = HuffmanCodec::fit(freqs);
    let rans = RansCodec::fit(freqs);
    let codecs: Vec<&dyn CodeCodec> = vec![&fixed, &huff, &rans];

    println!("codec    bits/vec  ratio   enc_Mv/s   scan_Mv/s   winner");
    println!("------   --------  -----   --------   ---------   ------");
    let mut ref_winner: Option<usize> = None;
    let mut ref_best: Option<f32> = None;
    for codec in &codecs {
        let t0 = Instant::now();
        let enc = codec.encode_batch(codes, m);
        let enc_secs = t0.elapsed().as_secs_f64();
        let bits_per_vec = (enc.len() as f64 * 8.0) / n as f64;
        let ratio = bits_per_vec / (m as f64 * 8.0);
        let enc_mvs = (n as f64 / enc_secs) / 1e6;

        let mut best_secs = f64::INFINITY;
        let (mut best_dist, mut best_i) = (0.0f32, 0usize);
        for _ in 0..5 {
            let t0 = Instant::now();
            let (bd, bi) = codec.scan_batch(&enc, n, pq, lut);
            let s = t0.elapsed().as_secs_f64();
            if s < best_secs { best_secs = s; best_dist = bd; best_i = bi; }
        }
        let scan_mvs = (n as f64 / best_secs) / 1e6;
        let status = match ref_winner {
            None => { ref_winner = Some(best_i); ref_best = Some(best_dist); "ref".to_string() }
            Some(w) if w == best_i && (ref_best.unwrap() - best_dist).abs() < 1e-5 => "match".into(),
            Some(w) => format!("DIFF({} vs {})", best_i, w),
        };
        println!("{:8} {:7.3}   {:5.2}   {:8.2}   {:9.2}   {}",
            codec.name(), bits_per_vec, ratio, enc_mvs, scan_mvs, status);
    }
}

fn subspace_entropy(freqs: &[[u32; 256]], n: usize) -> f64 {
    let mut total = 0.0f64;
    for f in freqs {
        let mut h = 0.0f64;
        for &c in f.iter() {
            if c > 0 {
                let p = c as f64 / n as f64;
                h -= p * p.log2();
            }
        }
        total += h;
    }
    total / freqs.len() as f64
}
