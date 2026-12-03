//! Trellis Coded Quantization (TCQ) for dense vectors.
//!
//! A 4-state Ungerboeck trellis with a 4-ary scalar reconstruction set
//! encodes one input bit per dimension and reconstructs through Viterbi,
//! earning asymptotic coding gain over an uncoded 1-bit scalar quantizer
//! at the same storage rate.

pub mod sq;
pub mod trellis;

pub use sq::{BinarySq, UniformSq};
pub use trellis::{TcqCodec, TcqCodes, Trellis4State};

/// Mean-squared error between two equal-length vectors.
#[inline]
pub fn mse(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    let mut s = 0.0f64;
    for i in 0..a.len() {
        let d = (a[i] - b[i]) as f64;
        s += d * d;
    }
    s / a.len() as f64
}

/// Signal-to-quantization-noise ratio in dB.
#[inline]
pub fn snr_db(signal: &[f32], recon: &[f32]) -> f64 {
    let mut sp = 0.0f64;
    let mut np = 0.0f64;
    for i in 0..signal.len() {
        sp += signal[i] as f64 * signal[i] as f64;
        let d = (signal[i] - recon[i]) as f64;
        np += d * d;
    }
    if np <= 0.0 {
        f64::INFINITY
    } else {
        10.0 * (sp / np).log10()
    }
}
