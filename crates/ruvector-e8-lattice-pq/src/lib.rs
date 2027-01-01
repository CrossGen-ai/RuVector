//! E8 Gosset lattice product quantization.
//!
//! E8 is the densest known regular lattice packing in 8 dimensions. It has
//! normalized second moment G(E8) ≈ 0.07168, which is ~1.5 dB (~40% mean
//! squared error reduction) better than D4 at matched bit rate, and ~3.6 dB
//! better than scalar quantization.
//!
//! Construction: E8 = D8 ∪ (D8 + (1/2, 1/2, ..., 1/2))
//! where D8 = { x ∈ Z^8 : sum(x_i) is even }.
//!
//! Encoding is done by rounding to the nearest D8 point and the nearest
//! D8 + h point (h = (1/2, ..., 1/2)) and picking whichever is closer.
//! Rounding to D8: round each coordinate; if parity violated, flip the
//! coordinate with the largest rounding error.
//!
//! Each subspace of dimension 8 is quantized with a per-subspace codebook of
//! size `2^bits` (typically 8–12 bits). Codebooks are learned by clustering
//! lattice points by quantizing training vectors.

#![forbid(unsafe_code)]

pub mod e8;
pub mod pq;

pub use e8::{e8_encode, e8_quantize, e8_round_d8, E8Point};
pub use pq::{E8ProductQuantizer, E8PqConfig};
