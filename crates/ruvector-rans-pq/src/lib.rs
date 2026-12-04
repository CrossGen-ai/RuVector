//! ruvector-rans-pq: entropy-coded Product Quantization code storage.
//!
//! When PQ-centroid usage is skewed (common after k-means on real data), fixed
//! 8-bit codes waste bits. This crate provides three interchangeable backends
//! for storing PQ codes behind a single `CodeCodec` trait:
//!
//!   * [`FixedCodec`] — baseline, 8 bits per subcode.
//!   * [`HuffmanCodec`] — canonical per-subspace Huffman.
//!   * [`RansCodec`] — 32-bit rANS, 12-bit precision, 16-bit renorm.
//!
//! A tiny [`Pq`] trainer sits on top (Lloyd k-means per subspace) so the
//! pipeline is runnable end-to-end and benchmarks are not synthetic numbers.

pub mod pq;
pub mod codec;
pub mod huffman;
pub mod rans;

pub use codec::{CodeCodec, FixedCodec, HuffmanCodec, RansCodec, FreqTable};
pub use pq::Pq;
