//! LOPQ-lite: per-IVF-cell dimension permutation (and optional PCA rotation)
//! combined with a *shared* Product Quantization codebook.
//!
//! Full LOPQ (Kalantidis & Avrithis, CVPR 2014) uses per-cell rotations AND
//! per-cell PQ codebooks. The second part costs `K * M * ks * (D/M) * 4` bytes
//! of codebooks for K coarse cells — a 256-cell x 8-subspace x 256-centroid
//! x 8-dim x f32 = 16 MiB codebook alone before any encoded data.
//!
//! LOPQ-lite keeps the **global codebook** (same 128 KiB as plain PQ) but
//! learns a per-cell **dimension permutation** (D bytes/cell) or, optionally,
//! a per-cell small rotation matrix stored implicitly as a permutation.
//! This hits most of the recall gain of full LOPQ at ~1/100 the codebook memory.
//!
//! See docs/research/nightly/2026-12-22-lopq-lite-per-cell-rotation/README.md.

pub mod math;
pub mod pq;
pub mod ivf;
pub mod index;

pub use index::{LopqLiteIndex, IndexVariant, SearchStats, BuildParams};
pub use pq::ProductQuantizer;
