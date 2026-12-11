//! Conformal-calibrated candidate shortlist for IVF-PQ.
//!
//! Core idea: the ADC (asymmetric distance computation) score used to rank
//! candidates inside probed IVF postings is a noisy estimate of the true
//! squared distance. Classical systems compensate by taking a fixed
//! shortlist of size `M` (e.g. 200) and reranking with full-precision
//! distances. `M` is picked by hand per dataset — too small loses recall,
//! too large wastes rerank CPU.
//!
//! Conformal prediction gives a distribution-free way to set `M` so that
//! the true top-K is contained in the shortlist with probability at least
//! `1 - alpha` under exchangeability of the calibration set and the query.
//!
//! The crate exposes a [`ShortlistPolicy`] trait with three concrete
//! implementations compared in the benchmarks:
//!
//! * [`FixedShortlist`] — classical fixed-M.
//! * [`AdaptiveMarginShortlist`] — heuristic margin over the K-th ADC score.
//! * [`ConformalShortlist`] — conformal-calibrated margin from residual
//!   quantiles on a held-out calibration set.
//!
//! The index backend is a compact IVF with 8-bit scalar-quantized residuals
//! (the simplest possible asymmetric estimator — a PQ-free analog). This
//! keeps the crate a true PoC rather than a reimplementation of the
//! full-PQ pipeline already present in the workspace.

pub mod index;
pub mod policy;
pub mod synth;
pub mod bench;

pub use index::{IvfSq, Query, Candidate};
pub use policy::{
    ShortlistPolicy, FixedShortlist, AdaptiveMarginShortlist, ConformalShortlist,
};
pub use synth::{SynthConfig, SynthDataset};
pub use bench::{BenchConfig, BenchOutcome, run_bench};
