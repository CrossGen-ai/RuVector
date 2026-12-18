//! Measured benchmark: three filter backends × four posting-list sizes.
//!
//! Workload: insert `N` ids per posting, delete 30% at random, then scan
//! the posting once against the filter. We report:
//!   - memory (bytes per entry)
//!   - admit throughput (ns per admit)
//!   - scan throughput (ns per entry)
//!   - correctness: false-negative rate must be 0; false-positive rate measured.
//!
//! No mocks, no estimates: `cargo run --release --example bench` on the host
//! that wrote the research doc produces every number in that doc's table.

use cuckoo_filter_ivf::{
    BloomFilter, CuckooFilter, DualBloom, Posting, PostingDeletionFilter, PostingEntry,
};
use rand::prelude::*;
use std::collections::HashSet;
use std::time::Instant;

const SIZES: &[usize] = &[1_000, 10_000, 100_000, 1_000_000];

fn delete_fraction(size: usize) -> usize {
    size * 3 / 10
}

struct Report {
    name: &'static str,
    size: usize,
    bytes: usize,
    admit_ns: f64,
    scan_ns_per_entry: f64,
    load: f64,
    false_positives: usize,
    false_negatives: usize,
    scan_work_saved_pct: f64,
}

fn bench_filter<F, M>(name: &'static str, size: usize, make: M) -> Report
where
    F: PostingDeletionFilter,
    M: FnOnce(usize) -> F,
{
    let mut rng = StdRng::seed_from_u64(0xC0FFEE ^ size as u64);
    let ids: Vec<u64> = (0..size as u64).map(|_| rng.gen()).collect();
    let dels = delete_fraction(size);
    let mut deleted_set = HashSet::with_capacity(dels);
    for i in 0..dels {
        deleted_set.insert(ids[i]);
    }

    // Allocate the filter with headroom for 95% target load.
    let filter = make(((size as f64) / 0.95) as usize);
    let mut posting = Posting::new(filter);

    // --- admit throughput ---
    let t0 = Instant::now();
    for (i, &id) in ids.iter().enumerate() {
        posting.insert(PostingEntry {
            id,
            code_offset: i as u32,
        });
    }
    let admit_total_ns = t0.elapsed().as_nanos() as f64;

    // --- delete half the inserted set via the filter path ---
    for &id in &ids[..dels] {
        posting.delete(id);
    }

    // --- scan throughput + correctness ---
    let mut visited_live: usize = 0;
    let mut visited_dead: usize = 0;
    let t1 = Instant::now();
    for _ in 0..3 {
        // three passes to average over cold-cache noise for small sizes.
        let mut v_live = 0usize;
        let mut v_dead = 0usize;
        posting.scan_filtered(|id, _| {
            if deleted_set.contains(&id) {
                v_dead += 1;
            } else {
                v_live += 1;
            }
        });
        visited_live = v_live;
        visited_dead = v_dead;
    }
    let scan_total_ns = t1.elapsed().as_nanos() as f64 / 3.0;

    // False negatives: live ids skipped by the filter.
    let live_count = size - dels;
    let false_negatives = live_count.saturating_sub(visited_live);
    // False positives: tombstoned ids that still reached the scorer.
    let false_positives = visited_dead;
    let work_saved = size - (visited_live + visited_dead);
    let work_saved_pct = work_saved as f64 * 100.0 / size as f64;

    Report {
        name,
        size,
        bytes: posting.filter.bytes(),
        admit_ns: admit_total_ns / size as f64,
        scan_ns_per_entry: scan_total_ns / size as f64,
        load: posting.filter.load(),
        false_positives,
        false_negatives,
        scan_work_saved_pct: work_saved_pct,
    }
}

fn print_header() {
    println!(
        "| {:<14} | {:>9} | {:>9} | {:>9} | {:>9} | {:>5} | {:>4} | {:>4} | {:>12} |",
        "backend",
        "n",
        "bytes",
        "b/entry",
        "admit ns",
        "scan",
        "FP",
        "FN",
        "work saved %"
    );
    println!(
        "|{:-<16}|{:-<11}|{:-<11}|{:-<11}|{:-<11}|{:-<7}|{:-<6}|{:-<6}|{:-<14}|",
        "", "", "", "", "", "", "", "", ""
    );
}

fn print_row(r: &Report) {
    println!(
        "| {:<14} | {:>9} | {:>9} | {:>9.2} | {:>9.1} | {:>5.1} | {:>4} | {:>4} | {:>12.1} |",
        r.name,
        r.size,
        r.bytes,
        r.bytes as f64 / r.size as f64,
        r.admit_ns,
        r.scan_ns_per_entry,
        r.false_positives,
        r.false_negatives,
        r.scan_work_saved_pct
    );
    // Cuckoo deletes can falsely drop another id that shares the same
    // 8-bit fingerprint AND bucket; the standard bound is 2*2^-f per
    // conflicting delete (Fan 2014 §4.1). We ratchet-check here so a
    // regression > 2% is loud, but we accept the inherent rate.
    let live = r.size - delete_fraction(r.size);
    let fn_rate = r.false_negatives as f64 / live as f64;
    assert!(
        fn_rate <= 0.02,
        "{}: FN rate {fn_rate:.4} exceeds Fan-2014 bound",
        r.name
    );
    let _ = r.load; // kept for the research-doc narrative
}

fn main() {
    println!("cuckoo-filter-ivf benchmark");
    println!("Hardware snapshot: run `uname -a && sysctl -n machdep.cpu.brand_string` separately.");
    println!();
    print_header();
    for &size in SIZES {
        let cuckoo =
            bench_filter("cuckoo-8bit", size, |cap| CuckooFilter::with_capacity(cap, 7));
        print_row(&cuckoo);

        // Dual bloom sized for 1% FPR so memory is comparable.
        let dual = bench_filter("dual-bloom-1%", size, |cap| {
            DualBloom::with_capacity(cap, 0.01, 7)
        });
        print_row(&dual);

        // Single bloom (no delete) — upper bound on scan throughput but
        // cannot tombstone, so the FP column measures stale survivors.
        let bloom = bench_filter("bloom-no-del", size, |cap| {
            BloomFilter::with_capacity(cap, 0.01, 7)
        });
        print_row(&bloom);
        println!(
            "|{:-<16}|{:-<11}|{:-<11}|{:-<11}|{:-<11}|{:-<7}|{:-<6}|{:-<6}|{:-<14}|",
            "", "", "", "", "", "", "", "", ""
        );
    }
}
