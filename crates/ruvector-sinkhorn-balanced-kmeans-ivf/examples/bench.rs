//! Side-by-side benchmark: Lloyd vs Spherical vs Sinkhorn-balanced IVF.
//!
//! Produces real numbers for the research report.

use ruvector_sinkhorn_balanced_kmeans_ivf::{
    data::{Dataset, DatasetSpec},
    ivf::{Ivf, Variant},
    metrics::{eval_queries, BuildReport},
};

fn main() {
    let spec = DatasetSpec {
        n: 40_000,
        q: 500,
        dim: 96,
        true_clusters: 48,
        skew: 1.3,
        sigma: 0.45,
        seed: 0xABCDE,
    };
    println!("== ruvector-sinkhorn-balanced-kmeans-ivf ==");
    println!(
        "dataset: n={} dim={} q={} true_k={} skew={} sigma={}",
        spec.n, spec.dim, spec.q, spec.true_clusters, spec.skew, spec.sigma
    );
    let ds = Dataset::synthesize(&spec);
    let k = 256usize;
    let nprobe = 16usize;
    let top_k = 10usize;
    println!("ivf: k={k} nprobe={nprobe} top_k={top_k}");
    println!();

    let variants = [
        ("Lloyd           ", Variant::Lloyd),
        ("Spherical       ", Variant::Spherical),
        ("SinkhornBalanced", Variant::SinkhornBalanced),
    ];

    println!(
        "{:>16} | {:>10} | {:>6} | {:>7} | {:>6} | {:>6} | {:>6} | {:>7} | {:>8} | {:>8} | {:>8} | {:>8}",
        "variant",
        "build_ms",
        "cv",
        "max/mean",
        "min",
        "max",
        "rec@10",
        "mean_scn",
        "p99_scn",
        "max_scn",
        "mean_us",
        "p99_us"
    );
    println!("{}", "-".repeat(130));
    for (label, var) in variants.iter() {
        let ivf = Ivf::build(&ds.data, ds.n, ds.dim, k, *var, 0xDEADBEEF);
        let br = BuildReport::from_ivf(&ivf);
        let qr = eval_queries(&ivf, &ds.data, ds.n, ds.dim, &ds.queries, ds.q, nprobe, top_k);
        println!(
            "{:>16} | {:>10.1} | {:>6.3} | {:>7.2} | {:>6} | {:>6} | {:>6.3} | {:>7.1} | {:>8} | {:>8} | {:>8.1} | {:>8.1}",
            label,
            br.build_ms,
            br.cv,
            br.max_over_mean,
            br.min_list,
            br.max_list,
            qr.recall_at_k,
            qr.mean_scanned,
            qr.p99_scanned,
            qr.max_scanned,
            qr.mean_latency_us,
            qr.p99_latency_us
        );
    }
    println!();
    println!("Interpretation:");
    println!("  - cv:         coefficient of variation of posting-list sizes (lower = balanced).");
    println!("  - max/mean:   worst-list bloat; 1.00 is perfect.");
    println!("  - p99_scn:    99th-%ile vectors scanned per query — drives p99 latency.");
    println!("  - rec@10:     recall against brute-force top-10.");
}
