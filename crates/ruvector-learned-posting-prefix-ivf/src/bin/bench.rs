use ruvector_learned_posting_prefix_ivf::*;
use std::time::Instant;

fn main() {
    // Tunables. Keep moderate so the whole run is a few seconds on CI.
    let n = 20_000;
    let dim = 64;
    let nclusters_data = 32;
    let nlist = 128;
    let k = 10;
    let train_q = 400;
    let test_q = 1000;
    let nprobe_list = [1usize, 2, 4, 8, 16];

    println!("LPPS-IVF bench — N={n} d={dim} nlist={nlist} k={k}");
    println!(
        "Dataset: {nclusters_data} gaussian blobs, train={train_q} test={test_q} queries.\n"
    );

    let t0 = Instant::now();
    let vecs = clustered_dataset(n, dim, nclusters_data, 1);
    let train = clustered_dataset(train_q, dim, nclusters_data, 2);
    let test = clustered_dataset(test_q, dim, nclusters_data, 3);
    println!("Data generated in {:?}", t0.elapsed());

    let t0 = Instant::now();
    let index = IvfIndex::build(vecs, dim, nlist, 10, 42);
    println!("IVF built in {:?}", t0.elapsed());

    // Posting size stats.
    let mut sizes: Vec<usize> = index.postings.iter().map(|p| p.items.len()).collect();
    sizes.sort();
    println!(
        "Posting sizes: min={} med={} max={} avg={:.1}",
        sizes[0],
        sizes[sizes.len() / 2],
        sizes[sizes.len() - 1],
        sizes.iter().sum::<usize>() as f32 / sizes.len() as f32
    );

    println!("\n{:>7} {:>10} {:>11} {:>10} {:>12} {:>10}",
        "strat", "nprobe", "recall@10", "scan/q", "QPS", "notes");

    for &nprobe in &nprobe_list {
        // Train alphas at this nprobe (per-nprobe signal gives tighter alphas).
        let alphas = train_alphas(&index, &train, k, nprobe, 0.95, 0.4, 0.05);
        let avg_a = alphas.iter().sum::<f32>() / alphas.len() as f32;

        // Variants.
        let full = FullScanner;
        let fixed = FixedPrefix { alpha: avg_a }; // same average cost as learned
        let fixed_low = FixedPrefix { alpha: 0.5 };
        let learned = LearnedPrefix {
            alphas: alphas.clone(),
        };

        run("full", nprobe, &index, &full, &test, k);
        run(&format!("fix@{:.2}", 0.5), nprobe, &index, &fixed_low, &test, k);
        run(&format!("fix@{:.2}", avg_a), nprobe, &index, &fixed, &test, k);
        run("learned", nprobe, &index, &learned, &test, k);
        println!("   -- avg learned alpha = {avg_a:.3}");
    }

    println!("\nDone.");
}

fn run<S: PostingScanner>(
    tag: &str,
    nprobe: usize,
    index: &IvfIndex,
    scanner: &S,
    test: &[Vec<f32>],
    k: usize,
) {
    let mut recall_sum = 0.0f32;
    let mut scanned_sum = 0usize;
    let mut gt_cache: Vec<Vec<(u32, f32)>> = Vec::with_capacity(test.len());
    // Compute GT once lazily but keep bench fair: GT cost is not counted.
    for q in test {
        gt_cache.push(brute_force(&index.vectors, q, k));
    }
    let t0 = Instant::now();
    for (q, gt) in test.iter().zip(gt_cache.iter()) {
        let (got, sc) = search(index, scanner, q, k, nprobe);
        recall_sum += recall(&got, gt);
        scanned_sum += sc;
    }
    let dt = t0.elapsed().as_secs_f64();
    let qps = test.len() as f64 / dt;
    let avg_scan = scanned_sum as f32 / test.len() as f32;
    let rec = recall_sum / test.len() as f32;
    println!(
        "{:>7} {:>10} {:>11.4} {:>10.0} {:>12.0} {:>10}",
        tag,
        nprobe,
        rec,
        avg_scan,
        qps,
        scanner.name()
    );
}
