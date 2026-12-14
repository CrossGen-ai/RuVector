use std::time::Instant;
use ruvector_golomb_rice_ivf::{GolombRice, PostingCodec, RawU32, VarInt};

fn sorted_run(n: usize, span: u32, seed: u64) -> Vec<u32> {
    let mut s = seed;
    let mut v = Vec::with_capacity(n);
    for _ in 0..n {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        v.push(((s >> 33) as u32) % span);
    }
    v.sort();
    v.dedup();
    v
}

fn bench_codec<C: PostingCodec>(name: &str, c: &C, lists: &[Vec<u32>]) {
    // warm up
    let mut total_bytes = 0usize;
    for l in lists { total_bytes += c.encode(l).len(); }

    let encoded: Vec<Vec<u8>> = lists.iter().map(|l| c.encode(l)).collect();

    let n_ids: usize = lists.iter().map(|l| l.len()).sum();

    // encode throughput
    let iters = 3;
    let t0 = Instant::now();
    let mut sink = 0usize;
    for _ in 0..iters {
        for l in lists { sink = sink.wrapping_add(c.encode(l).len()); }
    }
    let enc_s = t0.elapsed().as_secs_f64() / iters as f64;

    // decode throughput
    let t0 = Instant::now();
    let mut dsink = 0u64;
    for _ in 0..iters {
        for e in &encoded {
            let d = c.decode(e);
            dsink = dsink.wrapping_add(d.len() as u64);
        }
    }
    let dec_s = t0.elapsed().as_secs_f64() / iters as f64;

    std::hint::black_box(sink);
    std::hint::black_box(dsink);

    let m_ids = n_ids as f64 / 1e6;
    println!("{:>12} | {:>10} bytes | {:>6.3} bits/id | enc {:>7.1} Mids/s | dec {:>7.1} Mids/s",
             name, total_bytes, (total_bytes * 8) as f64 / n_ids as f64,
             m_ids / enc_s, m_ids / dec_s);
}

fn main() {
    let total = 1_000_000u32;
    let per_list = 1000usize;
    let n_lists = 1024u64;
    let lists: Vec<Vec<u32>> = (0..n_lists).map(|s| sorted_run(per_list, total, s + 7)).collect();
    let real_ids: usize = lists.iter().map(|l| l.len()).sum();

    println!("# corpus: n_lists={} per_list~{} total_ids={}", n_lists, per_list, real_ids);
    println!("{:>12} | {:>10}       | {:>6}         | {:>10}      | {:>10}",
             "codec", "bytes", "bits/id", "encode", "decode");
    println!("{}", "-".repeat(90));

    bench_codec("raw_u32", &RawU32, &lists);
    bench_codec("varint", &VarInt, &lists);
    bench_codec("golomb_rice", &GolombRice, &lists);

    // Second shape: 10M corpus, denser lists -> favours GR more.
    let total2 = 10_000_000u32;
    let per_list2 = 10_000usize;
    let n_lists2 = 256u64;
    let lists2: Vec<Vec<u32>> = (0..n_lists2).map(|s| sorted_run(per_list2, total2, s + 13)).collect();
    let real_ids2: usize = lists2.iter().map(|l| l.len()).sum();

    println!();
    println!("# corpus: n_lists={} per_list~{} total_ids={}", n_lists2, per_list2, real_ids2);
    println!("{}", "-".repeat(90));
    bench_codec("raw_u32", &RawU32, &lists2);
    bench_codec("varint", &VarInt, &lists2);
    bench_codec("golomb_rice", &GolombRice, &lists2);
}
