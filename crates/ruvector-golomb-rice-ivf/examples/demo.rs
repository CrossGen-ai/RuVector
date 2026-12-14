use ruvector_golomb_rice_ivf::{measure, GolombRice, PostingCodec, RawU32, VarInt};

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

fn main() {
    // 1M corpus, 1024 posting lists, ~1000 ids each (classic IVF/4K shape).
    let total = 1_000_000u32;
    let per_list = 1000usize;
    let lists: Vec<Vec<u32>> = (0..1024u64)
        .map(|s| sorted_run(per_list, total, s + 7)).collect();

    for s in [measure(&RawU32, &lists), measure(&VarInt, &lists), measure(&GolombRice, &lists)] {
        println!("{}", s);
    }

    // Confirm a sample list round-trips through Golomb-Rice.
    let sample = &lists[42];
    let enc = GolombRice.encode(sample);
    let dec = GolombRice.decode(&enc);
    assert_eq!(&dec, sample);
    println!("roundtrip OK on list of len {}", sample.len());
}
