//! 4-state Ungerboeck trellis encoder/decoder at 1 bit per dimension.
//!
//! Signal set S = {-3δ, -1δ, +1δ, +3δ}. From each of the four trellis
//! states one input bit selects between two signals of one coset:
//!
//! * states 0 and 3 pick from coset {s0, s2} (gap 4δ)
//! * states 1 and 2 pick from coset {s1, s3} (gap 4δ)
//!
//! Viterbi picks the globally optimal sequence of signals for an input
//! vector. Coding gain versus an uncoded 4-ary scalar quantizer comes
//! from the fact that any path error has minimum squared distance 4δ²,
//! half an order of magnitude better than the 2δ step of the raw set.

/// `(next_state, signal_index)` for each `(state, input_bit)`.
///
/// Derived from the generator `(1, 1 ⊕ D²)` convolutional encoder
/// with state = `(b_{n-2}, b_{n-1})`.
pub const TRANS: [[(u8, u8); 2]; 4] = [
    [(0, 0), (1, 2)],
    [(2, 1), (3, 3)],
    [(0, 1), (1, 3)],
    [(2, 0), (3, 2)],
];

/// Reverse trellis: for each `next_state`, list the `(prev_state, bit, signal_index)` triples
/// that land on it. Each next_state has exactly two incoming edges.
pub const REV: [[(u8, u8, u8); 2]; 4] = [
    // next = 0 <= (0,0,0) and (2,0,1)
    [(0, 0, 0), (2, 0, 1)],
    // next = 1 <= (0,1,2) and (2,1,3)
    [(0, 1, 2), (2, 1, 3)],
    // next = 2 <= (1,0,1) and (3,0,0)
    [(1, 0, 1), (3, 0, 0)],
    // next = 3 <= (1,1,3) and (3,1,2)
    [(1, 1, 3), (3, 1, 2)],
];

/// Static 4-state, 4-signal trellis parameters.
#[derive(Clone, Debug)]
pub struct Trellis4State {
    pub signals: [f32; 4],
}

impl Trellis4State {
    pub fn with_delta(delta: f32) -> Self {
        Self {
            signals: [-3.0 * delta, -1.0 * delta, 1.0 * delta, 3.0 * delta],
        }
    }
}

/// Codec with a trellis and a global scaling parameter δ.
#[derive(Clone, Debug)]
pub struct TcqCodec {
    pub delta: f32,
    pub trellis: Trellis4State,
}

/// Packed TCQ codes for a single vector.
#[derive(Clone, Debug)]
pub struct TcqCodes {
    pub start_state: u8,
    pub end_state: u8,
    pub bits: Vec<u64>,
    pub n: usize,
}

impl TcqCodes {
    pub fn bit(&self, i: usize) -> u8 {
        let w = i >> 6;
        let b = i & 63;
        ((self.bits[w] >> b) & 1) as u8
    }
    pub fn set_bit(&mut self, i: usize, v: u8) {
        let w = i >> 6;
        let b = i & 63;
        let mask = 1u64 << b;
        if v != 0 {
            self.bits[w] |= mask;
        } else {
            self.bits[w] &= !mask;
        }
    }
    pub fn new(n: usize) -> Self {
        let words = (n + 63) / 64;
        Self {
            start_state: 0,
            end_state: 0,
            bits: vec![0u64; words],
            n,
        }
    }
    /// Payload bits plus the 4-bit state header.
    pub fn bit_len(&self) -> usize {
        self.n + 4
    }
}

impl TcqCodec {
    pub fn new(delta: f32) -> Self {
        Self {
            delta,
            trellis: Trellis4State::with_delta(delta),
        }
    }

    /// Fit δ by evaluating end-to-end MSE on a random slice of `data`.
    /// Sweeps `delta = scale * mean_abs(x)` for scale in a small grid.
    pub fn fit(data: &[Vec<f32>]) -> Self {
        assert!(!data.is_empty());
        let mut sum_abs = 0.0f64;
        let mut n = 0usize;
        for v in data {
            for &x in v {
                sum_abs += x.abs() as f64;
                n += 1;
            }
        }
        let mean_abs = (sum_abs / n as f64) as f32;

        let scales = [0.4f32, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.4, 1.6];
        let mut best = Self::new(mean_abs.max(1e-6));
        let mut best_mse = f64::INFINITY;
        for &s in &scales {
            let delta = (mean_abs * s).max(1e-6);
            let codec = Self::new(delta);
            let mut sum_mse = 0.0f64;
            for v in data {
                let codes = codec.encode(v);
                let r = codec.decode(&codes);
                let m: f64 = v.iter()
                    .zip(r.iter())
                    .map(|(a, b)| {
                        let d = (*a - *b) as f64;
                        d * d
                    })
                    .sum::<f64>() / v.len() as f64;
                sum_mse += m;
            }
            let avg = sum_mse / data.len() as f64;
            if avg < best_mse {
                best_mse = avg;
                best = codec;
            }
        }
        best
    }

    /// Encode a vector via Viterbi (O(D) with constant work of 8 edges/step).
    pub fn encode(&self, x: &[f32]) -> TcqCodes {
        let d = x.len();
        let s = &self.trellis.signals;

        // Allow any start state; cost 0 for all.
        let mut prev_cost = [0.0f32; 4];
        // back[dim][next_state] = (prev_state, bit)
        let mut back: Vec<[(u8, u8); 4]> = vec![[(0u8, 0u8); 4]; d];

        for t in 0..d {
            let xt = x[t];
            let mut next_cost = [f32::INFINITY; 4];
            for ns in 0..4 {
                for &(ps, bit, sig) in &REV[ns] {
                    let e = xt - s[sig as usize];
                    let edge = e * e;
                    let c = prev_cost[ps as usize] + edge;
                    if c < next_cost[ns] {
                        next_cost[ns] = c;
                        back[t][ns] = (ps, bit);
                    }
                }
            }
            prev_cost = next_cost;
        }

        // Pick best terminating state.
        let mut end = 0u8;
        let mut best = f32::INFINITY;
        for ns in 0..4u8 {
            if prev_cost[ns as usize] < best {
                best = prev_cost[ns as usize];
                end = ns;
            }
        }

        // Traceback.
        let mut codes = TcqCodes::new(d);
        codes.end_state = end;
        let mut cur = end;
        for t in (0..d).rev() {
            let (ps, bit) = back[t][cur as usize];
            codes.set_bit(t, bit);
            cur = ps;
        }
        codes.start_state = cur;
        codes
    }

    /// Reconstruct a vector from its codes by walking the trellis forward.
    pub fn decode(&self, codes: &TcqCodes) -> Vec<f32> {
        let d = codes.n;
        let mut out = Vec::with_capacity(d);
        let mut state = codes.start_state;
        for t in 0..d {
            let b = codes.bit(t);
            let (ns, sig) = TRANS[state as usize][b as usize];
            out.push(self.trellis.signals[sig as usize]);
            state = ns;
        }
        debug_assert_eq!(state, codes.end_state);
        out
    }

    /// Distance between a query and an encoded vector (dot product).
    /// Uses a 4-entry LUT per dim: 4 multiplies + 1 add after state lookup.
    pub fn dot_with_query(&self, codes: &TcqCodes, q: &[f32]) -> f32 {
        let d = codes.n;
        assert_eq!(q.len(), d);
        let s = &self.trellis.signals;
        let mut sum = 0.0f32;
        let mut state = codes.start_state;
        for t in 0..d {
            let b = codes.bit(t);
            let (ns, sig) = TRANS[state as usize][b as usize];
            sum += q[t] * s[sig as usize];
            state = ns;
        }
        sum
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn trellis_round_trip_state() {
        // Walking TRANS and then REV for every edge round-trips to the
        // correct (prev_state, bit) pair.
        for ps in 0..4u8 {
            for b in 0..2u8 {
                let (ns, sig) = TRANS[ps as usize][b as usize];
                let found = REV[ns as usize].iter().any(|&(p, bb, ss)| {
                    p == ps && bb == b && ss == sig
                });
                assert!(found, "REV missing edge ({},{}) -> ({},{})", ps, b, ns, sig);
            }
        }
    }

    #[test]
    fn encode_decode_length() {
        let codec = TcqCodec::new(0.5);
        let v = vec![0.3f32; 64];
        let c = codec.encode(&v);
        let r = codec.decode(&c);
        assert_eq!(r.len(), 64);
    }

    #[test]
    fn signals_match_subsets() {
        // From each state, the two outgoing signal indices must belong to one coset.
        // Coset A = {0,2}, coset B = {1,3}.
        for ps in 0..4usize {
            let a = TRANS[ps][0].1;
            let b = TRANS[ps][1].1;
            let in_a = (a == 0 || a == 2) && (b == 0 || b == 2);
            let in_b = (a == 1 || a == 3) && (b == 1 || b == 3);
            assert!(in_a || in_b, "state {} edges {:?} straddle cosets", ps, (a, b));
        }
    }
}
