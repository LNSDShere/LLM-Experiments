//! numpy-compatible RNG: SeedSequence + PCG64 + Lemire bounded integers.
//! Byte-exact against numpy 2.x; verified bit-for-bit by bin/parity.rs against
//! testdata/rng_parity.json (exported from live numpy).
//!
//! References (numpy v1.26.4, algorithms unchanged through 2.x):
//!   numpy/random/bit_generator.pyx         (SeedSequence)
//!   numpy/random/src/pcg64/pcg64.{h,c}     (PCG64: XSL-RR, srandom_r)
//!   numpy/random/src/distributions/distributions.c (Lemire bounded)

const INIT_A: u32 = 0x43b0_d7e5;
const MULT_A: u32 = 0x931e_8875;
const INIT_B: u32 = 0x8b51_f9dd;
const MULT_B: u32 = 0x58f3_8ded;
const MIX_MULT_L: u32 = 0xca01_f9dd;
const MIX_MULT_R: u32 = 0x4973_f715;
const XSHIFT: u32 = 16;

#[inline]
fn hashmix(value: u32, hc: &mut u32) -> u32 {
    let mut v = value ^ *hc;
    *hc = hc.wrapping_mul(MULT_A);
    v = v.wrapping_mul(*hc);
    v ^= v >> XSHIFT;
    v
}

#[inline]
fn mix(x: u32, y: u32) -> u32 {
    let mut r = MIX_MULT_L
        .wrapping_mul(x)
        .wrapping_sub(MIX_MULT_R.wrapping_mul(y));
    r ^= r >> XSHIFT;
    r
}

/// numpy `SeedSequence(seed).generate_state(4, np.uint64)` for a single u64
/// seed (< 2^32; every seed in the frozen protocol fits).
pub fn seed_sequence_words(seed: u64) -> [u64; 4] {
    assert!(seed < (1u64 << 32), "seed must fit in u32 for this impl");
    let entropy = [seed as u32];
    const POOL: usize = 4;
    let mut pool = [0u32; POOL];
    // mix_entropy: first pass mixes entropy words (0-padded) through hashmix
    let mut hc = INIT_A;
    for i in 0..POOL {
        let e = if i < entropy.len() { entropy[i] } else { 0 };
        pool[i] = hashmix(e, &mut hc);
    }
    // cross-mix so late bits affect early bits (exact nested order matters)
    for i_src in 0..POOL {
        for i_dst in 0..POOL {
            if i_src != i_dst {
                pool[i_dst] = mix(pool[i_dst], hashmix(pool[i_src], &mut hc));
            }
        }
    }
    // generate_state(4, uint64): expand pool through the INIT_B/MULT_B hash,
    // cycling the pool; words assembled little-endian from u32 pairs.
    let mut hcb = INIT_B;
    let mut out32 = [0u32; 8];
    for (i, slot) in out32.iter_mut().enumerate() {
        let mut dv = pool[i % POOL];
        dv ^= hcb;
        hcb = hcb.wrapping_mul(MULT_B);
        dv = dv.wrapping_mul(hcb);
        dv ^= dv >> XSHIFT;
        *slot = dv;
    }
    let mut words = [0u64; 4];
    for i in 0..4 {
        words[i] = out32[2 * i] as u64 | ((out32[2 * i + 1] as u64) << 32);
    }
    words
}

const MULTIPLIER: u128 = ((2549297995355413924u64 as u128) << 64) | 4865540595714422341u64 as u128;

/// numpy PCG64 (XSL-RR output, 128-bit LCG, u32 buffering), byte-exact.
pub struct PcG64 {
    state: u128,
    inc: u128,
    has_uint32: bool,
    uinteger: u32,
}

impl PcG64 {
    /// numpy `PCG64(seed)`: SeedSequence words -> srandom_r warm-up.
    /// srandom_r: state=0; advance; state += initstate; advance.
    /// Verified: state = (inc + initstate)*MULT + inc (mod 2^128), all seeds.
    pub fn new(seed: u64) -> Self {
        Self::from_words(seed_sequence_words(seed))
    }

    pub fn from_words(words: [u64; 4]) -> Self {
        let initstate = ((words[0] as u128) << 64) | words[1] as u128;
        let initseq = ((words[2] as u128) << 64) | words[3] as u128;
        let mut r = PcG64 { state: 0, inc: 0, has_uint32: false, uinteger: 0 };
        r.inc = (initseq << 1) | 1;
        r.state = 0;
        let _ = r.next_u64();
        r.state = r.state.wrapping_add(initstate);
        let _ = r.next_u64();
        r
    }

    /// Equivalent of np.random.default_rng(seed) = Generator(PCG64(seed)).
    pub fn default_rng(seed: u64) -> Self {
        Self::new(seed)
    }

    pub fn state_u128(&self) -> u128 {
        self.state
    }

    pub fn inc_u128(&self) -> u128 {
        self.inc
    }

    /// XSL-RR: out = rotr64(hi ^ lo, hi >> 58)
    #[inline]
    fn output(state: u128) -> u64 {
        let hi = (state >> 64) as u64;
        let lo = state as u64;
        (hi ^ lo).rotate_right((hi >> 58) as u32)
    }

    /// LCG step THEN XSL-RR output (empirically verified against live numpy —
    /// numpy's pcg64_random_r advances the state before producing output).
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_mul(MULTIPLIER).wrapping_add(self.inc);
        Self::output(self.state)
    }

    /// Buffered 32-bit draw: first call returns low 32 of the 64-bit draw and
    /// buffers high 32; second call returns the buffer (numpy pcg64_next32).
    #[inline]
    pub fn next_u32(&mut self) -> u32 {
        if self.has_uint32 {
            self.has_uint32 = false;
            return self.uinteger;
        }
        let next = self.next_u64();
        self.has_uint32 = true;
        self.uinteger = (next >> 32) as u32;
        next as u32
    }

    /// numpy `Generator.integers(0, high)` — high EXCLUSIVE — with numpy's
    /// dispatch: 32-bit Lemire fast path when the range fits u32 (this covers
    /// every window-stream call in the benches), raw next_u64 when the
    /// inclusive bound is u64::MAX, else 64-bit Lemire.
    pub fn integers(&mut self, high: u64) -> u64 {
        let rng = high.wrapping_sub(1); // inclusive bound, as numpy passes
        if rng == 0 {
            return 0;
        }
        if rng <= 0xFFFF_FFFFu64 {
            // 32-bit path: buffered_bounded_lemire_uint32, verbatim.
            let rng_incl = rng as u32;
            let rng_excl = rng_incl.wrapping_add(1);
            let mut m = (self.next_u32() as u64).wrapping_mul(rng_excl as u64);
            let mut leftover = m & 0xFFFF_FFFF;
            if leftover < rng_excl as u64 {
                // rng_excl is a simple upper bound for the threshold
                let threshold = (u32::MAX - rng_incl) % rng_excl;
                while leftover < threshold as u64 {
                    m = (self.next_u32() as u64).wrapping_mul(rng_excl as u64);
                    leftover = m & 0xFFFF_FFFF;
                }
            }
            (m >> 32) as u64
        } else if rng == u64::MAX {
            self.next_u64()
        } else {
            // 64-bit path: bounded_lemire_uint64 (mirrors the 32-bit shape).
            let rng_excl = rng.wrapping_add(1);
            let threshold = (u64::MAX - rng) % rng_excl;
            loop {
                let m = (self.next_u64() as u128).wrapping_mul(rng_excl as u128);
                let leftover = m as u64;
                if leftover >= threshold {
                    return (m >> 64) as u64;
                }
            }
        }
    }

    /// numpy random_standard_uniform: (next_u64 >> 11) * 2^-53
    #[inline]
    pub fn next_double(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / 9007199254740992.0)
    }

    /// Draw `n` offsets: numpy `rng.integers(0, high, size=n)`.
    #[inline]
    pub fn integers_fill(&mut self, high: u64, n: usize, out: &mut [u64]) {
        for i in 0..n {
            out[i] = self.integers(high);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn seed_words_spot_check() {
        // Values come from live numpy (see testdata/rng_parity.json).
        let w = seed_sequence_words(1234);
        assert_eq!(w[0], 6882349382922872486);
        assert_eq!(w[3], 7528486351679201682);
    }
}
