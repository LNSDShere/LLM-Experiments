//! WU7 GATE 0 — bit-exact RNG parity against live numpy vectors.
//! Exit 0 only if every check passes.
use lns_core::rng::PcG64;
use serde_json::Value;

const VEC: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/testdata/rng_parity.json");

fn num_u128(v: &Value) -> u128 {
    // arbitrary_precision keeps the raw digits; Display returns them verbatim
    v.to_string().parse().expect("u128 in json")
}

fn num_u64(v: &Value) -> u64 {
    if let Some(i) = v.as_u64() {
        return i;
    }
    v.to_string().parse().expect("u64 in json")
}

fn main() {
    let raw = std::fs::read_to_string(VEC).expect("parity json");
    let d: Value = serde_json::from_str(&raw).expect("parse");
    let mut fails = 0usize;
    let mut total = 0usize;

    macro_rules! check {
        ($name:expr, $ok:expr) => {{
            total += 1;
            let ok: bool = $ok;
            if ok {
                println!("  PASS  {}", $name);
            } else {
                fails += 1;
                println!("  FAIL  {}", $name);
            }
        }};
    }

    // ---- SeedSequence + PCG64 seeding + raw draw paths ----
    for seed in [1234u64, 1235, 20261205] {
        let s = &d[&format!("ss_{seed}")];
        let words = lns_core::rng::seed_sequence_words(seed);
        let wj: Vec<u64> = s["words"].as_array().unwrap().iter().map(num_u64).collect();
        check!(
            &format!("seedseq_words[{seed}]"),
            words == [wj[0], wj[1], wj[2], wj[3]]
        );

        let g = PcG64::new(seed);
        let st_expect = (num_u128(&s["pcg_state_hi"]) << 64) | num_u128(&s["pcg_state_lo"]);
        check!(&format!("pcg_state[{seed}]"), g.state_u128() == st_expect);
        check!(&format!("pcg_inc[{seed}]"), g.inc_u128() == num_u128(&s["pcg_inc"]));

        // raw64: numpy integers(0, 2^63, size=8, dtype=uint64) on a fresh gen
        let mut g = PcG64::new(seed);
        let raw64: Vec<u64> = s["raw64"].as_array().unwrap().iter().map(num_u64).collect();
        let mut got = Vec::with_capacity(8);
        for _ in 0..8 {
            got.push(g.integers(1u64 << 63));
        }
        check!(&format!("raw64_path[{seed}]"), got == raw64);

        // raw32: numpy integers(0, 2^31) scalars — exercises u32 buffering
        let mut g = PcG64::new(seed);
        let raw32: Vec<u64> = s["raw32"].as_array().unwrap().iter().map(num_u64).collect();
        let mut got = Vec::with_capacity(8);
        for _ in 0..8 {
            got.push(g.integers(1u64 << 31));
        }
        check!(&format!("raw32_path[{seed}]"), got == raw32);
    }

    // ---- exact benchmark window streams (default_rng(seed+1)) ----
    const N: u64 = 1731533;
    let streams: [(&str, u64, usize); 5] = [
        ("e1_first16", N - 65, 16),
        ("e2_L1_first8", N - 1025, 8),
        ("e2_L2_first2", N - 4097, 2),
        ("e2_L4_first1", N - 8193, 1),
        ("e2_L3_first1", N - 16385, 1),
    ];
    for (label, high, size) in streams {
        let expect: Vec<u64> = d[label].as_array().unwrap().iter().map(num_u64).collect();
        let expect2: Vec<u64> = d[&format!("{label}_step2")]
            .as_array()
            .unwrap()
            .iter()
            .map(num_u64)
            .collect();
        let mut g = PcG64::default_rng(1235);
        let mut got = vec![0u64; size];
        g.integers_fill(high, size, &mut got);
        check!(&format!("{label}"), got == expect);
        g.integers_fill(high, size, &mut got);
        check!(&format!("{label}_step2"), got == expect2);
    }

    println!("RNG PARITY: {}/{total} checks passed", total - fails);
    if fails > 0 {
        std::process::exit(1);
    }
    println!("GATE-0 (rng byte parity): PASS");
}
