//! WU7 E3 — INFERENCE DECODE RACE vs context length, pure Rust.
//! Mirrors wu6_stress/bench_decode.py: for C in {64,256,1024,4096,8192,16384}:
//! prefill C prompt bytes through the step() path, then greedy-decode 200 tokens.
//! Weights = the WU7 Rust E1 race checkpoints (same-budget, same-protocol).
use lns_core::gru::{Gru, V};
use lns_core::mat::Mat;
use lns_core::transformer::Tf;
use lns_core::util::{args_map, rss_mb, write_json, Stopwatch};

const DATA: &str = "/home/z/my-project/wu5/lns1/corpus";
const LOGS: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/logs");
const N_DECODE: usize = 200;

fn main() {
    let args = args_map();
    let ctxs: Vec<usize> = args
        .get("ctxs")
        .map(|s| s.split(',').map(|x| x.parse().unwrap()).collect())
        .unwrap_or_else(|| vec![64, 256, 1024, 4096, 8192, 16384]);

    let val = std::fs::read(format!("{DATA}/val.txt")).expect("val.txt");
    let gru = Gru::new(&format!("{LOGS}/E1_gru128_s1234_rust"));
    let gru_state_bytes = gru.d * 4;
    let mut rows: Vec<serde_json::Value> = Vec::new();

    for &c in &ctxs {
        // ---- GRU: prefill + decode ----
        let sw = Stopwatch::start();
        let mut h = vec![0.0f32; gru.d];
        let mut logits = vec![0.0f32; V];
        for &byte in &val[..c] {
            h = gru.step(byte, &h, &mut logits);
        }
        let gru_prefill_s = sw.lap();
        let gru_rss = rss_mb();
        let sw = Stopwatch::start();
        let mut last = logits.argmax().unwrap_or(0);
        for _ in 0..N_DECODE {
            h = gru.step(last as u8, &h, &mut logits);
            last = logits.argmax().unwrap_or(0);
        }
        let gru_decode_s = sw.lap();

        // ---- transformer: prefill + decode (sliding KV ring) ----
        let tf = Tf::new(&format!("{LOGS}/E1_transformer_s1234_rust"), c);
        let mut ck = Mat::zeros(c, tf.d);
        let mut cv = Mat::zeros(c, tf.d);
        let mut clen = 0usize;
        let mut tlogits = vec![0.0f32; 256];
        let sw = Stopwatch::start();
        for &byte in &val[..c] {
            tf.step(byte, &mut ck, &mut cv, &mut clen, &mut tlogits);
        }
        let tf_prefill_s = sw.lap();
        let tf_rss = rss_mb();
        let sw = Stopwatch::start();
        let mut last = tlogits.argmax().unwrap_or(0);
        for _ in 0..N_DECODE {
            tf.step(last as u8, &mut ck, &mut cv, &mut clen, &mut tlogits);
            last = tlogits.argmax().unwrap_or(0);
        }
        let tf_decode_s = sw.lap();

        let kv_bytes = 2 * c * tf.d * 4;
        rows.push(serde_json::json!({
            "ctx": c,
            "tf_prefill_bytes_per_s": c as f64 / tf_prefill_s,
            "tf_decode_tok_per_s": N_DECODE as f64 / tf_decode_s,
            "tf_decode_s": tf_decode_s, "tf_rss_mb": tf_rss, "tf_kv_cache_bytes": kv_bytes,
            "gru_prefill_bytes_per_s": c as f64 / gru_prefill_s,
            "gru_decode_tok_per_s": N_DECODE as f64 / gru_decode_s,
            "gru_decode_s": gru_decode_s, "gru_rss_mb": gru_rss,
            "gru_state_bytes": gru_state_bytes,
        }));
        println!(
            "ctx={c:6}  tf: prefill {:9.0} B/s decode {:8.0} tok/s | gru: prefill {:9.0} B/s decode {:8.0} tok/s | kv {:6.2} MB vs state {} B",
            c as f64 / tf_prefill_s,
            N_DECODE as f64 / tf_decode_s,
            c as f64 / gru_prefill_s,
            N_DECODE as f64 / gru_decode_s,
            kv_bytes as f64 / 1e6,
            gru_state_bytes
        );
    }
    write_json(
        &format!("{LOGS}/E3_decode_race_rust.json"),
        &serde_json::json!({"rows": rows, "n_decode": N_DECODE}),
    );
    println!("saved logs/E3_decode_race_rust.json");
}

trait ArgMax {
    fn argmax(&self) -> Option<usize>;
}
impl ArgMax for [f32] {
    fn argmax(&self) -> Option<usize> {
        let mut best = 0usize;
        let mut bv = f32::NEG_INFINITY;
        for (i, &x) in self.iter().enumerate() {
            if x > bv {
                bv = x;
                best = i;
            }
        }
        Some(best)
    }
}
