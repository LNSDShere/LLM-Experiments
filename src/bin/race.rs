//! WU7 E1 — TRAINING RACE at the frozen LNS-1 budget, pure Rust.
//! Protocol identical to wu6_stress/bench_race.py: 2000 steps, B=16, T=64,
//! Adam lr 1e-3 clip 1.0, identical window stream (parity-proven RNG),
//! GRU = streaming eval, TF = chunked-window eval.
use lns_core::adam::Adam;
use lns_core::gru::{tm_targets, Gru};
use lns_core::rng::PcG64;
use lns_core::transformer::Tf;
use lns_core::util::{args_map, peak_rss_mb, write_json, Stopwatch};

const DATA: &str = "/home/z/my-project/wu5/lns1/corpus";
const PARAMS: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/testdata/params");
const LOGS: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/logs");

fn main() {
    let args = args_map();
    let arm = args.get("arm").cloned().unwrap_or_else(|| "gru128".into());
    let seed: u64 = args.get("seed").map(|s| s.parse().unwrap()).unwrap_or(1234);
    let steps: usize = args.get("steps").map(|s| s.parse().unwrap()).unwrap_or(2000);
    let batch = 16usize;
    let seq = 64usize;
    let lr = 1e-3;

    let train = std::fs::read(format!("{DATA}/train.txt")).expect("train.txt");
    let val = std::fs::read(format!("{DATA}/val.txt")).expect("val.txt");
    let test = std::fs::read(format!("{DATA}/test.txt")).expect("test.txt");
    let n_train = train.len();

    let sw = Stopwatch::start();
    let mut curve: Vec<(usize, f64, usize, f64)> = Vec::new();
    let mut tokens = 0usize;

    // shared window stream (identical to python bench_race.py)
    let mut rng = PcG64::default_rng(seed + 1);
    let mut offs = vec![0u64; batch];
    let mut win = vec![0u8; batch * (seq + 1)];
    let mut xb = vec![0u8; batch * seq];
    let mut tb = vec![0u8; batch * seq];
    let next_window = |rng: &mut PcG64,
                       train: &[u8],
                       offs: &mut [u64],
                       win: &mut [u8],
                       xb: &mut [u8],
                       tb: &mut [u8]| {
        rng.integers_fill((n_train - seq - 1) as u64, batch, offs);
        for (i, &o) in offs.iter().enumerate() {
            for j in 0..=seq {
                win[i * (seq + 1) + j] = train[o as usize + j];
            }
            for j in 0..seq {
                xb[i * seq + j] = win[i * (seq + 1) + j];
                tb[i * seq + j] = win[i * (seq + 1) + j + 1];
            }
        }
    };

    match arm.as_str() {
        "gru128" => {
            let mut g = Gru::new(&format!("{PARAMS}/inits/gru128_s1234"));
            let mut opt = Adam::new(&g.p.mats, lr);
            let mut loss = 0.0f64;
            for step in 1..=steps {
                next_window(&mut rng, &train, &mut offs, &mut win, &mut xb, &mut tb);
                let mut act = g.forward(&xb, batch, seq);
                let targets = tm_targets(&tb, batch, seq);
                let (l, dl) = act.logits.softmax_xent(&targets);
                loss = l;
                let grads = g.backward(&act, &xb, &dl);
                opt.step(&mut g.p.mats, &grads);
                g.refresh_derived();
                tokens += batch * seq;
                if step % 20 == 0 || step == 1 {
                    curve.push((step, loss, tokens, sw.lap()));
                    if step % 200 == 0 || step == 1 {
                        println!(
                            "  step {step:5}  loss {loss:.4} nats/B  {:8.0} tok/s  {:7.1}s",
                            tokens as f64 / sw.lap(),
                            sw.lap()
                        );
                    }
                }
            }
            g.save(&format!("{LOGS}/E1_gru128_s{seed}_rust"));
            let (gv, _) = g.stream_nll(&val);
            let (gt, _) = g.stream_nll(&test);
            let res = serde_json::json!({
                "arm": "gru128", "seed": seed, "impl": "rust",
                "params": g.p.n_params(), "steps": steps, "batch": batch, "seq": seq,
                "tokens_trained": tokens, "train_wall_s": sw.lap(),
                "train_tokens_per_sec": tokens as f64 / sw.lap(),
                "final_window_loss_nats": loss,
                "val_nats": gv, "test_nats": gt,
                "peak_rss_mb": peak_rss_mb(),
                "loss_curve": curve,
            });
            write_json(&format!("{LOGS}/E1_gru128_s{seed}_rust.json"), &res);
            println!(
                "E1 gru128 rust: wall {:.2}s  {:.0} tok/s  val {:.4}  test {:.4}  rss {:.0}MB",
                sw.lap(),
                tokens as f64 / sw.lap(),
                gv,
                gt,
                peak_rss_mb()
            );
        }
        "transformer" => {
            let mut g = Tf::new(&format!("{PARAMS}/inits/transformer64_s1234"), seq);
            let params_n = g.p.n_params();
            let mut opt = Adam::new(&g.p.mats, lr);
            let mut loss = 0.0f64;
            for step in 1..=steps {
                next_window(&mut rng, &train, &mut offs, &mut win, &mut xb, &mut tb);
                let mut act = g.forward(&xb, batch, seq).expect("tf forward");
                let targets: Vec<usize> = tb.iter().map(|&x| x as usize).collect();
                let (l, dl) = act.logits.softmax_xent(&targets);
                loss = l;
                let grads = g.backward(&act, &xb, &dl);
                opt.step(&mut g.p.mats, &grads);
                tokens += batch * seq;
                if step % 20 == 0 || step == 1 {
                    curve.push((step, loss, tokens, sw.lap()));
                    if step % 200 == 0 || step == 1 {
                        println!(
                            "  step {step:5}  loss {loss:.4} nats/B  {:8.0} tok/s  {:7.1}s",
                            tokens as f64 / sw.lap(),
                            sw.lap()
                        );
                    }
                }
            }
            g.save(&format!("{LOGS}/E1_transformer_s{seed}_rust"));
            let (gv, _) = g.stream_nll_windowed(&val);
            let (gt, _) = g.stream_nll_windowed(&test);
            let res = serde_json::json!({
                "arm": "transformer", "seed": seed, "impl": "rust",
                "params": params_n, "steps": steps, "batch": batch, "seq": seq,
                "tokens_trained": tokens, "train_wall_s": sw.lap(),
                "train_tokens_per_sec": tokens as f64 / sw.lap(),
                "final_window_loss_nats": loss,
                "val_nats": gv, "test_nats": gt,
                "peak_rss_mb": peak_rss_mb(),
                "loss_curve": curve,
            });
            write_json(&format!("{LOGS}/E1_transformer_s{seed}_rust.json"), &res);
            println!(
                "E1 transformer rust: wall {:.2}s  {:.0} tok/s  val {:.4}  test {:.4}  rss {:.0}MB",
                sw.lap(),
                tokens as f64 / sw.lap(),
                gv,
                gt,
                peak_rss_mb()
            );
        }
        _ => panic!("unknown arm {arm}"),
    }
}
