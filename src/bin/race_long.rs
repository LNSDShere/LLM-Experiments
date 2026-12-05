//! WU7 E2 — PUSH-TO-LIMITS long-context training race, pure Rust.
//! Configs mirror wu6_stress/bench_long.py exactly.
use lns_core::adam::Adam;
use lns_core::gru::{tm_targets, Gru};
use lns_core::rng::PcG64;
use lns_core::transformer::Tf;
use lns_core::util::{args_map, peak_rss_mb, rss_mb, write_json, Stopwatch};

const DATA: &str = "/home/z/my-project/wu5/lns1/corpus";
const PARAMS: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/testdata/params");
const LOGS: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/logs");

fn config(name: &str) -> (usize, usize, usize) {
    match name {
        "L1" => (1024, 8, 64),
        "L2" => (4096, 2, 16),
        "L2F" => (2048, 4, 32),
        "L3" => (16384, 1, 32),
        "L4" => (8192, 1, 8),
        _ => panic!("config"),
    }
}

fn main() {
    let args = args_map();
    let cfg = args.get("config").cloned().unwrap_or_else(|| "L1".into());
    let arm = args.get("arm").cloned().unwrap_or_else(|| "gru128".into());
    let seed: u64 = args.get("seed").map(|s| s.parse().unwrap()).unwrap_or(1234);
    let (t, b, steps) = config(&cfg);
    let lr = 1e-3;

    let train = std::fs::read(format!("{DATA}/train.txt")).expect("train.txt");
    let val = std::fs::read(format!("{DATA}/val.txt")).expect("val.txt");
    let test = std::fs::read(format!("{DATA}/test.txt")).expect("test.txt");
    let n_train = train.len();

    let sw = Stopwatch::start();
    let mut curve: Vec<(usize, f64, usize, f64)> = Vec::new();
    let mut tokens = 0usize;
    let mut rng = PcG64::default_rng(seed + 1);
    let mut offs = vec![0u64; b];
    let mut win = vec![0u8; b * (t + 1)];
    let mut oom: Option<String> = None;
    let mut loss = 0.0f64;

    match arm.as_str() {
        "gru128" => {
            let mut g = Gru::new(&format!("{PARAMS}/inits/gru128_s1234"));
            let mut opt = Adam::new(&g.p.mats, lr);
            let mut xb = vec![0u8; b * t];
            let mut tb = vec![0u8; b * t];
            for step in 1..=steps {
                rng.integers_fill((n_train - t - 1) as u64, b, &mut offs);
                for (i, &o) in offs.iter().enumerate() {
                    for j in 0..=t {
                        win[i * (t + 1) + j] = train[o as usize + j];
                    }
                    for j in 0..t {
                        xb[i * t + j] = win[i * (t + 1) + j];
                        tb[i * t + j] = win[i * (t + 1) + j + 1];
                    }
                }
                let mut act = g.forward(&xb, b, t);
                let targets = tm_targets(&tb, b, t);
                let (l, dl) = act.logits.softmax_xent(&targets);
                loss = l;
                let grads = g.backward(&act, &xb, &dl);
                opt.step(&mut g.p.mats, &grads);
                g.refresh_derived();
                tokens += b * t;
                curve.push((step, loss, tokens, sw.lap()));
                if step % 10 == 0 || step == 1 || step == steps {
                    println!(
                        "  step {step:4}  loss {loss:.4} nats/B  {:8.0} tok/s  {:7.1}s rss {:.0}MB",
                        tokens as f64 / sw.lap(),
                        sw.lap(),
                        rss_mb()
                    );
                }
            }
            let (gv, _) = g.stream_nll(&val[..16384.min(val.len())]);
            let (gt, _) = g.stream_nll(&test[..16384.min(test.len())]);
            let res = serde_json::json!({
                "config": cfg, "arm": arm, "T": t, "B": b, "steps": steps, "impl": "rust",
                "params": g.p.n_params(), "tokens_trained": tokens,
                "train_wall_s": sw.lap(), "train_tokens_per_sec": tokens as f64 / sw.lap(),
                "final_window_loss_nats": loss,
                "val_nats": gv, "test_nats": gt, "OOM": false,
                "peak_rss_mb": peak_rss_mb(), "loss_curve": curve,
            });
            write_json(&format!("{LOGS}/E2_{cfg}_{arm}_s{seed}_rust.json"), &res);
            println!(
                "E2 {cfg} {arm} rust: wall {:.2}s  {:.0} tok/s  val {:.4}  peakRSS {:.0}MB",
                sw.lap(), tokens as f64 / sw.lap(), gv, peak_rss_mb()
            );
        }
        "transformer" => {
            let mut g = Tf::new(&format!("{PARAMS}/inits/transformer64_s1234"), t);
            let params_n = g.p.n_params();
            let mut opt = Adam::new(&g.p.mats, lr);
            let xb: Vec<u8> = vec![0u8; b * t];
            let mut tb = vec![0u8; b * t];
            let mut xb = xb;
            for step in 1..=steps {
                rng.integers_fill((n_train - t - 1) as u64, b, &mut offs);
                for (i, &o) in offs.iter().enumerate() {
                    for j in 0..=t {
                        win[i * (t + 1) + j] = train[o as usize + j];
                    }
                    for j in 0..t {
                        xb[i * t + j] = win[i * (t + 1) + j];
                        tb[i * t + j] = win[i * (t + 1) + j + 1];
                    }
                }
                let mut act = match g.forward(&xb, b, t) {
                    Ok(a) => a,
                    Err(e) => {
                        oom = Some(e);
                        break;
                    }
                };
                let targets: Vec<usize> = tb.iter().map(|&x| x as usize).collect();
                let (l, dl) = act.logits.softmax_xent(&targets);
                loss = l;
                let grads = g.backward(&act, &xb, &dl);
                opt.step(&mut g.p.mats, &grads);
                tokens += b * t;
                curve.push((step, loss, tokens, sw.lap()));
                if step % 10 == 0 || step == 1 || step == steps {
                    println!(
                        "  step {step:4}  loss {loss:.4} nats/B  {:8.0} tok/s  {:7.1}s rss {:.0}MB",
                        tokens as f64 / sw.lap(),
                        sw.lap(),
                        rss_mb()
                    );
                }
            }
            if let Some(e) = oom {
                let res = serde_json::json!({
                    "config": cfg, "arm": arm, "T": t, "B": b, "steps_planned": steps,
                    "steps_completed": curve.len(), "tokens_trained": tokens,
                    "OOM": true, "wall_s_to_oom": sw.lap(), "rss_mb": rss_mb(),
                    "peak_rss_mb": peak_rss_mb(), "loss_curve": curve, "note": e,
                });
                write_json(&format!("{LOGS}/E2_{cfg}_{arm}_s{seed}_rust.json"), &res);
                println!("*** {cfg} {arm} rust: memory wall at step {} — recorded ***", curve.len());
                return;
            }
            let (gv, _) = g.stream_nll_windowed(&val[..65536.min(val.len())]);
            let (gt, _) = g.stream_nll_windowed(&test[..65536.min(test.len())]);
            let res = serde_json::json!({
                "config": cfg, "arm": arm, "T": t, "B": b, "steps": steps, "impl": "rust",
                "params": params_n, "tokens_trained": tokens,
                "train_wall_s": sw.lap(), "train_tokens_per_sec": tokens as f64 / sw.lap(),
                "final_window_loss_nats": loss,
                "val_nats": gv, "test_nats": gt, "OOM": false,
                "peak_rss_mb": peak_rss_mb(), "loss_curve": curve,
            });
            write_json(&format!("{LOGS}/E2_{cfg}_{arm}_s{seed}_rust.json"), &res);
            println!(
                "E2 {cfg} {arm} rust: wall {:.2}s  {:.0} tok/s  val {:.4}  peakRSS {:.0}MB",
                sw.lap(), tokens as f64 / sw.lap(), gv, peak_rss_mb()
            );
        }
        _ => panic!("arm"),
    }
}
