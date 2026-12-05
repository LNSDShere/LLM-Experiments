//! WU7 ULTIMATE LIMITS TEST — pushes the Rust neural system to its absolute
//! limits and renders the frontier-capability verdict.
//!
//! U0 hardware audit
//! U1 peak compute: GEMM sweep + matvec (decode) sweep
//! U2 training throughput ramp: GRU & transformer d=128..2048 (+ long-context)
//! U3 memory ceilings: max trainable d, max runnable d, KV-cache wall
//! U4 decode wall: batch-1 tok/s vs width
//! U5 frontier extrapolation + VERDICT
use lns_core::adam::Adam;
use lns_core::gru::{tm_targets, Gru};
use lns_core::mat::{matvec_rows, Mat};
use lns_core::rng::PcG64;
use lns_core::transformer::Tf;
use lns_core::util::{args_map, peak_rss_mb, rss_mb, write_json, Stopwatch, ParamStore};

const LOGS: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/logs");

fn bench<F: FnMut()>(mut f: F, iters: usize) -> f64 {
    f();
    let sw = Stopwatch::start();
    for _ in 0..iters {
        f();
    }
    sw.lap() / iters as f64
}

fn synth_gru(rng: &mut PcG64, d: usize) -> Gru {
    let lim = (6.0f64 / (2.0 * d as f64)).sqrt();
    let lim2 = (6.0f64 / (d as f64 + 256.0)).sqrt();
    let mut mats: Vec<Mat> = Vec::new();
    let mut u = |scale: f64, n: usize| -> Vec<f32> {
        (0..n).map(|_| (rng.next_double() * 2.0 - 1.0) as f32 * scale as f32).collect()
    };
    mats.push(Mat::from_vec(256, d, u(0.05, 256 * d)));
    for _ in 0..3 {
        mats.push(Mat::from_vec(d, d, u(lim, d * d)));
        mats.push(Mat::zeros(1, d));
    }
    for _ in 0..3 {
        mats.push(Mat::from_vec(d, d, u(lim, d * d)));
        mats.push(Mat::zeros(1, d));
    }
    mats.push(Mat::from_vec(256, d, u(lim2, 256 * d)));
    mats.push(Mat::zeros(1, 256));
    let names: Vec<String> = lns_core::gru::GRU_NAMES.iter().map(|s| s.to_string()).collect();
    lns_core::gru::gru_from_mats_public(&names, mats)
}

fn synth_tf(rng: &mut PcG64, d: usize, n_ctx: usize) -> Tf {
    let mut ps = ParamStore { names: Vec::new(), mats: Vec::new() };
    let mut u = |scale: f64, n: usize| -> Vec<f32> {
        (0..n).map(|_| (rng.next_double() * 2.0 - 1.0) as f32 * scale as f32).collect()
    };
    let ff = d;
    let mut push = |ps: &mut ParamStore, n: &str, r: usize, c: usize, v: Vec<f32>| {
        ps.names.push(n.into());
        ps.mats.push(Mat::from_vec(r, c, v));
    };
    push(&mut ps, "E", 256, d, u(0.02, 256 * d));
    push(&mut ps, "g1", 1, d, vec![1.0; d]);
    push(&mut ps, "b1", 1, d, vec![0.0; d]);
    push(&mut ps, "Wqkv", d, 3 * d, u(0.02, d * 3 * d));
    push(&mut ps, "bqkv", 1, 3 * d, vec![0.0; 3 * d]);
    push(&mut ps, "Wo", d, d, u(0.014, d * d));
    push(&mut ps, "bo", 1, d, vec![0.0; d]);
    push(&mut ps, "g2", 1, d, vec![1.0; d]);
    push(&mut ps, "b2", 1, d, vec![0.0; d]);
    push(&mut ps, "W1", d, ff, u(0.02, d * ff));
    push(&mut ps, "bf1", 1, ff, vec![0.0; ff]);
    push(&mut ps, "W2", ff, d, u(0.014, ff * d));
    push(&mut ps, "bf2", 1, d, vec![0.0; d]);
    push(&mut ps, "Wh", d, 256, u(0.02, d * 256));
    push(&mut ps, "bh", 1, 256, vec![0.0; 256]);
    Tf {
        p: ps,
        d,
        nh: 4,
        ff,
        n_ctx,
        dh: d / 4,
        pos: lns_core::transformer::sinusoidal_table(n_ctx, d),
    }
}

fn gru_step_flops(d: usize, b: usize, t: usize) -> f64 {
    // forward MACs/token: 6d^2 (gates) + 256d (head); backward ~2x forward; adam ~small
    let macs_fwd = b as f64 * t as f64 * (6.0 * d as f64 * d as f64 + 256.0 * d as f64);
    (macs_fwd * 3.0) * 2.0 // fwd + bwd(~2x) , x2 for mul+add
}

fn main() {
    let _args = args_map();
    let mut report = serde_json::Map::new();
    let mut rng = PcG64::new(20261205);

    // ---------------- U0 hardware ----------------
    let nproc = std::fs::read_to_string("/proc/cpuinfo").map(|s| s.lines().filter(|l| l.starts_with("processor")).count()).unwrap_or(0);
    let cpu = std::fs::read_to_string("/proc/cpuinfo").unwrap_or_default().lines().find(|l| l.starts_with("model name")).map(|l| l.split(':').nth(1).unwrap_or("").trim().to_string()).unwrap_or_default();
    let meminfo = std::fs::read_to_string("/proc/meminfo").unwrap_or_default();
    let memtotal_mb = meminfo.lines().find(|l| l.starts_with("MemTotal")).and_then(|l| l.split_whitespace().nth(1).map(|x| x.parse::<f64>().unwrap_or(0.0) / 1024.0)).unwrap_or(0.0);
    let avail_mb = meminfo.lines().find(|l| l.starts_with("MemAvailable")).and_then(|l| l.split_whitespace().nth(1).map(|x| x.parse::<f64>().unwrap_or(0.0) / 1024.0)).unwrap_or(0.0);
    println!("=== U0 hardware: {nproc} cores | {cpu} | total {memtotal_mb:.0} MB | avail {avail_mb:.0} MB ===");
    let usable_mb = (memtotal_mb - 400.0).max(1000.0); // leave OS headroom
    report.insert("hardware".into(), serde_json::json!({
        "cores": nproc, "cpu": cpu, "mem_total_mb": memtotal_mb, "mem_available_mb": avail_mb,
        "usable_training_budget_mb": usable_mb,
    }));

    // ---------------- U1 peak compute ----------------
    println!("=== U1 peak compute ===");
    let mut gemm_rows = Vec::new();
    let mut best_gflops = 0.0f64;
    for &m in &[128usize, 256, 512, 1024, 2048, 4096] {
        let a = Mat::from_vec(m, m, (0..m * m).map(|i| ((i * 7) % 13) as f32 * 0.01 - 0.06).collect());
        let bb2 = a.clone();
        let iters = (3.0e10 / (m as f64 * m as f64 * m as f64)).ceil().max(3.0) as usize;
        let tt = bench(|| {
            let _ = a.mul_nn(&bb2);
        }, iters);
        let gf = 2.0 * (m * m * m) as f64 / tt / 1e9;
        best_gflops = best_gflops.max(gf);
        println!("  sgemm {m:5}x{m:5}x{m:5}: {:8.2} ms  {:7.1} GFLOPS", tt * 1e3, gf);
        gemm_rows.push(serde_json::json!({"m": m, "ms": tt * 1e3, "gflops": gf}));
    }
    let mut mv_rows = Vec::new();
    let mut best_mv_gbps = 0.0f64;
    for &k in &[128usize, 512, 1024, 2048, 4096] {
        let w = Mat::from_vec(k, k, (0..k * k).map(|i| ((i * 7) % 13) as f32 * 0.01 - 0.06).collect());
        let x = vec![0.5f32; k];
        let mut o = vec![0.0f32; k];
        let zero = vec![0.0f32; k];
        let tt = bench(|| {
            matvec_rows(&w, &x, &zero, &mut o);
        }, (2.0e9 / (k * k) as f64).ceil().max(10.0) as usize);
        let gbps = (((k * k) as f64 + 2.0 * k as f64) * 4.0) / tt / 1e9;
        best_mv_gbps = best_mv_gbps.max(gbps);
        let gf = 2.0 * (k * k) as f64 / tt / 1e9;
        println!("  matvec {k:5}x{k:5}: {:8.2} us  {:6.1} GFLOPS  {:6.1} GB/s", tt * 1e6, gf, gbps);
        mv_rows.push(serde_json::json!({"k": k, "us": tt * 1e6, "gflops": gf, "gbps": gbps}));
    }
    report.insert("u1_gemm_sweep".into(), serde_json::json!(gemm_rows));
    report.insert("u1_matvec_sweep".into(), serde_json::json!(mv_rows));
    report.insert("u1_best_gflops".into(), serde_json::json!(best_gflops));
    report.insert("u1_best_matvec_gbps".into(), serde_json::json!(best_mv_gbps));
    println!("  => sustained peak {:.1} GFLOPS (sgemm) | matvec bandwidth {:.1} GB/s", best_gflops, best_mv_gbps);

    // ---------------- U2 training ramp ----------------
    println!("=== U2 training throughput ramp (B=16, T=64) ===");
    let (batch, seq) = (16usize, 64usize);
    let xb: Vec<u8> = (0..batch * seq).map(|i| ((i * 31) % 256) as u8).collect();
    let tbv: Vec<u8> = (0..batch * seq).map(|i| ((i * 31 + 7) % 256) as u8).collect();
    let targets = tm_targets(&tbv, batch, seq);
    let mut gru_rows = Vec::new();
    for &d in &[128usize, 256, 512, 1024, 2048] {
        let mut g = synth_gru(&mut rng, d);
        let mut opt = Adam::new(&g.p.mats, 1e-3);
        let iters = if d >= 1024 { 2 } else { 4 };
        let tt = bench(|| {
            let mut act = g.forward(&xb, batch, seq);
            let (_l, dl) = act.logits.softmax_xent(&targets);
            let grads = g.backward(&act, &xb, &dl);
            opt.step(&mut g.p.mats, &grads);
            g.refresh_derived();
        }, iters);
        let tps = (batch * seq) as f64 / tt;
        let gf = gru_step_flops(d, batch, seq) / tt / 1e9;
        let pbytes = g.p.n_params() * 16; // p+g+m+v f32
        println!(
            "  GRU d={d:5}: {:8.2} ms/step  {:9.0} tok/s  {:6.1} GFLOPS eff  train-RAM {:7.1} MB",
            tt * 1e3, tps, gf, pbytes as f64 / 1e6
        );
        gru_rows.push(serde_json::json!({"d": d, "ms_per_step": tt * 1e3, "tok_per_s": tps, "gflops_eff": gf, "train_ram_mb": pbytes as f64 / 1e6}));
    }
    report.insert("u2_gru_ramp".into(), serde_json::json!(gru_rows));

    let mut tf_rows = Vec::new();
    for &d in &[128usize, 256, 512, 1024] {
        let mut g = synth_tf(&mut rng, d, seq);
        let mut opt = Adam::new(&g.p.mats, 1e-3);
        let iters = if d >= 1024 { 2 } else { 4 };
        let tt = bench(|| {
            let mut act = g.forward(&xb, batch, seq).unwrap();
            let targets_b: Vec<usize> = tbv.iter().map(|&x| x as usize).collect();
            let (_l, dl) = act.logits.softmax_xent(&targets_b);
            let grads = g.backward(&act, &xb, &dl);
            opt.step(&mut g.p.mats, &grads);
        }, iters);
        let tps = (batch * seq) as f64 / tt;
        println!(
            "  TF  d={d:5}: {:8.2} ms/step  {:9.0} tok/s   rss {:.0} MB",
            tt * 1e3, tps, rss_mb()
        );
        tf_rows.push(serde_json::json!({"d": d, "ms_per_step": tt * 1e3, "tok_per_s": tps}));
    }
    report.insert("u2_tf_ramp".into(), serde_json::json!(tf_rows));

    // long-context training (GRU shines)
    let mut long_rows = Vec::new();
    for &(d, b, t) in &[(128usize, 8usize, 1024usize), (512usize, 8, 1024), (128, 1, 16384), (1024, 1, 8192)] {
        let mut g = synth_gru(&mut rng, d);
        let mut opt = Adam::new(&g.p.mats, 1e-3);
        let xb2: Vec<u8> = (0..b * t).map(|i| ((i * 31) % 256) as u8).collect();
        let tb2: Vec<u8> = (0..b * t).map(|i| ((i * 31 + 7) % 256) as u8).collect();
        let tg2 = tm_targets(&tb2, b, t);
        let iters = if b * t >= 8192 { 2 } else { 3 };
        let tt = bench(|| {
            let mut act = g.forward(&xb2, b, t);
            let (_l, dl) = act.logits.softmax_xent(&tg2);
            let grads = g.backward(&act, &xb2, &dl);
            opt.step(&mut g.p.mats, &grads);
            g.refresh_derived();
        }, iters);
        let tps = (b * t) as f64 / tt;
        println!("  GRU d={d:5} B={b} T={t:6}: {:8.2} ms/step  {:9.0} tok/s", tt * 1e3, tps);
        long_rows.push(serde_json::json!({"d": d, "b": b, "t": t, "ms_per_step": tt * 1e3, "tok_per_s": tps}));
    }
    report.insert("u2_gru_long_context".into(), serde_json::json!(long_rows));

    // ---------------- U3 memory ceilings ----------------
    println!("=== U3 memory ceilings ===");
    // GRU: params P(d) = 256d + 6d^2 + 4d + 256d + 256 + d*??; f32 training = 16 B/param + activations
    let mut max_d_train = 0usize;
    for d in (128..=8192).step_by(64) {
        let params = (6.0 * (d * d) as f64) + (512.0 * d as f64) + 256.0;
        let train_bytes = params * 16.0 + (batch * seq) as f64 * (12.0 * d as f64 + 3.0 * d as f64 + 256.0 + 64.0) * 4.0;
        if train_bytes <= usable_mb * 1e6 {
            max_d_train = d;
        } else {
            break;
        }
    }
    let mut max_d_run = 0usize;
    for d in (128..=16384).step_by(128) {
        let params = (6.0 * (d * d) as f64) + (512.0 * d as f64) + 256.0;
        if params * 4.0 <= usable_mb * 1e6 {
            max_d_run = d;
        } else {
            break;
        }
    }
    // verify the ceiling with a representative large model (full-size step
    // would take ~10 min; d<=2048 exercises the identical 16B/param regime)
    let d_verify = max_d_train.min(2048);
    let mut g = synth_gru(&mut rng, d_verify);
    let mut opt = Adam::new(&g.p.mats, 1e-3);
    let mut act = g.forward(&xb, batch, seq);
    let (_l, dl) = act.logits.softmax_xent(&targets);
    let grads = g.backward(&act, &xb, &dl);
    opt.step(&mut g.p.mats, &grads);
    g.refresh_derived();
    let verified_rss = peak_rss_mb();
    println!(
        "  GRU: max TRAINABLE d = {max_d_train} ({:.1} M params, analytic 16B/param ceiling) — verified at d={d_verify} ({} params), peakRSS {:.0} MB",
        (6.0 * (max_d_train * max_d_train) as f64 + 512.0 * max_d_train as f64) / 1e6,
        g.p.n_params(),
        verified_rss
    );
    println!(
        "  GRU: max RUNNABLE (fp32, batch-1) d = {max_d_run} ({:.1} M params, {:.2} GB weights)",
        (6.0 * (max_d_run * max_d_run) as f64 + 512.0 * max_d_run as f64) / 1e6,
        (6.0 * (max_d_run * max_d_run) as f64 + 512.0 * max_d_run as f64) * 4.0 / 1e9
    );
    // transformer memory: attention T^2 wall at d=512, B=1
    let mut tf_wall = serde_json::Map::new();
    for &t in &[4096usize, 8192, 16384, 32768] {
        let cells = 4usize * t * t; // H*T*T for B=1
        let gb = cells as f64 * 4.0 / 1e9;
        tf_wall.insert(format!("T{t}").into(), serde_json::json!(gb));
        println!("  TF attention buffer @B=1,T={t}: {gb:.2} GB ({})", if gb * 1e9 > usable_mb * 1e6 { "OVER RAM" } else { "fits" });
    }
    report.insert("u3_gru_max_train_d".into(), serde_json::json!(max_d_train));
    report.insert("u3_gru_max_train_params".into(), serde_json::json!(g.p.n_params()));
    report.insert("u3_verified_rss_mb".into(), serde_json::json!(verified_rss));
    report.insert("u3_gru_max_run_d".into(), serde_json::json!(max_d_run));
    report.insert("u3_tf_att_gb".into(), serde_json::Value::Object(tf_wall));

    // ---------------- U4 decode wall ----------------
    println!("=== U4 decode wall (batch-1, step() incl head) ===");
    let mut dec_rows = Vec::new();
    for &d in &[128usize, 256, 512, 1024, 2048, 4096] {
        let mut g = synth_gru(&mut rng, d);
        let mut h = vec![0.0f32; d];
        let mut logits = vec![0.0f32; 256];
        let tt = bench(|| {
            h = g.step(97, &h, &mut logits);
        }, 2000);
        let tps = 1.0 / tt;
        println!("  GRU d={d:5}: {:8.1} us/tok  {:9.0} tok/s", tt * 1e6, tps);
        dec_rows.push(serde_json::json!({"d": d, "us_per_tok": tt * 1e6, "tok_per_s": tps}));
    }
    report.insert("u4_gru_decode_ramp".into(), serde_json::json!(dec_rows));

    // ---------------- U5 frontier extrapolation + VERDICT ----------------
    println!("=== U5 frontier extrapolation ===");
    // effective training GFLOPS measured on the real d=128 GRU race workload:
    let step_flops_d128 = gru_step_flops(128, 16, 64);
    let d128_row = &gru_rows[0];
    let eff_gflops = d128_row["gflops_eff"].as_f64().unwrap();
    let util = eff_gflops / best_gflops;
    println!(
        "  sustained sgemm peak {:.1} GFLOPS | real-training effective {:.1} GFLOPS ({:.1}% utilization)",
        best_gflops, eff_gflops, util * 100.0
    );
    let mut rows = Vec::new();
    for &(name, n) in &[
        ("GPT-2-small", 124e6f64),
        ("GPT-2-medium", 355e6),
        ("GPT-2-xl", 1.5e9),
        ("7B (Llama-2-class)", 7e9),
        ("70B (Llama-2-70B)", 70e9),
        ("~400B (frontier)", 400e9),
    ] {
        let tokens = 20.0 * n;
        let flops = 6.0 * n * tokens;
        let days = flops / (best_gflops * 1e9 * util) / 86400.0;
        let train_ram = 16.0 * n / 1e9;
        let weights_gb = 4.0 * n / 1e9;
        rows.push(serde_json::json!({
            "model": name, "params": n, "chinchilla_tokens": tokens,
            "training_flops": flops, "train_days_at_this_machine": days,
            "train_ram_gb": train_ram, "weights_fp32_gb": weights_gb,
            "trainable_here": train_ram <= usable_mb / 1024.0,
            "runnable_here_fp32": weights_gb <= usable_mb / 1024.0,
        }));
        println!(
            "  {:18} {:>9.0e} params: train {:>10.0} tokens = {:>9.3e} FLOPs => {:>10.0} days here | trainRAM {:6.1} GB | weights {:6.1} GB",
            name, n, tokens, flops, days, train_ram, weights_gb
        );
    }
    report.insert("u5_frontier_table".into(), serde_json::json!(rows));
    report.insert("u5_sustained_gflops".into(), serde_json::json!(best_gflops));
    report.insert("u5_effective_gflops".into(), serde_json::json!(eff_gflops));
    report.insert("u5_utilization".into(), serde_json::json!(util));

    // what CAN be trained here: 30-day FLOP budget at effective GFLOPS
    let budget30 = 30.0 * 86400.0 * eff_gflops * 1e9;
    let n30 = (budget30 / 120.0).sqrt(); // Chinchilla: 6*N*(20N) = 120 N^2 -> N = sqrt(budget/120)
    let budget_year = 365.0 * 86400.0 * eff_gflops * 1e9;
    let n_year = (budget_year / 120.0).sqrt();
    println!(
        "  TRAINABLE HERE: ~{:.1} M params Chinchilla-optimal in 30 days; ~{:.0} M params in 1 year of continuous compute",
        n30 / 1e6, n_year / 1e6
    );
    report.insert("u5_trainable_30d_params".into(), serde_json::json!(n30));
    report.insert("u5_trainable_1y_params".into(), serde_json::json!(n_year));

    // biggest runnable model decode speed estimate from measured bandwidth
    let bytes_per_tok = 4.0 * (6.0 * (max_d_run * max_d_run) as f64 + 512.0 * max_d_run as f64);
    let tok_s_bw = best_mv_gbps * 1e9 / bytes_per_tok;
    println!(
        "  RUNNABLE HERE: GRU d={max_d_run} (~{:.0} M params) at ~{:.0} tok/s (bandwidth model {:.1} GB/s)",
        (6.0 * (max_d_run * max_d_run) as f64 + 512.0 * max_d_run as f64) / 1e6,
        tok_s_bw, best_mv_gbps
    );
    report.insert("u5_runnable_tok_per_s".into(), serde_json::json!(tok_s_bw));

    write_json(&format!("{LOGS}/ultimate_report.json"), &serde_json::Value::Object(report));
    println!("saved logs/ultimate_report.json");
}
