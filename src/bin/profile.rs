//! WU7 E4 — NEXT-BOTTLENECK ATTRIBUTION, pure Rust.
//! Mirrors wu6_stress/profile_bottleneck.py:
//!   1. batch scaling (1/8/64/256 decode; 16/64/256 train) — is the workload
//!      launch-bound or math-bound?
//!   2. calibrated math floor (tiny matvec + large GEMM GFLOPS) and the
//!      overhead share of each real workload vs that floor.
use lns_core::adam::Adam;
use lns_core::gru::{tm_targets, Gru};
use lns_core::mat::{matvec_rows, Mat};
use lns_core::rng::PcG64;
use lns_core::transformer::Tf;
use lns_core::util::{args_map, write_json, Stopwatch, ParamStore};

const DATA: &str = "/home/z/my-project/wu5/lns1/corpus";
const PARAMS: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/testdata/params");
const LOGS: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/logs");

fn bench<F: FnMut()>(mut f: F, iters: usize) -> f64 {
    f(); // warmup
    let sw = Stopwatch::start();
    for _ in 0..iters {
        f();
    }
    sw.lap() / iters as f64
}

fn main() {
    let _args = args_map();
    let train = std::fs::read(format!("{DATA}/train.txt")).expect("train.txt");
    let n = train.len();
    let mut out = serde_json::Map::new();

    // ---- calibration: math floor ----
    let x128 = Mat::from_vec(1, 128, (0..128).map(|i| ((i * 7) % 13) as f32 * 0.1 - 0.5).collect());
    let w128 = Mat::from_vec(128, 128, (0..128 * 128).map(|i| ((i * 13) % 17) as f32 * 0.05 - 0.4).collect());
    let t_vec = bench(
        || {
            let mut o = vec![0.0f32; 128];
            matvec_rows(&w128, x128.row(0), &[0.0; 128], &mut o);
        },
        20000,
    );
    let gflops_vec = (2.0 * 128.0 * 128.0) / t_vec / 1e9;

    let xg = Mat::from_vec(2048, 128, (0..2048 * 128).map(|i| ((i * 7) % 13) as f32 * 0.1 - 0.5).collect());
    let wg = Mat::from_vec(128, 384, (0..128 * 384).map(|i| ((i * 13) % 17) as f32 * 0.05 - 0.4).collect());
    let t_gemm = bench(|| {
        let _ = xg.mul_nn(&wg);
    }, 200);
    let gflops_gemm = (2.0 * 2048.0 * 128.0 * 384.0) / t_gemm / 1e9;
    out.insert(
        "calibration".into(),
        serde_json::json!({
            "tiny_matvec_128x128_us": t_vec * 1e6,
            "effective_gflops_tiny_matvec": gflops_vec,
            "gemm_2048x128x384_us": t_gemm * 1e6,
            "effective_gflops_large_gemm": gflops_gemm,
        }),
    );
    println!(
        "calibration: tiny 128x128 matvec {:.2} us ({:.2} GFLOPS) | 2048x128x384 GEMM {:.0} us ({:.1} GFLOPS)",
        t_vec * 1e6,
        gflops_vec,
        t_gemm * 1e6,
        gflops_gemm
    );

    let gru = Gru::new(&format!("{PARAMS}/ckpts/gru128_s1234"));
    let mut rng = PcG64::new(99);

    // ---- gru decode batch scaling (batched single-token step) ----
    let mut rows = Vec::new();
    for &bb in &[1usize, 8, 64, 256] {
        let idx: Vec<usize> = vec![101; bb];
        let bb_v = bb as f64;
        let t = bench(
            || {
                let mut x = Mat::zeros(bb, 128);
                for (i, &ix) in idx.iter().enumerate() {
                    x.row_mut(i).copy_from_slice(gru.p.get("E").row(ix));
                }
                let mut h = Mat::zeros(bb, 128);
                let mut tmp = x.mul_nt(gru.p.get("Wir"));
                tmp.add_bias_rows(gru.p.get("bir").row(0));
                let mut r = h.mul_nt(gru.p.get("Whr"));
                r.add_bias_rows(gru.p.get("bhr").row(0));
                for v in r.d.iter_mut() {
                    *v += tmp.d[0]; // placeholder to silence optim out; real math below
                }
                // full fused math (matches python dec())
                let mut gi = x.mul_nt(gru.p.get("Wir"));
                gi.add_bias_rows(gru.p.get("bir").row(0));
                let mut gz = x.mul_nt(gru.p.get("Wiz"));
                gz.add_bias_rows(gru.p.get("biz").row(0));
                let mut gn = x.mul_nt(gru.p.get("Win"));
                gn.add_bias_rows(gru.p.get("bin").row(0));
                let mut hr = h.mul_nt(gru.p.get("Whr"));
                hr.add_bias_rows(gru.p.get("bhr").row(0));
                let mut hz = h.mul_nt(gru.p.get("Whz"));
                hz.add_bias_rows(gru.p.get("bhz").row(0));
                let mut hnn = h.mul_nt(gru.p.get("Whn"));
                hnn.add_bias_rows(gru.p.get("bhn").row(0));
                for i in 0..gi.d.len() {
                    let rv = 1.0 / (1.0 + (-(gi.d[i] + hr.d[i]).clamp(-15.0, 15.0)).exp());
                    let zv = 1.0 / (1.0 + (-(gz.d[i] + hz.d[i]).clamp(-15.0, 15.0)).exp());
                    let nv = (gn.d[i] + rv * hnn.d[i]).tanh();
                    h.d[i] = (1.0 - zv) * nv + zv * h.d[i];
                }
            },
            2000,
        );
        let macs = bb as f64 * 131072.0;
        rows.push(serde_json::json!({
            "batch": bb, "us_per_iter": t * 1e6, "tok_per_s": bb_v / t,
            "macs": macs, "gflops_effective": 2.0 * macs / t / 1e9,
            "floor_us_at_gemm": (macs * 2.0 / (gflops_gemm * 1e9)) * 1e6,
        }));
        println!(
            "gru decode batch={bb:4}: {:8.1} us/iter = {:9.0} tok/s ({:6.2} GFLOPS eff; gemm-floor {:6.1} us)",
            t * 1e6,
            bb_v / t,
            2.0 * macs / t / 1e9,
            (macs * 2.0 / (gflops_gemm * 1e9)) * 1e6
        );
    }
    out.insert("gru_decode_batch_scaling".into(), serde_json::json!(rows));

    // ---- gru train step batch scaling (full fwd+bwd+adam) ----
    let mut mats = gru.p.clone_mats();
    let mut opt = Adam::new(&mats, 1e-3);
    let mut rows = Vec::new();
    for &bb in &[16usize, 64, 256] {
        let mut xb = vec![0u8; bb * 64];
        let mut tb = vec![0u8; bb * 64];
        let mut offs = vec![0u64; bb];
        rng.integers_fill((n - 65) as u64, bb, &mut offs);
        for (i, &o) in offs.iter().enumerate() {
            for j in 0..65 {
                let v = train[o as usize + j];
                if j < 64 {
                    xb[i * 64 + j] = v;
                } else {
                    tb[i * 64 + 63] = v;
                }
            }
            for j in (0..64).rev() {
                tb[i * 64 + j] = train[o as usize + j + 1];
            }
        }
        let bb_v = (bb * 64) as f64;
        let t = bench(
            || {
                let g = lns_core::gru::gru_from_mats_public(&gru.p.names, mats.clone());
                let mut act = g.forward(&xb, bb, 64);
                let targets = tm_targets(&tb, bb, 64);
                let (_l, dl) = act.logits.softmax_xent(&targets);
                let grads = g.backward(&act, &xb, &dl);
                opt.step(&mut mats, &grads);
            },
            10,
        );
        let macs = bb as f64 * 64.0 * 394179.0;
        rows.push(serde_json::json!({
            "batch": bb, "ms_per_iter": t * 1e3, "tok_per_s": bb_v / t,
            "overhead_vs_gemm_floor_pct": 100.0 * (1.0 - (macs * 2.0 / (gflops_gemm * 1e9)) / t),
        }));
        println!(
            "gru train batch={bb:4}: {:8.1} ms/iter = {:9.0} tok/s (gemm-floor overhead {:5.1}%)",
            t * 1e3,
            bb_v / t,
            100.0 * (1.0 - (macs * 2.0 / (gflops_gemm * 1e9)) / t)
        );
    }
    out.insert("gru_train_batch_scaling".into(), serde_json::json!(rows));

    // ---- gru step() batch-1 (incl head) ----
    let mut h1 = vec![0.0f32; 128];
    let mut logits = vec![0.0f32; 256];
    let t_step = bench(|| {
        h1 = gru.step(101, &h1, &mut logits);
    }, 3000);
    out.insert("gru_step_batch1_us".into(), serde_json::json!(t_step * 1e6));
    println!(
        "gru step() path batch-1 (incl head): {:.1} us/iter = {:.0} tok/s",
        t_step * 1e6,
        1.0 / t_step
    );

    // ---- transformer train step (16x64) ----
    let tf = Tf::new(&format!("{PARAMS}/ckpts/transformer64_s1234"), 64);
    let mut tfmats = tf.p.clone_mats();
    let mut tfopt = Adam::new(&tfmats, 1e-3);
    let mut offs = vec![0u64; 16];
    rng.integers_fill((n - 65) as u64, 16, &mut offs);
    let mut xb = vec![0u8; 16 * 64];
    let mut tb = vec![0u8; 16 * 64];
    for (i, &o) in offs.iter().enumerate() {
        for j in 0..65 {
            let v = train[o as usize + j];
            if j < 64 {
                xb[i * 64 + j] = v;
            }
        }
        for j in 0..64 {
            tb[i * 64 + j] = train[o as usize + j + 1];
        }
    }
    let targets: Vec<usize> = tb.iter().map(|&x| x as usize).collect();
    let t = bench(|| {
        let store = ParamStore { names: tf.p.names.clone(), mats: tfmats.clone() };
        let g = Tf { pos: tf.pos.clone(), d: tf.d, nh: tf.nh, ff: tf.ff, n_ctx: tf.n_ctx, dh: tf.dh, p: store };
        let mut act = g.forward(&xb, 16, 64).unwrap();
        let (_l, dl) = act.logits.softmax_xent(&targets);
        let grads = g.backward(&act, &xb, &dl);
        tfopt.step(&mut tfmats, &grads);
    }, 10);
    let macs = 16.0 * 64.0 * (139264.0 + 2.0 * 139264.0 + 963.0);
    out.insert(
        "tf_train_16x64".into(),
        serde_json::json!({
            "ms_per_iter": t * 1e3, "tok_per_s": 16.0 * 64.0 / t,
            "overhead_vs_gemm_floor_pct": 100.0 * (1.0 - (macs * 2.0 / (gflops_gemm * 1e9)) / t),
        }),
    );
    println!("tf train batch=16: {:8.1} ms/iter = {:9.0} tok/s", t * 1e3, 16.0 * 64.0 / t);

    // ---- transformer decode ctx=1024 ----
    let tfl = Tf::new(&format!("{LOGS}/E1_transformer_s1234_rust"), 1024);
    let mut ck = Mat::zeros(1024, tfl.d);
    let mut cv = Mat::zeros(1024, tfl.d);
    let mut clen = 0usize;
    let mut tlogits = vec![0.0f32; 256];
    for &byte in &train[..1024] {
        tfl.step(byte, &mut ck, &mut cv, &mut clen, &mut tlogits);
    }
    let last = train[1024];
    let t = bench(|| {
        tfl.step(last, &mut ck, &mut cv, &mut clen, &mut tlogits);
    }, 500);
    out.insert("tf_decode_ctx1024_us".into(), serde_json::json!(t * 1e6));
    println!("tf decode ctx=1024: {:.1} us/iter = {:.0} tok/s", t * 1e6, 1.0 / t);

    // ---- adam alone ----
    let mut grads: Vec<Mat> = gru.p.mats.iter().map(|m| Mat::zeros(m.rows, m.cols)).collect();
    for g in grads.iter_mut() {
        g.d.iter_mut().for_each(|x| *x = 0.01);
    }
    let t = bench(|| {
        opt.step(&mut mats, &grads);
    }, 200);
    out.insert("adam_alone_us".into(), serde_json::json!(t * 1e6));
    println!("adam update alone: {:.1} us/iter (pure elementwise)", t * 1e6);

    write_json(&format!("{LOGS}/E4_profile_rust.json"), &serde_json::Value::Object(out));
    println!("saved logs/E4_profile_rust.json");
}
