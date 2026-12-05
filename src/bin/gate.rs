//! WU7 GATE 1-3 — correctness gates before any benchmark:
//!   GATE-1  FD gradient check (f64 finite differences vs analytic f32 grads)
//!   GATE-2  Python-checkpoint val/test NLL alignment (GRU streaming + TF windowed)
//!   GATE-3  step-1 window-loss trajectory match vs the frozen WU6 log curve
use lns_core::adam::Adam;
use lns_core::gru::{Gru, V};
use lns_core::mat::Mat;
use lns_core::rng::PcG64;
use lns_core::transformer::Tf;
use lns_core::util::{args_map, ParamStore};

const DATA: &str = "/home/z/my-project/wu5/lns1/corpus";
const PARAMS: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/testdata/params");

// ---- GATE-1: naive f64 GRU forward -> loss (for finite differences) ----
fn gru_f64_loss(p: &[Vec<f64>], shapes: &[(usize, usize)], d: usize, xb: &[u8], tb: &[u8], bb: usize, tt: usize) -> f64 {
    // p order = GRU_NAMES
    let mut nll = 0.0f64;
    for b in 0..bb {
        let mut h = vec![0.0f64; d];
        for t in 0..tt {
            let byte = xb[b * tt + t] as usize;
            let target = tb[b * tt + t] as usize;
            let mut x = vec![0.0f64; d];
            for j in 0..d {
                x[j] = p[0][byte * d + j];
            }
            let mut git = vec![0.0f64; d];
            let mut giz = vec![0.0f64; d];
            let mut gin = vec![0.0f64; d];
            for j in 0..d {
                let mut sr = 0.0f64;
                let mut sz = 0.0f64;
                let mut sn = 0.0f64;
                for c in 0..d {
                    sr += p[1][j * d + c] * x[c];
                    sz += p[3][j * d + c] * x[c];
                    sn += p[5][j * d + c] * x[c];
                }
                git[j] = sr + p[2][j];
                giz[j] = sz + p[4][j];
                gin[j] = sn + p[6][j];
            }
            let mut hn = vec![0.0f64; d];
            for j in 0..d {
                let mut s = 0.0f64;
                for c in 0..d {
                    s += p[11][j * d + c] * h[c];
                }
                hn[j] = s + p[12][j];
            }
            let mut hnew = vec![0.0f64; d];
            for j in 0..d {
                let sig = |v: f64| 1.0 / (1.0 + (-v.clamp(-15.0, 15.0)).exp());
                let r = sig(git[j] + {
                    let mut s = 0.0f64;
                    for c in 0..d {
                        s += p[7][j * d + c] * h[c];
                    }
                    s + p[8][j]
                });
                let z = sig(giz[j] + {
                    let mut s = 0.0f64;
                    for c in 0..d {
                        s += p[9][j * d + c] * h[c];
                    }
                    s + p[10][j]
                });
                let n = (gin[j] + r * hn[j]).tanh();
                hnew[j] = (1.0 - z) * n + z * h[j];
            }
            h = hnew;
            let mut logits = vec![0.0f64; V];
            for j in 0..V {
                let mut s = 0.0f64;
                for c in 0..d {
                    s += p[13][j * d + c] * h[c];
                }
                logits[j] = s + p[14][j];
            }
            let m = logits.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            let lse = m + logits.iter().map(|l| (l - m).exp()).sum::<f64>().ln();
            nll += lse - logits[target];
        }
    }
    nll / (bb * tt) as f64
}

fn gate1_fd() -> bool {
    let d = 16usize;
    let (bb, tt) = (2usize, 8usize);
    // deterministic pseudo-random params in f64
    let mut lcg = 88172645463325252u64;
    let mut rnd = || {
        lcg ^= lcg << 13;
        lcg ^= lcg >> 7;
        lcg ^= lcg << 17;
        ((lcg >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
    };
    let shapes: Vec<(usize, usize)> = vec![
        (256, d),
        (d, d), (1, d), (d, d), (1, d), (d, d), (1, d),
        (d, d), (1, d), (d, d), (1, d), (d, d), (1, d),
        (V, d), (1, V),
    ];
    let scales: Vec<f64> = vec![0.3, 0.3, 0.05, 0.3, 0.05, 0.3, 0.05, 0.3, 0.05, 0.3, 0.05, 0.3, 0.05, 0.3, 0.05];
    let mut pf: Vec<Vec<f64>> = Vec::new();
    for (i, &(r, c)) in shapes.iter().enumerate() {
        let mut v = vec![0.0f64; r * c];
        for x in v.iter_mut() {
            *x = rnd() * scales[i];
        }
        pf.push(v);
    }
    // same params in f32 store for analytic grads
    let mut ps = ParamStore { names: Vec::new(), mats: Vec::new() };
    for (i, name) in lns_core::gru::GRU_NAMES.iter().enumerate() {
        let (r, c) = shapes[i];
        let fv: Vec<f32> = pf[i].iter().map(|&x| x as f32).collect();
        ps.names.push(name.to_string());
        ps.mats.push(Mat::from_vec(if r == 1 { 1 } else { r }, c, fv));
    }
    let wrz = rebuild_wrz(&ps, d);
    let w3 = rebuild_w3(&ps, d);
    let brz = rebuild_brz(&ps, d);
    let gru = Gru { p: ps, wrz, w3, brz, d };
    // windows from a small deterministic stream
    let mut xb = vec![0u8; bb * tt];
    let mut tb = vec![0u8; bb * tt];
    let mut v = 7u32;
    for i in 0..bb * tt {
        v = v.wrapping_mul(1103515245).wrapping_add(12345);
        xb[i] = ((v >> 16) % 256) as u8;
        v = v.wrapping_mul(1103515245).wrapping_add(12345);
        tb[i] = ((v >> 16) % 256) as u8;
    }
    // analytic grads (f32) — targets must be t-major to match act row order
    let mut act = gru.forward(&xb, bb, tt);
    let targets_tm = lns_core::gru::tm_targets(&tb, bb, tt);
    let (_nll, dl) = act.logits.softmax_xent(&targets_tm);
    let grads = gru.backward(&act, &xb, &dl);
    if std::env::var("LNS_DUMP_GRAD").is_ok() {
        let mut o = serde_json::Map::new();
        let pfj: Vec<Vec<f64>> = pf.clone();
        o.insert("pf".into(), serde_json::json!(pfj));
        o.insert(
            "grads".into(),
            serde_json::json!(grads.iter().map(|g| g.d.iter().map(|&x| x as f64).collect::<Vec<f64>>()).collect::<Vec<Vec<f64>>>()),
        );
        o.insert("xb".into(), serde_json::json!(xb));
        o.insert("tb".into(), serde_json::json!(tb));
        std::fs::write("/tmp/grad_dump.json", serde_json::to_string(&o).unwrap()).unwrap();
        println!("dumped /tmp/grad_dump.json");
    }
    if std::env::var("LNS_DEBUG2").is_ok() {
        println!("rust GI(b0t1)[:3]    = {:?}", act.gi.row(2)[..3].to_vec());
        println!("rust R(b0t1)[:3]     = {:?}", act.r_all.row(2)[..3].to_vec());
        println!("rust Z(b0t1)[:3]     = {:?}", act.z_all.row(2)[..3].to_vec());
        println!("rust N(b0t1)[:3]     = {:?}", act.n_all.row(2)[..3].to_vec());
        println!("rust Hn_in(b0t1)[:3] = {:?}", act.hn_all.row(2)[..3].to_vec());
        println!("rust H(b0t1)[:3]     = {:?}", act.h_all.row(2)[..3].to_vec());
        println!("rust H(b0t7)[:3]     = {:?}", act.h_all.row(14)[..3].to_vec());
        println!("rust logits(b0t1)[..3] = {:?}", act.logits.row(2)[..3].to_vec());
    }
    // FD on sampled entries: 3 per tensor, per-tensor medians
    let h = 1e-4f64;
    let mut pass = 0usize;
    let mut total = 0usize;
    let mut errs: Vec<f64> = Vec::new();
    let mut per_tensor: Vec<(String, f64)> = Vec::new();
    // f64 vs f32 forward consistency (sanity: both must describe the same model)
    {
        let mut actf = gru.forward(&xb, bb, tt);
        let targets_tm = lns_core::gru::tm_targets(&tb, bb, tt);
        let (l32, _) = actf.logits.softmax_xent(&targets_tm);
        let l64 = gru_f64_loss(&pf, &shapes, d, &xb, &tb, bb, tt);
        println!(
            "  gate1 sanity: f32 loss {:.6} vs f64 loss {:.6} (d={:.2e})",
            l32,
            l64,
            (l32 - l64).abs()
        );
    }
    for (ti, shape) in shapes.iter().enumerate() {
        let len = shape.0 * shape.1;
        let mut terrs: Vec<f64> = Vec::new();
        for &k in [0usize, len / 2, len - 1].iter() {
            let mut pplus = pf.clone();
            let mut pminus = pf.clone();
            pplus[ti][k] += h;
            pminus[ti][k] -= h;
            let fd = (gru_f64_loss(&pplus, &shapes, d, &xb, &tb, bb, tt)
                - gru_f64_loss(&pminus, &shapes, d, &xb, &tb, bb, tt))
                / (2.0 * h);
            let an = grads[ti].d[k] as f64;
            let denom = fd.abs().max(an.abs()).max(1e-4);
            let err = (fd - an).abs() / denom;
            errs.push(err);
            terrs.push(err);
            total += 1;
            if err < 2e-2 {
                pass += 1;
            }
        }
        terrs.sort_by(|a, b| a.partial_cmp(b).unwrap());
        per_tensor.push((lns_core::gru::GRU_NAMES[ti].to_string(), terrs[terrs.len() / 2]));
    }
    for (name, med) in &per_tensor {
        print!("{name}:{med:.1e}  ");
    }
    println!();
    errs.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let median = errs[errs.len() / 2];
    let p90 = errs[(errs.len() as f64 * 0.9) as usize];
    println!(
        "GATE-1 (FD gradcheck): {pass}/{total} within 2e-2, median {:.2e}, p90 {:.2e} -> {}",
        median,
        p90,
        if median < 1e-3 && p90 < 2e-2 { "PASS" } else { "FAIL" }
    );
    act.logits = Mat::zeros(1, 1);
    median < 1e-3 && p90 < 2e-2
}

fn rebuild_wrz(p: &ParamStore, d: usize) -> Mat {
    let mut w = Mat::zeros(2 * d, d);
    for j in 0..d {
        w.row_mut(j).copy_from_slice(p.get("Whr").row(j));
        w.row_mut(d + j).copy_from_slice(p.get("Whz").row(j));
    }
    w
}
fn rebuild_w3(p: &ParamStore, d: usize) -> Mat {
    let mut w = Mat::zeros(3 * d, d);
    for (gi, name) in ["Wir", "Wiz", "Win"].iter().enumerate() {
        let src = p.get(name);
        for j in 0..d {
            w.row_mut(gi * d + j).copy_from_slice(src.row(j));
        }
    }
    w
}
fn rebuild_brz(p: &ParamStore, d: usize) -> Vec<f32> {
    let mut v = Vec::with_capacity(2 * d);
    v.extend_from_slice(p.get("bhr").row(0));
    v.extend_from_slice(p.get("bhz").row(0));
    let _ = d;
    v
}

fn gru_from_mats(names: &[String], mats: Vec<Mat>) -> Gru {
    let ps = ParamStore { names: names.to_vec(), mats };
    let d = ps.get("Wir").rows;
    let wrz = rebuild_wrz(&ps, d);
    let w3 = rebuild_w3(&ps, d);
    let brz = rebuild_brz(&ps, d);
    Gru { p: ps, wrz, w3, brz, d }
}

fn main() {
    let args = args_map();
    let corpus = args.get("data").map(|s| s.as_str()).unwrap_or(DATA);
    let val = std::fs::read(format!("{corpus}/val.txt")).expect("val.txt");
    let test = std::fs::read(format!("{corpus}/test.txt")).expect("test.txt");
    let train = std::fs::read(format!("{corpus}/train.txt")).expect("train.txt");
    let n_train = train.len();
    let mut ok = true;

    // ---------- GATE-1 ----------
    ok &= gate1_fd();

    // ---------- GATE-2: checkpoint eval alignment ----------
    let gru_ck = Gru::new(&format!("{PARAMS}/ckpts/gru128_s1234"));
    let (gv, _) = gru_ck.stream_nll(&val);
    let (gt, _) = gru_ck.stream_nll(&test);
    let (ev, et) = (1.7243079189847987, 1.7417989500947264);
    let ok_g = (gv - ev).abs() < 2e-3 && (gt - et).abs() < 2e-3;
    println!(
        "GATE-2a (GRU ckpt): val {:.6} vs py {:.6} (d={:.2e}) | test {:.6} vs {:.6} (d={:.2e}) -> {}",
        gv, ev, (gv - ev).abs(), gt, et, (gt - et).abs(),
        if ok_g { "PASS" } else { "FAIL" }
    );
    ok &= ok_g;

    let tf_ck = Tf::new(&format!("{PARAMS}/ckpts/transformer64_s1234"), 64);
    if std::env::var("LNS_DEBUG").is_ok() {
        // oracle B: python first window (val[0:64], doc 0) nll 2.242776,
        // logits row0[:6] = [-8.28746, -8.38876, -7.84583, -8.5002, -8.10641, -7.85228]
        let chunk = &val[0..64];
        let acts = tf_ck.forward(chunk, 1, 63).unwrap();
        let targs: Vec<usize> = chunk[1..].iter().map(|&x| x as usize).collect();
        let (nll0, _) = acts.logits.softmax_xent(&targs);
        println!(
            "DBG tf first-window: nll {:.6} logits_row0[:6] = {:?}",
            nll0,
            acts.logits.row(0)[..6].to_vec()
        );
        println!("DBG pyT logits[1][:4]=[-9.870313,-10.057175,-10.127473,-10.031082] rust={:?}", acts.logits.row(1)[..4].to_vec());
        println!("DBG pyT logits[2][:4]=[-10.889105,-10.515423,-10.70312,-10.252144] rust={:?}", acts.logits.row(2)[..4].to_vec());
        println!("DBG pyT att[0,0,1,:3]=[0.47869822,0.5213018,0.0] rust att_row1[:3]={:?}", acts.att.row(1)[..3].to_vec());
        println!("DBG pyT att[0,0,2,:4]=[0.637512,0.29832652,0.06416147,0.0] rust att_row2[:4]={:?}", acts.att.row(2)[..4].to_vec());
    }
    let (tv, _) = tf_ck.stream_nll_windowed(&val);
    let (tt2, _) = tf_ck.stream_nll_windowed(&test);
    let (ev2, et2) = (2.009485174556329, 2.0012226777972404);
    let ok_t = (tv - ev2).abs() < 2e-3 && (tt2 - et2).abs() < 2e-3;
    println!(
        "GATE-2b (TF ckpt): val {:.6} vs py {:.6} (d={:.2e}) | test {:.6} vs {:.6} (d={:.2e}) -> {}",
        tv, ev2, (tv - ev2).abs(), tt2, et2, (tt2 - et2).abs(),
        if ok_t { "PASS" } else { "FAIL" }
    );
    ok &= ok_t;

    // ---------- GATE-3: step-1 window loss vs frozen WU6 curve ----------
    let (bb, tstep) = (16usize, 64usize);
    let mut rng = PcG64::default_rng(1235);
    let mut offs = vec![0u64; bb];
    rng.integers_fill((n_train - tstep - 1) as u64, bb, &mut offs);
    let mut win = vec![0u8; bb * (tstep + 1)];
    for (i, &o) in offs.iter().enumerate() {
        for j in 0..=tstep {
            win[i * (tstep + 1) + j] = train[o as usize + j];
        }
    }
    let xb: Vec<u8> = win.chunks(tstep + 1).flat_map(|c| c[..tstep].to_vec()).collect();
    let tb: Vec<u8> = win.chunks(tstep + 1).flat_map(|c| c[1..].to_vec()).collect();
    let gru_in = Gru::new(&format!("{PARAMS}/inits/gru128_s1234"));
    let mut act = gru_in.forward(&xb, bb, tstep);
    let targets_tm = lns_core::gru::tm_targets(&tb, bb, tstep);
    let (l1g, _) = act.logits.softmax_xent(&targets_tm);
    if std::env::var("LNS_DEBUG").is_ok() {
        // oracle A: python batched loss 5.543293, logits row0[:6] = [-0.02008, 0.00687, -0.03277, 0.01205, 0.0135, -0.01339]
        println!(
            "DBG gru batched: loss {:.6} logits_row0[:6] = {:?}",
            l1g,
            act.logits.row(0)[..6].to_vec()
        );
        println!("DBG py GI[0,0,:4]=[0.0037336,-0.09969309,-0.05100954,0.05486152]  rust GI(b0t0)[:4] = {:?}", act.gi.row(0)[..4].to_vec());
        println!("DBG py R[0,0,:4]=[0.5009334,0.47509736,0.4872504,0.5137119]  rust R(b0t0)[:4] = {:?}", act.r_all.row(0)[..4].to_vec());
        println!("DBG py Z[0,0,:4]=[0.48648393,0.5109195,0.49695593,0.5277872]  rust Z(b0t0)[:4] = {:?}", act.z_all.row(0)[..4].to_vec());
        println!("DBG py N[0,0,:4]=[0.02288046,0.03560688,-0.0335222,0.00461406]  rust N(b0t0)[:4] = {:?}", act.n_all.row(0)[..4].to_vec());
        println!("DBG py H[0,0,:4]=[0.01174948,0.01741463,-0.01686314,0.00217882]  rust H(b0t0)[:4] = {:?}", act.h_all.row(0)[..4].to_vec());
        println!("DBG py H[0,1,:4]=[0.04511519,0.04273663,-0.05241122,-0.00270294]  rust H(b0t1)[:4] = {:?}", act.h_all.row(1 * 16 + 0)[..4].to_vec());
        println!("DBG py logits(b0t1)[:4]=[-0.01619717,0.02602545,-0.0045049,-0.00055908]  rust = {:?}", act.logits.row(1 * 16 + 0)[..4].to_vec());
    }
    let (exp_g, exp_t) = (5.5433f64, 5.5657f64);
    let ok3a = ((l1g - exp_g).abs() as f32) < 5e-3f32;
    println!(
        "GATE-3a (GRU init step-1 loss): {:.4} vs py {:.4} -> {}",
        l1g,
        exp_g,
        if ok3a { "PASS" } else { "FAIL" }
    );
    ok &= ok3a;
    let tf_in = Tf::new(&format!("{PARAMS}/inits/transformer64_s1234"), 64);
    let act_t = tf_in.forward(&xb, bb, tstep).unwrap();
    let targets_b: Vec<usize> = tb.iter().map(|&x| x as usize).collect(); // transformer rows are b-major
    let (l1t, _) = act_t.logits.softmax_xent(&targets_b);
    let ok3b = ((l1t - exp_t).abs() as f32) < 5e-3f32;
    println!(
        "GATE-3b (TF init step-1 loss): {:.4} vs py {:.4} -> {}",
        l1t,
        exp_t,
        if ok3b { "PASS" } else { "FAIL" }
    );
    ok &= ok3b;

    // ---------- GATE-4: 20-step smoke train (loss must fall) ----------
    let names = gru_in.p.names.clone();
    let mut mats = gru_in.p.clone_mats();
    let mut opt = Adam::new(&mats, 1e-3);
    let mut offs = vec![0u64; bb];
    let mut losses = Vec::new();
    for _step in 0..20 {
        rng.integers_fill((n_train - tstep - 1) as u64, bb, &mut offs);
        for (i, &o) in offs.iter().enumerate() {
            for j in 0..=tstep {
                win[i * (tstep + 1) + j] = train[o as usize + j];
            }
        }
        let xbv: Vec<u8> = win.chunks(tstep + 1).flat_map(|c| c[..tstep].to_vec()).collect();
        let tbv: Vec<u8> = win.chunks(tstep + 1).flat_map(|c| c[1..].to_vec()).collect();
        let g_step = gru_from_mats(&names, mats.clone());
        let mut a = g_step.forward(&xbv, bb, tstep);
        let targets_tm = lns_core::gru::tm_targets(&tbv, bb, tstep);
        let (loss, dl) = a.logits.softmax_xent(&targets_tm);
        losses.push(loss);
        let grads = g_step.backward(&a, &xbv, &dl);
        opt.step(&mut mats, &grads);
    }
    let ok4 = losses[19] < losses[0] * 0.85;
    println!(
        "GATE-4 (20-step smoke train): loss {:.4} -> {:.4} -> {}",
        losses[0],
        losses[19],
        if ok4 { "PASS" } else { "FAIL" }
    );
    ok &= ok4;

    // ---------- GATE-5: transformer backward vs python oracle (external compare) ----------
    if std::env::var("LNS_DUMP_TFGRAD").is_ok() {
        let refv: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string("/tmp/tfgrad_ref.json").unwrap()).unwrap();
        let names = ["E", "g1", "b1", "Wqkv", "bqkv", "Wo", "bo", "g2", "b2", "W1", "bf1", "W2", "bf2", "Wh", "bh"];
        let mut ps = ParamStore { names: Vec::new(), mats: Vec::new() };
        for (i, n) in names.iter().enumerate() {
            let shape: Vec<usize> = refv["shapes"][n]
                .as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_u64().unwrap() as usize)
                .collect();
            let (r, c) = match shape.len() {
                1 => (1usize, shape[0]),
                2 => (shape[0], shape[1]),
                _ => panic!("rank"),
            };
            let vals: Vec<f32> = refv["pf"][i].as_array().unwrap().iter().map(|x| x.as_f64().unwrap() as f32).collect();
            ps.names.push(n.to_string());
            ps.mats.push(Mat::from_vec(r, c, vals));
        }
        // order mats to TF_NAMES order (ps already in NAMES order == TF_NAMES) then build Tf
        let d = 16usize;
        let tf = lns_core::transformer::Tf {
            pos: lns_core::transformer::sinusoidal_table(16, d),
            dh: 4,
            n_ctx: 16,
            ff: 16,
            nh: 4,
            d,
            p: ps,
        };
        let bb2 = 2usize;
        let tt2 = 8usize;
        let xb: Vec<u8> = refv["xb"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as u8).collect();
        let tb: Vec<u8> = refv["tb"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as u8).collect();
        let mut act = tf.forward(&xb, bb2, tt2).unwrap();
        let targets: Vec<usize> = tb.iter().map(|&x| x as usize).collect();
        let (loss, dl) = act.logits.softmax_xent(&targets);
        let grads = tf.backward(&act, &xb, &dl);
        let mut o = serde_json::Map::new();
        o.insert(
            "grads".into(),
            serde_json::json!(grads.iter().map(|g| g.d.iter().map(|&x| x as f64).collect::<Vec<f64>>()).collect::<Vec<Vec<f64>>>()),
        );
        o.insert("loss".into(), serde_json::json!(loss));
        std::fs::write("/tmp/tfgrad_rust.json", serde_json::to_string(&o).unwrap()).unwrap();
        println!("dumped /tmp/tfgrad_rust.json (rust loss {loss:.6})");
    }

    println!("ALL GATES: {}", if ok { "PASS" } else { "FAIL" });
    if !ok {
        std::process::exit(1);
    }
}
