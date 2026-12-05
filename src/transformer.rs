//! 1-block pre-LN causal transformer LM (d=128, n_head=4, ff=128), exact port of
//! wu6_stress/transformer.py: sinusoidal positions (0 params), full T^2 causal
//! attention, tanh-GELU MLP, untied head, KV-cache decode with sliding window.
//! Attention Q/K/V are strided views into the QKV buffer (no copies).
use crate::mat::{matvec_cols, Mat};
use crate::util::ParamStore;

pub const TV: usize = 256;

// param order: E,g1,b1,Wqkv,bqkv,Wo,bo,g2,b2,W1,bf1,W2,bf2,Wh,bh
pub const TF_NAMES: [&str; 15] = [
    "E", "g1", "b1", "Wqkv", "bqkv", "Wo", "bo", "g2", "b2", "W1", "bf1", "W2", "bf2", "Wh", "bh",
];

pub fn sinusoidal_table(t: usize, d: usize) -> Mat {
    let mut tab = Mat::zeros(t, d);
    for p in 0..t {
        for j in 0..d {
            // MIRROR transformer.py exactly: even col 2m uses i=m; odd col 2m+1
            // takes ang[:, m] whose i = m//2 (the numpy view-assignment quirk).
            let m = j / 2;
            let i = if j % 2 == 0 { m } else { m / 2 };
            let ang = (p as f64) / 10000f64.powf(2.0 * i as f64 / d as f64);
            tab.d[p * d + j] = if j % 2 == 0 { ang.sin() } else { ang.cos() } as f32;
        }
    }
    tab
}

pub struct Tf {
    pub p: ParamStore,
    pub d: usize,
    pub nh: usize,
    pub ff: usize,
    pub n_ctx: usize,
    pub dh: usize,
    pub pos: Mat,
}

pub struct TfAct {
    pub b: usize,
    pub t: usize,
    pub x: Mat,   // (BT, d) emb+pos
    pub a1: Mat,  // (BT, d)
    pub x1: Mat,  // ln1 cache: input
    pub xh1: Mat, // ln1 cache: xhat
    pub rs1: Vec<f32>,
    pub qkv: Mat, // (BT, 3d)
    pub att: Mat, // (B*H*T, T) row = (b*H+h)*T + t
    pub ym: Mat,  // (BT, d)
    pub h2: Mat,
    pub a2: Mat,
    pub x2: Mat,
    pub xh2: Mat,
    pub rs2: Vec<f32>,
    pub f1: Mat,
    pub fr: Mat,
    pub h3: Mat,
    pub logits: Mat, // (BT, V)
}

impl Tf {
    pub fn new(params_dir: &str, n_ctx: usize) -> Self {
        let mut p = ParamStore::load_dir(params_dir);
        // reorder BTreeMap-loaded mats into canonical TF_NAMES order
        let mut ordered = Vec::with_capacity(p.mats.len());
        for name in TF_NAMES.iter() {
            let i = p.names.iter().position(|n| n == name).unwrap_or_else(|| panic!("missing param {name}"));
            ordered.push(p.mats[i].clone());
        }
        p.names = TF_NAMES.iter().map(|s| s.to_string()).collect();
        p.mats = ordered;
        let d = p.get("E").cols;
        let nh = 4usize;
        let ff = p.get("W1").cols;
        if std::env::var("LNS_DEBUG").is_ok() {
            for (i, n) in p.names.iter().enumerate() {
                eprintln!("tf param {n}: {}x{}", p.mats[i].rows, p.mats[i].cols);
            }
        }
        Tf {
            p,
            d,
            nh,
            ff,
            n_ctx,
            dh: d / nh,
            pos: sinusoidal_table(n_ctx, d),
        }
    }

    fn ln_forward(&self, x: &Mat, g: &[f32], b: &[f32]) -> (Mat, Mat, Vec<f32>) {
        let (n, d) = (x.rows, x.cols);
        let mut out = Mat::zeros(n, d);
        let mut xhat = Mat::zeros(n, d);
        let mut rstd = vec![0.0f32; n];
        for r in 0..n {
            let row = x.row(r);
            let mut mu = 0.0f64;
            for v in row {
                mu += *v as f64;
            }
            mu /= d as f64;
            let mut var = 0.0f64;
            for v in row {
                let c = *v as f64 - mu;
                var += c * c;
            }
            var /= d as f64;
            let rs = (1.0 / (var + 1e-5).sqrt()) as f32;
            rstd[r] = rs;
            for j in 0..d {
                let xh = (row[j] - mu as f32) * rs;
                xhat.d[r * d + j] = xh;
                out.d[r * d + j] = xh * g[j] + b[j];
            }
        }
        (out, xhat, rstd)
    }

    /// ln backward over (n,d): returns dx (n,d), dg, db
    fn ln_backward(&self, dout: &Mat, xh: &Mat, rstd: &[f32], g: &[f32]) -> (Mat, Vec<f32>, Vec<f32>) {
        let (n, d) = (dout.rows, dout.cols);
        let mut dx = Mat::zeros(n, d);
        let mut dg = vec![0.0f32; d];
        let mut db = vec![0.0f32; d];
        for r in 0..n {
            let rr = rstd[r] as f64;
            let dn = d as f64;
            let row_d = dout.row(r);
            let row_x = xh.row(r);
            let mut sum_dxhat = 0.0f64;
            let mut sum_dx_xhat = 0.0f64;
            for j in 0..d {
                let dxh = row_d[j] * g[j];
                sum_dxhat += dxh as f64;
                sum_dx_xhat += dxh as f64 * row_x[j] as f64;
            }
            for j in 0..d {
                let dxh = row_d[j] * g[j];
                let v = (rr / dn) * (dn * dxh as f64 - sum_dxhat - row_x[j] as f64 * sum_dx_xhat);
                dx.d[r * d + j] = v as f32;
                dg[j] += row_d[j] * row_x[j];
                db[j] += row_d[j];
            }
        }
        (dx, dg, db)
    }

    /// Training forward. xb: (B, T) bytes.
    pub fn forward(&self, xb: &[u8], bb: usize, tt: usize) -> Result<TfAct, String> {
        let d = self.d;
        let (nh, dh, ff) = (self.nh, self.dh, self.ff);
        let n = bb * tt;
        if std::env::var("LNS_DEBUG").is_ok() {
            eprintln!("tf forward: xb.len={} bb={bb} tt={tt} n={n} d={d} dh={dh} ff={ff}", xb.len());
        }
        let mut x = Mat::zeros(n, d);
        let e = self.p.get("E");
        for t in 0..tt {
            for b in 0..bb {
                let bt = b * tt + t;
                let src = e.row(xb[b * tt + t] as usize);
                let pos = self.pos.row(t.min(self.n_ctx - 1));
                let dst = x.row_mut(bt);
                for j in 0..d {
                    dst[j] = src[j] + pos[j];
                }
            }
        }
        let (a1, xh1, rs1) = self.ln_forward(&x, self.p.get("g1").row(0), self.p.get("b1").row(0));
        let qkv = a1.mul_nn_b(self.p.get("Wqkv"), self.p.get("bqkv").row(0));
        // attention: full T^2 per head (ordinary approach, measured — no flash)
        let att_cells = bb * nh * tt * tt;
        let mut att = Mat::zeros(0, 0);
        if att
            .d
            .try_reserve_exact(att_cells)
            .is_err()
        {
            return Err(format!(
                "OOM-reserve: attention buffer {att_cells} cells ({:.2} GB)",
                att_cells as f64 * 4.0 / 1e9
            ));
        }
        att.d.resize(att_cells, 0.0);
        att.rows = bb * nh * tt;
        att.cols = tt;
        let scale = (dh as f32).sqrt();
        let mut ym = Mat::zeros(n, d);
        // per-head contiguous scratch -> sgemm (BLAS-grade attention)
        let mut qc = Mat::zeros(tt, dh);
        let mut kc = Mat::zeros(tt, dh);
        let mut vc = Mat::zeros(tt, dh);
        let mut sc = Mat::zeros(tt, tt);
        let mut yc = Mat::zeros(tt, dh);
        for b in 0..bb {
            for h in 0..nh {
                let abase = (b * nh + h) * tt;
                let qoff = h * dh;
                for t in 0..tt {
                    let r = (b * tt + t) * 3 * d;
                    qc.row_mut(t).copy_from_slice(&qkv.d[r + qoff..r + qoff + dh]);
                    kc.row_mut(t).copy_from_slice(&qkv.d[r + d + qoff..r + d + qoff + dh]);
                    vc.row_mut(t).copy_from_slice(&qkv.d[r + 2 * d + qoff..r + 2 * d + qoff + dh]);
                }
                // scores = q @ k^T / sqrt(dh)
                sc = qc.mul_nt(&kc);
                sc.scale_inplace(1.0 / scale);
                // causal mask + row softmax (identical to python: mask -1e9 then
                // subtract row max, exp, normalize)
                for t in 0..tt {
                    let arow = &mut sc.d[t * tt..(t + 1) * tt];
                    for s in (t + 1)..tt {
                        arow[s] = -1e9;
                    }
                    let mut m = f32::NEG_INFINITY;
                    for x in arow.iter() {
                        m = m.max(*x);
                    }
                    let mut ssum = 0.0f32;
                    for x in arow.iter_mut() {
                        *x = (*x - m).exp();
                        ssum += *x;
                    }
                    for x in arow.iter_mut() {
                        *x /= ssum;
                    }
                }
                // store attention weights
                att.d[abase * tt..(abase + tt) * tt].copy_from_slice(&sc.d);
                // y = att @ v
                yc = sc.mul_nn(&vc);
                for t in 0..tt {
                    let dst = &mut ym.d[(b * tt + t) * d + h * dh..(b * tt + t) * d + h * dh + dh];
                    dst.copy_from_slice(yc.row(t));
                }
            }
        }
        let ao = ym.mul_nn_b(self.p.get("Wo"), self.p.get("bo").row(0));
        let mut h2 = Mat::zeros(n, d);
        for i in 0..n * d {
            h2.d[i] = x.d[i] + ao.d[i];
        }
        let (a2, xh2, rs2) = self.ln_forward(&h2, self.p.get("g2").row(0), self.p.get("b2").row(0));
        let f1 = a2.mul_nn_b(self.p.get("W1"), self.p.get("bf1").row(0));
        let mut fr = f1.clone();
        fr.gelu_inplace();
        let f2 = fr.mul_nn_b(self.p.get("W2"), self.p.get("bf2").row(0));
        let mut h3 = Mat::zeros(n, d);
        for i in 0..n * d {
            h3.d[i] = h2.d[i] + f2.d[i];
        }
        let mut logits = h3.mul_nn(self.p.get("Wh"));
        logits.add_bias_rows(self.p.get("bh").row(0));
        Ok(TfAct {
            b: bb,
            t: tt,
            x,
            a1,
            x1: Mat::zeros(0, 0),
            xh1,
            rs1,
            qkv,
            att,
            ym,
            h2,
            a2,
            x2: Mat::zeros(0, 0),
            xh2,
            rs2,
            f1,
            fr,
            h3,
            logits,
        })
    }

    pub fn backward(&self, act: &TfAct, xb: &[u8], dlogits: &Mat) -> Vec<Mat> {
        let d = self.d;
        let (nh, dh, ff) = (self.nh, self.dh, self.ff);
        let (bb, tt) = (act.b, act.t);
        let n = bb * tt;
        let mut g = self.p.clone_mats();
        for m in g.iter_mut() {
            m.d.iter_mut().for_each(|x| *x = 0.0);
        }
        // head
        let dwh = act.h3.mul_atb(dlogits);
        for (a, b) in g[13].d.iter_mut().zip(dwh.d.iter()) {
            *a += b;
        }
        g[14].d.copy_from_slice(&dlogits.colsum());
        let dh3 = dlogits.mul_nt(self.p.get("Wh")); // dlog @ Wh.T (BT,d)
        // residual 2: F2 = Fr @ W2 ; dW2 = Fr.T @ dH3 ; dbf2 = colsum(dH3)
        let dw2 = act.fr.mul_atb(&dh3);
        for (a, b) in g[11].d.iter_mut().zip(dw2.d.iter()) {
            *a += b;
        }
        g[12].d.copy_from_slice(&dh3.colsum());
        let mut df1 = dh3.mul_nt(self.p.get("W2")); // dFr = dH3 @ W2.T (BT,ff)
        // dF1 = dFr * gelu_grad(F1)
        for i in 0..df1.d.len() {
            let x = act.f1.d[i];
            let inner = 0.7978845608 * (x + 0.044715 * x * x * x);
            let t = inner.tanh();
            let di = 0.7978845608 * (1.0 + 0.134145 * x * x);
            df1.d[i] *= 0.5 * (1.0 + t) + 0.5 * x * (1.0 - t * t) * di;
        }
        let dw1 = act.a2.mul_atb(&df1);
        for (a, b) in g[9].d.iter_mut().zip(dw1.d.iter()) {
            *a += b;
        }
        g[10].d.copy_from_slice(&df1.colsum());
        let da2 = df1.mul_nt(self.p.get("W1")); // (BT,d)
        let (dx2_ln, dg2, db2) = self.ln_backward(&da2, &act.xh2, &act.rs2, self.p.get("g2").row(0));
        for j in 0..d {
            g[7].d[j] = dg2[j];
            g[8].d[j] = db2[j];
        }
        // dH2 = dH3 + dH2_ln
        let mut dh2 = dh3;
        for i in 0..dh2.d.len() {
            dh2.d[i] += dx2_ln.d[i];
        }
        // residual 1
        let dym = dh2.mul_nt(self.p.get("Wo")); // (BT,d)
        let dwo = act.ym.mul_atb(&dh2);
        for (a, b) in g[5].d.iter_mut().zip(dwo.d.iter()) {
            *a += b;
        }
        g[6].d.copy_from_slice(&dh2.colsum());
        let mut dx = dh2.clone(); // residual path
        // attention backward (per-head contiguous, sgemm)
        let scale = (dh as f32).sqrt();
        let mut dqkv = Mat::zeros(n, 3 * d);
        let mut qc = Mat::zeros(tt, dh);
        let mut kc = Mat::zeros(tt, dh);
        let mut vc = Mat::zeros(tt, dh);
        let mut dyc = Mat::zeros(tt, dh);
        let mut dwm = Mat::zeros(tt, tt); // dw = dy @ v^T
        let mut datt = Mat::zeros(tt, tt);
        let mut dvc = Mat::zeros(tt, dh); // dv = att^T @ dy
        let mut dq_c = Mat::zeros(tt, dh); // dq = datt @ k
        let mut dk_c = Mat::zeros(tt, dh); // dk = datt^T @ q
        for b in 0..bb {
            for h in 0..nh {
                let abase = (b * nh + h) * tt;
                let qoff = h * dh;
                for t in 0..tt {
                    let r = (b * tt + t) * 3 * d;
                    qc.row_mut(t).copy_from_slice(&act.qkv.d[r + qoff..r + qoff + dh]);
                    kc.row_mut(t).copy_from_slice(&act.qkv.d[r + d + qoff..r + d + qoff + dh]);
                    vc.row_mut(t).copy_from_slice(&act.qkv.d[r + 2 * d + qoff..r + 2 * d + qoff + dh]);
                    dyc.row_mut(t).copy_from_slice(&dym.d[(b * tt + t) * d + h * dh..(b * tt + t) * d + h * dh + dh]);
                }
                let att_c = Mat::from_vec(tt, tt, act.att.d[abase * tt..(abase + tt) * tt].to_vec());
                // dw[t][s] = dy_t . v_s
                dwm = dyc.mul_nt(&vc);
                // dv = att^T @ dy
                dvc = att_c.mul_atb(&dyc);
                // datt = att * (dw - rowwise_dot(dw,att)) / sqrt(dh)
                for t in 0..tt {
                    let arow = &act.att.d[(abase + t) * tt..(abase + t + 1) * tt];
                    let dwrow = &dwm.d[t * tt..(t + 1) * tt];
                    let mut dotv = 0.0f32;
                    for s in 0..tt {
                        dotv += dwrow[s] * arow[s];
                    }
                    let drow = &mut datt.d[t * tt..(t + 1) * tt];
                    for s in 0..tt {
                        drow[s] = arow[s] * (dwrow[s] - dotv) / scale;
                    }
                }
                // dq = datt @ k ; dk = datt^T @ q
                dq_c = datt.mul_nn(&kc);
                dk_c = datt.mul_atb(&qc);
                // write back into dqkv
                for t in 0..tt {
                    let r = (b * tt + t) * 3 * d;
                    dqkv.d[r + qoff..r + qoff + dh].copy_from_slice(dq_c.row(t));
                    dqkv.d[r + d + qoff..r + d + qoff + dh].copy_from_slice(dk_c.row(t));
                    dqkv.d[r + 2 * d + qoff..r + 2 * d + qoff + dh].copy_from_slice(dvc.row(t));
                }
            }
        }
        let dwqkv = act.a1.mul_atb(&dqkv);
        for (a, b) in g[3].d.iter_mut().zip(dwqkv.d.iter()) {
            *a += b;
        }
        g[4].d.copy_from_slice(&dqkv.colsum());
        let da1 = dqkv.mul_nt(self.p.get("Wqkv")); // (BT,d)
        let (dx1_ln, dg1, db1) = self.ln_backward(&da1, &act.xh1, &act.rs1, self.p.get("g1").row(0));
        for j in 0..d {
            g[1].d[j] = dg1[j];
            g[2].d[j] = db1[j];
        }
        for i in 0..dx.d.len() {
            dx.d[i] += dx1_ln.d[i];
        }
        // transformer rows are b-major (b*T + t): scatter indices follow xb order
        let mut idxv = Vec::with_capacity(n);
        for b in 0..bb {
            for t in 0..tt {
                idxv.push(xb[b * tt + t] as usize);
            }
        }
        g[0].scatter_add_rows(&idxv, &dx);
        g
    }

    /// Batch-1 decode step with sliding KV cache (ring buffer).
    /// cache.k/cache.v: (n_ctx, d) rows in ring order; returns logits (V,).
    pub fn step(&self, byte: u8, ck: &mut Mat, cv: &mut Mat, clen: &mut usize, logits: &mut [f32]) {
        let d = self.d;
        let (nh, dh) = (self.nh, self.dh);
        let e = self.p.get("E");
        let mut xv = vec![0.0f32; d];
        {
            let src = e.row(byte as usize);
            let pos = self.pos.row((*clen).min(self.n_ctx - 1));
            for j in 0..d {
                xv[j] = src[j] + pos[j];
            }
        }
        let mut a1 = vec![0.0f32; d];
        ln_vec(&xv, self.p.get("g1").row(0), self.p.get("b1").row(0), &mut a1);
        let mut qkv = vec![0.0f32; 3 * d];
        matvec_cols(self.p.get("Wqkv"), &a1, self.p.get("bqkv").row(0), &mut qkv);
        // append k,v (ring)
        let slot = *clen % self.n_ctx;
        ck.row_mut(slot).copy_from_slice(&qkv[d..2 * d]);
        cv.row_mut(slot).copy_from_slice(&qkv[2 * d..3 * d]);
        *clen += 1;
        let cached = (*clen).min(self.n_ctx);
        let scale = (dh as f32).sqrt();
        let mut y = vec![0.0f32; d];
        for h in 0..nh {
            let qoff = h * dh;
            let q = &qkv[qoff..qoff + dh];
            let mut scores = vec![0.0f32; cached];
            let mut m = f32::NEG_INFINITY;
            for s in 0..cached {
                let ks = ck.row(s);
                let mut dot = 0.0f32;
                for c in 0..dh {
                    dot += q[c] * ks[qoff + c];
                }
                scores[s] = dot / scale;
                m = m.max(scores[s]);
            }
            let mut ssum = 0.0f32;
            for s in 0..cached {
                scores[s] = (scores[s] - m).exp();
                ssum += scores[s];
            }
            let yh = &mut y[h * dh..h * dh + dh];
            for s in 0..cached {
                let a = scores[s] / ssum;
                let vs = cv.row(s);
                for c in 0..dh {
                    yh[c] += a * vs[qoff + c];
                }
            }
        }
        let mut ao = vec![0.0f32; d];
        matvec_cols(self.p.get("Wo"), &y, self.p.get("bo").row(0), &mut ao);
        let mut h2 = vec![0.0f32; d];
        for j in 0..d {
            h2[j] = xv[j] + ao[j];
        }
        let mut a2 = vec![0.0f32; d];
        ln_vec(&h2, self.p.get("g2").row(0), self.p.get("b2").row(0), &mut a2);
        let mut f1 = vec![0.0f32; self.ff];
        matvec_cols(self.p.get("W1"), &a2, self.p.get("bf1").row(0), &mut f1);
        for v in f1.iter_mut() {
            *v = 0.5 * *v * (1.0 + (0.7978845608 * (*v + 0.044715 * *v * *v * *v)).tanh());
        }
        let mut f2 = vec![0.0f32; d];
        matvec_cols(self.p.get("W2"), &f1, self.p.get("bf2").row(0), &mut f2);
        let mut h3 = vec![0.0f32; d];
        for j in 0..d {
            h3[j] = h2[j] + f2[j];
        }
        matvec_cols(self.p.get("Wh"), &h3, self.p.get("bh").row(0), logits);
    }

    /// Windowed streaming eval (GPT-2 style chunked), protocol-identical to
    /// transformer.stream_nll_windowed: docs split at b"\n\n", fresh n_ctx
    /// windows, last byte of each window scored by the next window.
    pub fn stream_nll_windowed(&self, data: &[u8]) -> (f64, usize) {
        let c = self.n_ctx;
        let mut bounds = vec![0usize];
        let mut j = 0usize;
        while let Some(k) = find_sub(data, j, b"\n\n") {
            bounds.push(k + 2);
            j = k + 2;
        }
        bounds.push(data.len());
        let mut sum = 0.0f64;
        let mut cnt = 0usize;
        for wi in 0..bounds.len() - 1 {
            let (a, bnd) = (bounds[wi], bounds[wi + 1]);
            let mut s = a;
            while s < bnd {
                let end = (s + c).min(bnd);
                let chunk = &data[s..end];
                if chunk.len() >= 2 {
                    let act = self.forward(chunk, 1, chunk.len() - 1).unwrap();
                    let targets: Vec<usize> = chunk[1..].iter().map(|&x| x as usize).collect();
                    let (nll, _) = act.logits.softmax_xent(&targets);
                    sum += nll * (chunk.len() - 1) as f64;
                    cnt += chunk.len() - 1;
                }
                s += c;
            }
        }
        (sum / cnt.max(1) as f64, cnt)
    }

    pub fn save(&self, dir: &str) {
        std::fs::create_dir_all(dir).unwrap();
        let mut manifest = serde_json::Map::new();
        for (i, name) in self.p.names.iter().enumerate() {
            let m = &self.p.mats[i];
            let bytes: Vec<u8> = m.d.iter().flat_map(|f| f.to_le_bytes()).collect();
            std::fs::write(format!("{dir}/{name}.f32"), bytes).unwrap();
            let shape = if m.rows == 1 {
                serde_json::json!([m.cols])
            } else {
                serde_json::json!([m.rows, m.cols])
            };
            manifest.insert(name.clone(), shape);
        }
        std::fs::write(
            format!("{dir}/manifest.json"),
            serde_json::to_string_pretty(&serde_json::Value::Object(manifest)).unwrap(),
        )
        .unwrap();
    }
}

fn ln_vec(x: &[f32], g: &[f32], b: &[f32], out: &mut [f32]) {
    let d = x.len();
    let mut mu = 0.0f64;
    for v in x {
        mu += *v as f64;
    }
    mu /= d as f64;
    let mut var = 0.0f64;
    for v in x {
        let c = *v as f64 - mu;
        var += c * c;
    }
    var /= d as f64;
    let rs = (1.0 / (var + 1e-5).sqrt()) as f32;
    for j in 0..d {
        out[j] = (x[j] - mu as f32) * rs * g[j] + b[j];
    }
}

fn find_sub(data: &[u8], from: usize, pat: &[u8]) -> Option<usize> {
    if from + pat.len() > data.len() {
        return None;
    }
    (from..=data.len() - pat.len()).find(|&i| &data[i..i + pat.len()] == pat)
}
