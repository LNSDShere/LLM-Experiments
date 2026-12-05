//! Cho GRU byte-LM (d=128), exact port of wu5/lns1/model.py GRU:
//!   r = sigmoid(git + (h@Whr.T + bhr))
//!   z = sigmoid(giz + (h@Whz.T + bhz))
//!   n = tanh(gin + r*(h@Whn.T + bhn))
//!   h = (1-z)*n + z*h ;  logits = h@W2.T + b2
//! Row layout inside a window: t-major, row = t*B + b (contiguous per-t blocks).
use crate::mat::{matvec_rows, Mat};
use crate::util::ParamStore;

pub const V: usize = 256;

// param order (matches export manifest): E,Wir,bir,Wiz,biz,Win,bin,Whr,bhr,Whz,bhz,Whn,bhn,W2,b2
pub const GRU_NAMES: [&str; 15] = [
    "E", "Wir", "bir", "Wiz", "biz", "Win", "bin", "Whr", "bhr", "Whz", "bhz", "Whn", "bhn", "W2", "b2",
];

pub struct Gru {
    pub p: ParamStore,
    pub wrz: Mat, // stacked [Whr; Whz] (2d, d)
    pub w3: Mat,  // stacked [Wir; Wiz; Win] (3d, d)
    pub brz: Vec<f32>,
    pub d: usize,
}

pub struct GruAct {
    pub b: usize,
    pub t: usize,
    pub d: usize,
    pub x_all: Mat, // (TB, d)
    pub gi: Mat,    // (TB, 3d)
    pub r_all: Mat, // (TB, d)
    pub z_all: Mat,
    pub n_all: Mat,
    pub hn_all: Mat,
    pub h_all: Mat,
    pub logits: Mat, // (TB, V)
}

#[inline]
pub fn ridx(b: usize, t: usize, bb: usize) -> usize {
    t * bb + b
}

/// Reorder (B,T)-row-major targets into the GRU's t-major row order.
pub fn tm_targets(tb: &[u8], bb: usize, tt: usize) -> Vec<usize> {
    let mut v = Vec::with_capacity(bb * tt);
    for t in 0..tt {
        for b in 0..bb {
            v.push(tb[b * tt + t] as usize);
        }
    }
    v
}

impl Mat {
    /// (rows_in_block, d) block starting at row t_row, times w (d, n) -> (rows, n)
    pub fn block_mul_nn(&self, t_row: usize, rows: usize, w: &Mat) -> Mat {
        let d = self.cols;
        let n = w.cols;
        let mut c = Mat::zeros(rows, n);
        unsafe {
            let a = self.d.as_ptr().add(t_row * d);
            Mat::sgemm_strided(
                rows, d, n, 1.0,
                a, d as isize, 1,
                w.d.as_ptr(), n as isize, 1,
                0.0, c.d.as_mut_ptr(), n as isize, 1,
            );
        }
        c
    }
}

impl Gru {
    pub fn new(params_dir: &str) -> Self {
        let mut p = ParamStore::load_dir(params_dir);
        // manifest was parsed into a BTreeMap (alphabetical); reorder mats to
        // the canonical GRU_NAMES order used by the index-based backward.
        let mut ordered = Vec::with_capacity(p.mats.len());
        for name in GRU_NAMES.iter() {
            let i = p.names.iter().position(|n| n == name).unwrap_or_else(|| panic!("missing param {name}"));
            ordered.push(p.mats[i].clone());
        }
        p.names = GRU_NAMES.iter().map(|s| s.to_string()).collect();
        p.mats = ordered;
        let d = p.get("Wir").rows;
        let mut wrz = Mat::zeros(2 * d, d);
        for j in 0..d {
            wrz.row_mut(j).copy_from_slice(p.get("Whr").row(j));
            wrz.row_mut(d + j).copy_from_slice(p.get("Whz").row(j));
        }
        let mut w3 = Mat::zeros(3 * d, d);
        for (gi, name) in ["Wir", "Wiz", "Win"].iter().enumerate() {
            let w = p.get(name);
            for j in 0..d {
                w3.row_mut(gi * d + j).copy_from_slice(w.row(j));
            }
        }
        let mut brz = Vec::with_capacity(2 * d);
        brz.extend_from_slice(p.get("bhr").row(0));
        brz.extend_from_slice(p.get("bhz").row(0));
        Gru { p, wrz, w3, brz, d }
    }

    pub fn init_state(&self, batch: usize) -> Mat {
        Mat::zeros(batch, self.d)
    }

    /// Rebuild the derived stacked views (wrz, w3) after weight updates.
    pub fn refresh_derived(&mut self) {
        let d = self.d;
        for j in 0..d {
            self.wrz.row_mut(j).copy_from_slice(self.p.get("Whr").row(j));
            self.wrz.row_mut(d + j).copy_from_slice(self.p.get("Whz").row(j));
            self.w3.row_mut(j).copy_from_slice(self.p.get("Wir").row(j));
            self.w3.row_mut(d + j).copy_from_slice(self.p.get("Wiz").row(j));
            self.w3.row_mut(2 * d + j).copy_from_slice(self.p.get("Win").row(j));
        }
    }

    /// Training forward over one window. xb: (B, T) row-major bytes.
    pub fn forward(&self, xb: &[u8], bb: usize, tt: usize) -> GruAct {
        let d = self.d;
        let n = bb * tt;
        let mut act = GruAct {
            b: bb,
            t: tt,
            d,
            x_all: Mat::zeros(n, d),
            gi: Mat::zeros(n, 3 * d),
            r_all: Mat::zeros(n, d),
            z_all: Mat::zeros(n, d),
            n_all: Mat::zeros(n, d),
            hn_all: Mat::zeros(n, d),
            h_all: Mat::zeros(n, d),
            logits: Mat::zeros(n, V),
        };
        // embedding gather (t-major)
        let e = self.p.get("E");
        for t in 0..tt {
            for b in 0..bb {
                let byte = xb[b * tt + t] as usize;
                act.x_all.row_mut(ridx(b, t, bb)).copy_from_slice(e.row(byte));
            }
        }
        // input-side gates: X @ W.T + b into GI blocks
        act.x_all.mul_nt_into(self.p.get("Wir"), &mut act.gi, 0, 0);
        act.x_all.mul_nt_into(self.p.get("Wiz"), &mut act.gi, 0, d);
        act.x_all.mul_nt_into(self.p.get("Win"), &mut act.gi, 0, 2 * d);
        for (gate, name) in [(0usize, "bir"), (d, "biz"), (2 * d, "bin")] {
            let bias = self.p.get(name).row(0).to_vec();
            for r in 0..n {
                let base = r * 3 * d + gate;
                for j in 0..d {
                    act.gi.d[base + j] += bias[j];
                }
            }
        }
        // recurrence
        let mut h = self.init_state(bb);
        let mut whh = Mat::zeros(bb, 2 * d);
        for t in 0..tt {
            h.mul_nt_into(&self.wrz, &mut whh, 0, 0);
            for j in 0..2 * d {
                let bj = self.brz[j];
                for r in 0..bb {
                    whh.d[r * 2 * d + j] += bj;
                }
            }
            h.mul_nt_into(self.p.get("Whn"), &mut act.hn_all, t * bb, 0);
            // hn_in cache INCLUDES the bias (mirrors python Hn_in_all) — the
            // backward's dr adjoint reads it from here.
            let hn_bias = self.p.get("bhn").row(0).to_vec();
            for b in 0..bb {
                let base = (t * bb + b) * d;
                for j in 0..d {
                    act.hn_all.d[base + j] += hn_bias[j];
                }
            }
            let mut hv_next = vec![0.0f32; bb * d];
            for b in 0..bb {
                let r0 = ridx(b, t, bb);
                let gi_r = r0 * 3 * d;
                let git = &act.gi.d[gi_r..gi_r + d];
                let giz = &act.gi.d[gi_r + d..gi_r + 2 * d];
                let gin = &act.gi.d[gi_r + 2 * d..gi_r + 3 * d];
                let whr = &whh.d[b * 2 * d..b * 2 * d + d];
                let whz = &whh.d[b * 2 * d + d..b * 2 * d + 2 * d];
                let hprev = h.row(b).to_vec();
                let hnv = act.hn_all.row(r0).to_vec();
                let mut rv = vec![0.0f32; d];
                let mut zv = vec![0.0f32; d];
                let mut nv = vec![0.0f32; d];
                for j in 0..d {
                    rv[j] = 1.0 / (1.0 + (-(git[j] + whr[j]).clamp(-15.0, 15.0)).exp());
                    zv[j] = 1.0 / (1.0 + (-(giz[j] + whz[j]).clamp(-15.0, 15.0)).exp());
                    nv[j] = (gin[j] + rv[j] * hnv[j]).tanh();
                }
                let hrow = (0..d)
                    .map(|j| (1.0 - zv[j]) * nv[j] + zv[j] * hprev[j])
                    .collect::<Vec<f32>>();
                act.r_all.row_mut(r0).copy_from_slice(&rv);
                act.z_all.row_mut(r0).copy_from_slice(&zv);
                act.n_all.row_mut(r0).copy_from_slice(&nv);
                act.h_all.row_mut(r0).copy_from_slice(&hrow);
                hv_next[b * d..b * d + d].copy_from_slice(&hrow);
            }
            h.d.copy_from_slice(&hv_next);
        }
        act.logits = act.h_all.mul_nt_b(self.p.get("W2"), self.p.get("b2").row(0));
        act
    }

    /// Backward; returns grads in self.p.names order.
    pub fn backward(&self, act: &GruAct, xb: &[u8], dlogits: &Mat) -> Vec<Mat> {
        let d = self.d;
        let (bb, tt) = (act.b, act.t);
        let n = bb * tt;
        let mut g = self.p.clone_mats();
        for m in g.iter_mut() {
            m.d.iter_mut().for_each(|x| *x = 0.0);
        }
        // head: dW2 += dlog.T @ H ; db2 ; dH = dlog @ W2
        let dw2 = dlogits.mul_atb(&act.h_all);
        for (a, b) in g[13].d.iter_mut().zip(dw2.d.iter()) {
            *a += b;
        }
        g[14].d.copy_from_slice(&dlogits.colsum());
        let dh = dlogits.mul_nn(self.p.get("W2")); // (TB, d)
        // recurrent backward
        let mut dh_next = Mat::zeros(bb, d);
        let mut dgi = Mat::zeros(n, 3 * d);
        let mut dr_all = Mat::zeros(n, d);
        let mut dz_all = Mat::zeros(n, d);
        let mut dhn_all = Mat::zeros(n, d); // dhn_in = dpre_n * r (for Whn/bhn)
        let mut dpre_all = Mat::zeros(n, d); // dpre_n (for Win/bin)
        for t in (0..tt).rev() {
            for b in 0..bb {
                let r0 = ridx(b, t, bb);
                let dh_v = dh.row(r0);
                let dhnx = dh_next.row(b);
                let zv = act.z_all.row(r0);
                let nv = act.n_all.row(r0);
                let rv = act.r_all.row(r0);
                let hn = act.hn_all.row(r0);
                let hprev: &[f32] = if t > 0 {
                    act.h_all.row((t - 1) * bb + b)
                } else {
                    // zeros row of length d
                    &ZERO_ROW[..]
                };
                let mut dr_pre = vec![0.0f32; d];
                let mut dz_pre = vec![0.0f32; d];
                let mut dhn_in = vec![0.0f32; d];
                let mut dpre_n = vec![0.0f32; d];
                for j in 0..d {
                    let dhj = dh_v[j] + dhnx[j];
                    let dn = dhj * (1.0 - zv[j]);
                    let dz = dhj * (hprev[j] - nv[j]);
                    let dpn = dn * (1.0 - nv[j] * nv[j]);
                    dpre_n[j] = dpn;
                    dhn_in[j] = dpn * rv[j];
                    let dr = dpn * hn[j]; // r enters only through the n-gate
                    dr_pre[j] = dr * rv[j] * (1.0 - rv[j]);
                    dz_pre[j] = dz * zv[j] * (1.0 - zv[j]);
                }
                let gi_r = r0 * 3 * d;
                dgi.d[gi_r..gi_r + d].copy_from_slice(&dr_pre);
                dgi.d[gi_r + d..gi_r + 2 * d].copy_from_slice(&dz_pre);
                dgi.d[gi_r + 2 * d..gi_r + 3 * d].copy_from_slice(&dpre_n);
                dr_all.row_mut(r0).copy_from_slice(&dr_pre);
                dz_all.row_mut(r0).copy_from_slice(&dz_pre);
                dhn_all.row_mut(r0).copy_from_slice(&dhn_in);
                dpre_all.row_mut(r0).copy_from_slice(&dpre_n);
            }
            // dh_next for the t-batch: dz_pre@Whz + dr_pre@Whr + dhn_in@Whn + dh*z
            // where dh is the TOTAL adjoint (dH + incoming dh_next) — python:
            //   dh = dH[:, t] + dh_next ; dh_next = ... + dh * z
            let dzn = dz_all.block_mul_nn(t * bb, bb, self.p.get("Whz"));
            let drr = dr_all.block_mul_nn(t * bb, bb, self.p.get("Whr"));
            let dhnn = dhn_all.block_mul_nn(t * bb, bb, self.p.get("Whn"));
            let dh_prev_step = dh_next.clone();
            for b in 0..bb {
                let r0 = ridx(b, t, bb);
                let dh_v = dh.row(r0);
                let dhnx_old = dh_prev_step.row(b);
                let zv = act.z_all.row(r0);
                let dnx = dh_next.row_mut(b);
                for j in 0..d {
                    let dh_tot = dh_v[j] + dhnx_old[j];
                    dnx[j] = dzn.d[b * d + j] + drr.d[b * d + j] + dhnn.d[b * d + j] + dh_tot * zv[j];
                }
            }
        }
        // input-side grads
        let dwir = dr_all.mul_atb(&act.x_all);
        let dwiz = dz_all.mul_atb(&act.x_all);
        let dwin = dpre_all.mul_atb(&act.x_all);
        for (a, b) in g[1].d.iter_mut().zip(dwir.d.iter()) {
            *a += b;
        }
        for (a, b) in g[3].d.iter_mut().zip(dwiz.d.iter()) {
            *a += b;
        }
        for (a, b) in g[5].d.iter_mut().zip(dwin.d.iter()) {
            *a += b;
        }
        g[2].d.copy_from_slice(&dr_all.colsum());
        g[4].d.copy_from_slice(&dz_all.colsum());
        g[6].d.copy_from_slice(&dpre_all.colsum());
        // hidden-side grads vs h_prev
        let hp_all = h_prev_all(&act.h_all, bb, tt);
        let dwhr = dr_all.mul_atb(&hp_all);
        let dwhz = dz_all.mul_atb(&hp_all);
        let dwhn = dhn_all.mul_atb(&hp_all);
        for (a, b) in g[7].d.iter_mut().zip(dwhr.d.iter()) {
            *a += b;
        }
        for (a, b) in g[9].d.iter_mut().zip(dwhz.d.iter()) {
            *a += b;
        }
        for (a, b) in g[11].d.iter_mut().zip(dwhn.d.iter()) {
            *a += b;
        }
        g[8].d.copy_from_slice(&dr_all.colsum());
        g[10].d.copy_from_slice(&dz_all.colsum());
        g[12].d.copy_from_slice(&dhn_all.colsum());
        // dX = dGI @ [Wir;Wiz;Win], scatter into E
        let dx = dgi.mul_nn(&self.w3); // (TB, d)
        let mut idxv = Vec::with_capacity(n);
        for t in 0..tt {
            for b in 0..bb {
                idxv.push(xb[b * tt + t] as usize);
            }
        }
        g[0].scatter_add_rows(&idxv, &dx);
        g
    }

    /// Batch-1 decode step: byte in, logits (V,) out, new state.
    pub fn step(&self, byte: u8, h: &[f32], logits: &mut [f32]) -> Vec<f32> {
        let d = self.d;
        let mut x = vec![0.0f32; d];
        x.copy_from_slice(self.p.get("E").row(byte as usize));
        let mut r = vec![0.0f32; d];
        let mut z = vec![0.0f32; d];
        let mut hn = vec![0.0f32; d];
        let mut tmp = vec![0.0f32; d];
        matvec_rows(self.p.get("Wir"), &x, self.p.get("bir").row(0), &mut r);
        matvec_rows(self.p.get("Whr"), h, self.p.get("bhr").row(0), &mut tmp);
        for j in 0..d {
            r[j] = 1.0 / (1.0 + (-(r[j] + tmp[j]).clamp(-15.0, 15.0)).exp());
        }
        matvec_rows(self.p.get("Wiz"), &x, self.p.get("biz").row(0), &mut z);
        matvec_rows(self.p.get("Whz"), h, self.p.get("bhz").row(0), &mut tmp);
        for j in 0..d {
            z[j] = 1.0 / (1.0 + (-(z[j] + tmp[j]).clamp(-15.0, 15.0)).exp());
        }
        matvec_rows(self.p.get("Win"), &x, self.p.get("bin").row(0), &mut tmp); // gin
        matvec_rows(self.p.get("Whn"), h, self.p.get("bhn").row(0), &mut hn);
        let mut n = vec![0.0f32; d];
        let mut hnew = vec![0.0f32; d];
        for j in 0..d {
            n[j] = (tmp[j] + r[j] * hn[j]).tanh();
            hnew[j] = (1.0 - z[j]) * n[j] + z[j] * h[j];
        }
        matvec_rows(self.p.get("W2"), &hnew, self.p.get("b2").row(0), logits);
        hnew
    }

    /// Streaming eval: batch-1, state carried, reset at b"\n\n" (j>=2).
    /// Returns (mean nats/byte over scored positions, count).
    pub fn stream_nll(&self, data: &[u8]) -> (f64, usize) {
        let mut h = vec![0.0f32; self.d];
        let mut logits = vec![0.0f32; V];
        let mut sum = 0.0f64;
        let mut cnt = 0usize;
        for j in 0..data.len() {
            if j >= 2 && data[j - 2] == b'\n' && data[j - 1] == b'\n' {
                h.iter_mut().for_each(|x| *x = 0.0);
            }
            h = self.step(data[j], &h, &mut logits);
            if j + 1 < data.len() {
                let mut m = f64::NEG_INFINITY;
                for l in logits.iter() {
                    m = m.max(*l as f64);
                }
                let mut s = 0.0f64;
                for l in logits.iter() {
                    s += (*l as f64 - m).exp();
                }
                let lse = m + s.ln();
                sum += lse - logits[data[j + 1] as usize] as f64;
                cnt += 1;
            }
        }
        (sum / cnt.max(1) as f64, cnt)
    }

    /// Save current params to dir (manifest + f32 files).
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

/// Public constructor from a manifest-ordered mat list (reorders internally).
pub fn gru_from_mats_public(names: &[String], mats: Vec<Mat>) -> Gru {
    let mut ps = ParamStore { names: names.to_vec(), mats };
    // reorder to canonical GRU_NAMES order if needed
    let mut ordered = Vec::with_capacity(ps.mats.len());
    for name in GRU_NAMES.iter() {
        let i = ps.names.iter().position(|n| n == name).unwrap_or_else(|| panic!("missing {name}"));
        ordered.push(ps.mats[i].clone());
    }
    ps.names = GRU_NAMES.iter().map(|s| s.to_string()).collect();
    ps.mats = ordered;
    let d = ps.get("Wir").rows;
    let wrz = Mat::zeros(2 * d, d);
    let w3 = Mat::zeros(3 * d, d);
    let mut g = Gru { p: ps, wrz, w3, brz: vec![0.0; 2 * d], d };
    g.refresh_derived();
    g
}

static ZERO_ROW: [f32; 16384] = [0.0; 16384];

fn h_prev_all(h_all: &Mat, bb: usize, tt: usize) -> Mat {
    let d = h_all.cols;
    let mut m = Mat::zeros(bb * tt, d);
    for t in 1..tt {
        for b in 0..bb {
            let dst = m.row_mut(t * bb + b);
            let src = h_all.row((t - 1) * bb + b);
            dst.copy_from_slice(src);
        }
    }
    m
}
