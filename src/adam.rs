//! Adam optimizer, arithmetic mirrors model.py Adam exactly:
//! f64 global-norm clip (scale cast f32), f32 m/v updates, f64 bias-correction
//! constants rounded to f32 before division.

use crate::mat::Mat;

pub struct Adam {
    pub lr: f32,
    pub b1: f64,
    pub b2: f64,
    pub eps: f64,
    pub clip: f64,
    pub m: Vec<Mat>,
    pub v: Vec<Mat>,
    pub t: u64,
}

impl Adam {
    pub fn new(skeleton: &[Mat], lr: f64) -> Self {
        Adam {
            lr: lr as f32,
            b1: 0.9,
            b2: 0.999,
            eps: 1e-8,
            clip: 1.0,
            m: skeleton.iter().map(|x| Mat::zeros(x.rows, x.cols)).collect(),
            v: skeleton.iter().map(|x| Mat::zeros(x.rows, x.cols)).collect(),
            t: 0,
        }
    }

    /// One step over all param mats. Returns the pre-clip global norm (f64).
    pub fn step(&mut self, params: &mut [Mat], grads: &[Mat]) -> f64 {
        debug_assert_eq!(params.len(), grads.len());
        let mut sq = 0.0f64;
        for g in grads {
            sq += g.sumsq_f64();
        }
        let gn = sq.sqrt();
        let sc: f32 = if gn > self.clip { (self.clip / gn) as f32 } else { 1.0 };
        self.t += 1;
        let b1t = 1.0 - self.b1.powi(self.t as i32);
        let b2t = 1.0 - self.b2.powi(self.t as i32);
        let b1t32 = b1t as f32;
        let b2t32 = b2t as f32;
        let (b1_32, b2_32) = (self.b1 as f32, self.b2 as f32);
        let om1 = 1.0f32 - b1_32;
        let om2 = 1.0f32 - b2_32;
        let lr = self.lr;
        let eps32 = self.eps as f32;
        for (((p, g), m), v) in params
            .iter_mut()
            .zip(grads.iter())
            .zip(self.m.iter_mut())
            .zip(self.v.iter_mut())
        {
            for j in 0..p.d.len() {
                let gv = g.d[j] * sc;
                m.d[j] = b1_32 * m.d[j] + om1 * gv;
                v.d[j] = b2_32 * v.d[j] + om2 * (gv * gv);
                let mhat = m.d[j] / b1t32;
                let vhat = v.d[j] / b2t32;
                p.d[j] -= lr * mhat / (vhat.sqrt() + eps32);
            }
        }
        gn
    }
}
