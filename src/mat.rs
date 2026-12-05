//! f32 matrix layer: row-major Mat + strided sgemm wrappers + elementwise ops.
//! All GEMMs go through matrixmultiply (packed kernels, AVX2/AVX512-aware).
use matrixmultiply::sgemm;

#[derive(Clone)]
pub struct Mat {
    pub rows: usize,
    pub cols: usize,
    pub d: Vec<f32>,
}

impl Mat {
    pub fn zeros(rows: usize, cols: usize) -> Self {
        Mat { rows, cols, d: vec![0.0; rows * cols] }
    }

    pub fn from_vec(rows: usize, cols: usize, d: Vec<f32>) -> Self {
        assert_eq!(rows * cols, d.len(), "shape mismatch");
        Mat { rows, cols, d }
    }

    /// Load from a raw little-endian f32 file.
    pub fn from_f32_file(path: &std::path::Path, rows: usize, cols: usize) -> std::io::Result<Self> {
        let bytes = std::fs::read(path)?;
        assert_eq!(bytes.len() % 4, 0, "f32 file length not multiple of 4");
        let d: Vec<f32> = bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        Ok(Self::from_vec(rows, cols, d))
    }

    #[inline]
    pub fn row(&self, r: usize) -> &[f32] {
        &self.d[r * self.cols..(r + 1) * self.cols]
    }

    #[inline]
    pub fn row_mut(&mut self, r: usize) -> &mut [f32] {
        let c = self.cols;
        &mut self.d[r * c..(r + 1) * c]
    }

    /// sgemm with arbitrary strides: C[m,n] (strided) = alpha * A[m,k] * B[k,n] + beta*C
    #[allow(clippy::too_many_arguments)]
    pub fn sgemm_strided(
        m: usize,
        k: usize,
        n: usize,
        alpha: f32,
        a: *const f32,
        rsa: isize,
        csa: isize,
        b: *const f32,
        rsb: isize,
        csb: isize,
        beta: f32,
        c: *mut f32,
        rsc: isize,
        csc: isize,
    ) {
        unsafe {
            sgemm(m, k, n, alpha, a, rsa, csa, b, rsb, csb, beta, c, rsc, csc);
        }
    }

    /// C = self @ w.T ; self (m,k), w (n,k) -> (m,n).  [numpy: X @ W.T]
    pub fn mul_nt(&self, w: &Mat) -> Mat {
        let (m, k) = (self.rows, self.cols);
        let n = w.rows;
        debug_assert_eq!(k, w.cols);
        let mut c = Mat::zeros(m, n);
        Self::sgemm_strided(
            m, k, n, 1.0,
            self.d.as_ptr(), k as isize, 1,
            // W is (n,k) row-major; as B (k,n): B[ik][jn] = W[jn][ik]
            //   -> row stride (ik) = 1, col stride (jn) = k
            w.d.as_ptr(), 1, k as isize,
            0.0, c.d.as_mut_ptr(), n as isize, 1,
        );
        c
    }

    /// C = self @ w.T + bias ; self (m,k), w (n,k), bias (n,)
    pub fn mul_nt_b(&self, w: &Mat, bias: &[f32]) -> Mat {
        let mut c = self.mul_nt(w);
        let n = w.rows;
        for r in 0..c.rows {
            let row = c.row_mut(r);
            for j in 0..n {
                row[j] += bias[j];
            }
        }
        c
    }

    /// C = self @ b ; self (m,k), b (k,n) -> (m,n)
    pub fn mul_nn(&self, b: &Mat) -> Mat {
        let (m, k) = (self.rows, self.cols);
        let n = b.cols;
        debug_assert_eq!(k, b.rows);
        let mut c = Mat::zeros(m, n);
        Self::sgemm_strided(
            m, k, n, 1.0,
            self.d.as_ptr(), k as isize, 1,
            b.d.as_ptr(), n as isize, 1,
            0.0, c.d.as_mut_ptr(), n as isize, 1,
        );
        c
    }

    /// C = self @ b + bias ; self (m,k), b (k,n), bias (n,)
    pub fn mul_nn_b(&self, b: &Mat, bias: &[f32]) -> Mat {
        let mut c = self.mul_nn(b);
        c.add_bias_rows(bias);
        c
    }

    /// C = self.T @ b ; self (k,m), b (k,n) -> (m,n).  [numpy: A.T @ B for grads]
    pub fn mul_atb(&self, b: &Mat) -> Mat {
        let (k, m) = (self.rows, self.cols);
        let n = b.cols;
        debug_assert_eq!(k, b.rows);
        let mut c = Mat::zeros(m, n);
        Self::sgemm_strided(
            m, k, n, 1.0,
            self.d.as_ptr(), 1, m as isize, // A.T[i,j] = self[j][i]
            b.d.as_ptr(), n as isize, 1,
            0.0, c.d.as_mut_ptr(), n as isize, 1,
        );
        c
    }

    /// C = self.T @ b  where self is (k,m) viewed strided inside a wider buffer:
    /// element self[j][i] = ptr[j*rs + i*cs]  (rs=row stride, cs=col stride).
    /// Produces (m,n) = self.T (m,k) @ b (k,n).
    #[allow(clippy::too_many_arguments)]
    pub fn mul_atb_strided(
        ptr: *const f32,
        k: usize,
        m: usize,
        rs: isize,
        cs: isize,
        b: &Mat,
    ) -> Mat {
        let n = b.cols;
        debug_assert_eq!(k, b.rows);
        let mut c = Mat::zeros(m, n);
        Self::sgemm_strided(
            m, k, n, 1.0,
            ptr, cs, rs,
            b.d.as_ptr(), n as isize, 1,
            0.0, c.d.as_mut_ptr(), n as isize, 1,
        );
        c
    }

    /// like mul_nt but writes into a strided submatrix block (no extra copy):
    /// C[b_i + i][b_j + j] += self[i][k] * w[j][k] for the (m,n) block.
    pub fn mul_nt_into(&self, w: &Mat, c: &mut Mat, b_row: usize, b_col: usize) {
        let (m, k) = (self.rows, self.cols);
        let n = w.rows;
        debug_assert_eq!(k, w.cols);
        let rsc = c.cols as isize;
        let off = b_row * rsc as usize + b_col;
        Self::sgemm_strided(
            m, k, n, 1.0,
            self.d.as_ptr(), k as isize, 1,
            w.d.as_ptr(), 1, k as isize, // nt strides (see mul_nt)
            0.0,
            unsafe { c.d.as_mut_ptr().add(off) },
            rsc, 1,
        );
    }

    pub fn add_bias_rows(&mut self, bias: &[f32]) {
        for r in 0..self.rows {
            let row = self.row_mut(r);
            for (j, v) in row.iter_mut().enumerate() {
                *v += bias[j];
            }
        }
    }

    pub fn colsum(&self) -> Vec<f32> {
        let mut acc = vec![0.0f64; self.cols];
        for r in 0..self.rows {
            let row = self.row(r);
            for j in 0..self.cols {
                acc[j] += row[j] as f64;
            }
        }
        acc.into_iter().map(|x| x as f32).collect()
    }

    pub fn map_inplace(&mut self, f: impl Fn(f32) -> f32) {
        for v in self.d.iter_mut() {
            *v = f(*v);
        }
    }

    pub fn add_inplace(&mut self, other: &Mat) {
        assert_eq!(self.d.len(), other.d.len());
        for (a, b) in self.d.iter_mut().zip(other.d.iter()) {
            *a += b;
        }
    }

    pub fn scale_inplace(&mut self, s: f32) {
        for v in self.d.iter_mut() {
            *v *= s;
        }
    }

    pub fn sumsq_f64(&self) -> f64 {
        let mut s = 0.0f64;
        for chunk in self.d.chunks(64) {
            let mut acc = 0.0f64;
            for v in chunk {
                let x = *v as f64;
                acc += x * x;
            }
            s += acc;
        }
        s
    }

    /// np.add.at(self, idx, rows): scatter-add rows.
    pub fn scatter_add_rows(&mut self, idx: &[usize], rows: &Mat) {
        assert_eq!(idx.len(), rows.rows);
        for (i, &t) in idx.iter().enumerate() {
            let dst = self.row_mut(t);
            let src = rows.row(i);
            for (d, s) in dst.iter_mut().zip(src.iter()) {
                *d += s;
            }
        }
    }

    pub fn tanh_inplace(&mut self) {
        self.map_inplace(|x| x.tanh());
    }

    /// numpy model.py sigmoid: 1 / (1 + exp(-clip(x, -15, 15)))
    pub fn sigmoid_inplace(&mut self) {
        self.map_inplace(|x| {
            let x = x.clamp(-15.0, 15.0);
            1.0 / (1.0 + (-x).exp())
        });
    }

    /// tanh-approx GELU (nanoGPT formula)
    pub fn gelu_inplace(&mut self) {
        self.map_inplace(|x| 0.5 * x * (1.0 + (0.7978845608 * (x + 0.044715 * x * x * x)).tanh()));
    }

    pub fn gelu_grad_inplace(&mut self) {
        self.map_inplace(|x| {
            let inner = 0.7978845608 * (x + 0.044715 * x * x * x);
            let t = inner.tanh();
            let d_inner = 0.7978845608 * (1.0 + 0.134145 * x * x);
            0.5 * (1.0 + t) + 0.5 * x * (1.0 - t * t) * d_inner
        });
    }

    /// softmax-xent rows: returns (mean nll over rows in f64, dlogits f32).
    /// Mirrors model.py softmax_xent exactly (lse in f64).
    pub fn softmax_xent(&self, targets: &[usize]) -> (f64, Mat) {
        let n = self.rows;
        let v = self.cols;
        assert_eq!(n, targets.len());
        let mut nll_sum = 0.0f64;
        let mut dl = Mat::zeros(n, v);
        for r in 0..n {
            let lg = self.row(r);
            let mut m = f64::NEG_INFINITY;
            for x in lg {
                m = m.max(*x as f64);
            }
            let mut lse = m;
            let mut exps = vec![0.0f64; v];
            let mut s = 0.0f64;
            for (j, x) in lg.iter().enumerate() {
                let e = (*x as f64 - m).exp();
                exps[j] = e;
                s += e;
            }
            lse += s.ln();
            let t = targets[r];
            nll_sum += lse - lg[t] as f64;
            let inv = (1.0 / n as f64) as f32;
            for (j, e) in exps.iter().enumerate() {
                dl.d[r * v + j] = (*e / s as f64) as f32 * inv;
            }
            dl.d[r * v + t] -= inv;
        }
        (nll_sum / n as f64, dl)
    }
}

/// out[j] = sum_k w[j,k] * x[k] + bias[j]   (x @ W.T with W (n,k) row-major)
pub fn matvec_rows(w: &Mat, x: &[f32], bias: &[f32], out: &mut [f32]) {
    let n = w.rows;
    let k = w.cols;
    for j in 0..n {
        let row = w.row(j);
        let mut s = 0.0f32;
        for c in 0..k {
            s += row[c] * x[c];
        }
        out[j] = s + bias[j];
    }
}

/// out[j] = sum_k x[k] * w[k,j] + bias[j]   (x @ W with W (k,n) row-major)
pub fn matvec_cols(w: &Mat, x: &[f32], bias: &[f32], out: &mut [f32]) {
    let k = w.rows;
    let n = w.cols;
    for j in 0..n {
        out[j] = bias[j];
    }
    for c in 0..k {
        let xv = x[c];
        let row = w.row(c);
        for j in 0..n {
            out[j] += xv * row[j];
        }
    }
}

#[cfg(test)]
mod gemm_tests {
    use super::*;
    #[test]
    fn mul_nt_matches_naive() {
        let a = Mat::from_vec(3, 4, (0..12).map(|i| i as f32 * 0.5 - 1.0).collect());
        let w = Mat::from_vec(2, 4, (0..8).map(|i| (i as f32 * 0.25 - 0.5).signum() * (i as f32 + 1.0) * 0.1).collect());
        let c = a.mul_nt(&w);
        for i in 0..3 {
            for j in 0..2 {
                let mut s = 0.0;
                for kk in 0..4 {
                    s += a.d[i * 4 + kk] * w.d[j * 4 + kk];
                }
                assert!((c.d[i * 2 + j] - s).abs() < 1e-4, "({i},{j}) {} vs {s}", c.d[i * 2 + j]);
            }
        }
    }
    #[test]
    fn mul_nt_into_strided_ok() {
        let a = Mat::from_vec(2, 3, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let w = Mat::from_vec(2, 3, vec![1.0, 0.0, -1.0, 0.5, 1.0, 2.0]);
        let mut c = Mat::zeros(2, 6);
        a.mul_nt_into(&w, &mut c, 0, 3);
        // block at cols 3..6: row0 = [1*1+2*0+3*(-1), 1*.5+2*1+3*2] = [-2, 8.5]
        assert!((c.d[0 * 6 + 3] - (-2.0)).abs() < 1e-5);
        assert!((c.d[0 * 6 + 4] - 8.5).abs() < 1e-5);
    }
}
