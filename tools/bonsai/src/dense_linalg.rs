//! Shared dense linear algebra primitives backed by `faer` with `Par::Seq` determinism.
#![forbid(unsafe_code)]

use faer::linalg::solvers::Llt;
use faer::prelude::Solve as _;
use faer::reborrow::ReborrowMut as _;
use faer::{Accum, Mat, MatMut, MatRef, Par, Side};

/// Cholesky (`L L^T`) factor of a finite symmetric positive-definite `f64` matrix.
pub(crate) struct CholeskyFactor {
    n: usize,
    llt: Option<Llt<f64>>,
}

impl CholeskyFactor {
    /// Factors a row-major `n x n` symmetric positive-definite matrix.
    pub(crate) fn from_row_major_f64(
        mat: &[f64],
        n: usize,
        non_pd_err: &str,
    ) -> crate::Result<Self> {
        let expected_len = n
            .checked_mul(n)
            .ok_or("Cholesky matrix dimensions overflow.")?;
        if mat.len() != expected_len {
            return Err("Cholesky input shape mismatch.".into());
        }
        if !mat.iter().all(|v| v.is_finite()) {
            return Err("Nonfinite entry in Cholesky input matrix.".into());
        }
        if n == 0 {
            return Ok(Self { n: 0, llt: None });
        }
        let mat_ref = MatRef::from_row_major_slice(mat, n, n);
        let llt = mat_ref
            .llt(Side::Lower)
            .map_err(|_| non_pd_err.to_owned())?;
        Ok(Self { n, llt: Some(llt) })
    }

    /// Factors an `n x n` symmetric positive-definite matrix stored as row vectors.
    pub(crate) fn from_rows_f64(rows: &[Vec<f64>], non_pd_err: &str) -> crate::Result<Self> {
        let n = rows.len();
        if n == 0 {
            return Ok(Self { n: 0, llt: None });
        }
        let total = n
            .checked_mul(n)
            .ok_or("Cholesky row matrix dimensions overflow.")?;
        let mut flat = Vec::new();
        flat.try_reserve_exact(total)
            .map_err(|err| format!("Cannot allocate Cholesky buffer: {err}"))?;
        for row in rows {
            if row.len() != n {
                return Err("Cholesky row matrix shape mismatch.".into());
            }
            flat.extend_from_slice(row);
        }
        Self::from_row_major_f64(&flat, n, non_pd_err)
    }

    /// Solves `A x = rhs` in place using the retained Cholesky factor.
    pub(crate) fn solve_in_place_f64(&self, rhs: &mut [f64]) -> crate::Result<()> {
        if rhs.len() != self.n {
            return Err("Cholesky RHS vector length mismatch.".into());
        }
        if !rhs.iter().all(|v| v.is_finite()) {
            return Err("Nonfinite entry in Cholesky RHS vector.".into());
        }
        let Some(llt) = &self.llt else {
            return Ok(());
        };
        llt.solve_in_place(MatMut::from_column_major_slice_mut(rhs, self.n, 1));
        Ok(())
    }
}

/// Computes symmetric eigendecomposition of an `n x n` row-major `f64` matrix.
///
/// Returns `(eigenvalues_descending, eigenvectors_as_columns)` with eigenvalues
/// clamped to `>= 0.0` for positive semidefinite Gram matrices.
pub(crate) fn symmetric_eigen_psd_f64(
    matrix: &[f64],
    n: usize,
) -> crate::Result<(Vec<f64>, Vec<Vec<f64>>)> {
    let expected_len = n
        .checked_mul(n)
        .ok_or("Symmetric eigensolver matrix dimensions overflow.")?;
    if matrix.len() != expected_len {
        return Err("Symmetric eigensolver input shape mismatch.".into());
    }
    if !matrix.iter().all(|v| v.is_finite()) {
        return Err("Nonfinite entry in symmetric Gram matrix.".into());
    }
    if n == 0 {
        return Ok((Vec::new(), Vec::new()));
    }
    if matrix.iter().all(|&v| v == 0.0) {
        let cols = (0..n)
            .map(|col| {
                let mut vec_col = vec![0.0_f64; n];
                vec_col[col] = 1.0;
                vec_col
            })
            .collect();
        return Ok((vec![0.0_f64; n], cols));
    }

    let mat_ref = MatRef::from_row_major_slice(matrix, n, n);
    let eigen = mat_ref
        .self_adjoint_eigen(Side::Lower)
        .map_err(|err| format!("Symmetric eigendecomposition failed: {err:?}"))?;
    let s = eigen.S().column_vector();
    let u = eigen.U();

    let mut eigenvalues = Vec::with_capacity(n);
    let mut eigvecs = Vec::with_capacity(n);
    for col in (0..n).rev() {
        let lambda = s[col];
        if !lambda.is_finite() {
            return Err("Nonfinite eigenvalue returned by symmetric eigensolver.".into());
        }
        eigenvalues.push(lambda.max(0.0));
        let mut vec_col = Vec::with_capacity(n);
        for row in 0..n {
            vec_col.push(u[(row, col)]);
        }
        eigvecs.push(vec_col);
    }
    Ok((eigenvalues, eigvecs))
}

/// Truncated thin SVD factors `M = sum_k sigmas[k] * u_cols[k] * v_cols[k]^T`.
pub(crate) struct ThinSvd {
    pub(crate) sigmas: Vec<f64>,
    pub(crate) u_cols: Vec<Vec<f64>>,
    pub(crate) v_cols: Vec<Vec<f64>>,
    pub(crate) total_energy: f64,
}

/// Computes thin SVD of a row-major `rows x cols` `f64` matrix, retaining
/// singular values satisfying `sigma > frob_norm * rel_tol`.
pub(crate) fn thin_svd_f64(
    row_major: &[f64],
    rows: usize,
    cols: usize,
    rel_tol: f64,
) -> crate::Result<ThinSvd> {
    let expected_len = rows
        .checked_mul(cols)
        .ok_or("Thin SVD matrix dimensions overflow.")?;
    if row_major.len() != expected_len {
        return Err("Thin SVD input shape mismatch.".into());
    }
    if !rel_tol.is_finite() || rel_tol < 0.0 {
        return Err("Thin SVD relative tolerance must be finite and nonnegative.".into());
    }
    if !row_major.iter().all(|v| v.is_finite()) {
        return Err("Nonfinite entry in thin SVD input matrix.".into());
    }
    let total_energy: f64 = row_major.iter().map(|&v| v * v).sum();
    if !total_energy.is_finite() {
        return Err("Thin SVD Frobenius energy overflowed f64.".into());
    }
    if rows == 0 || cols == 0 || total_energy == 0.0 {
        return Ok(ThinSvd {
            sigmas: Vec::new(),
            u_cols: Vec::new(),
            v_cols: Vec::new(),
            total_energy: 0.0,
        });
    }

    let mat_ref = MatRef::from_row_major_slice(row_major, rows, cols);
    let svd = mat_ref
        .thin_svd()
        .map_err(|err| format!("Thin SVD decomposition failed: {err:?}"))?;
    let s = svd.S().column_vector();
    let u = svd.U();
    let v = svd.V();

    let min_dim = rows.min(cols);
    let sigma_thresh = total_energy.sqrt() * rel_tol;
    let mut sigmas = Vec::with_capacity(min_dim);
    let mut u_cols = Vec::with_capacity(min_dim);
    let mut v_cols = Vec::with_capacity(min_dim);

    for k in 0..min_dim {
        let sigma = s[k];
        if sigma.is_finite() && sigma > sigma_thresh {
            sigmas.push(sigma);
            u_cols.push((0..rows).map(|r| u[(r, k)]).collect());
            v_cols.push((0..cols).map(|c| v[(c, k)]).collect());
        }
    }

    Ok(ThinSvd {
        sigmas,
        u_cols,
        v_cols,
        total_energy,
    })
}

/// Rank-revealing thin QR factors `M = Q * R` in original column order.
pub(crate) struct ThinQr {
    pub(crate) q_cols: Vec<Vec<f64>>,
    pub(crate) r_row_major: Vec<f64>,
}

/// Computes rank-revealing thin QR via column-pivoted QR, keeping columns
/// with `|R[i, i]| > |R[0, 0]| * rel_tol` and unpermuting `R` to original order.
pub(crate) fn thin_qr_columns_f64(cols: &[Vec<f64>], rel_tol: f64) -> crate::Result<ThinQr> {
    if !rel_tol.is_finite() || rel_tol < 0.0 {
        return Err("Thin QR relative tolerance must be finite and nonnegative.".into());
    }
    let n_cols = cols.len();
    if n_cols == 0 {
        return Ok(ThinQr {
            q_cols: Vec::new(),
            r_row_major: Vec::new(),
        });
    }
    let n_rows = cols[0].len();
    for col in cols {
        if col.len() != n_rows {
            return Err("Thin QR column length mismatch.".into());
        }
    }
    if n_rows == 0 {
        return Ok(ThinQr {
            q_cols: Vec::new(),
            r_row_major: Vec::new(),
        });
    }

    let mut any_nonzero = false;
    for col in cols {
        for &v in col {
            if !v.is_finite() {
                return Err("Nonfinite value encountered during thin QR.".into());
            }
            if v != 0.0 {
                any_nonzero = true;
            }
        }
    }
    if !any_nonzero {
        return Ok(ThinQr {
            q_cols: Vec::new(),
            r_row_major: Vec::new(),
        });
    }

    let mat = Mat::from_fn(n_rows, n_cols, |r, j| cols[j][r]);
    let qr = mat.as_ref().col_piv_qr();
    let thin_q = qr.compute_thin_Q();
    let thin_r = qr.thin_R();
    let (_, inv_perm) = qr.P().arrays();

    let max_k = n_rows.min(n_cols);
    let r00 = thin_r[(0, 0)].abs();
    if !r00.is_finite() || r00 == 0.0 {
        return Ok(ThinQr {
            q_cols: Vec::new(),
            r_row_major: Vec::new(),
        });
    }
    let threshold = r00 * rel_tol;
    let mut k_eff = 0_usize;
    for i in 0..max_k {
        let diag = thin_r[(i, i)].abs();
        if diag.is_finite() && diag > threshold {
            k_eff += 1;
        } else {
            break;
        }
    }
    if k_eff == 0 {
        return Ok(ThinQr {
            q_cols: Vec::new(),
            r_row_major: Vec::new(),
        });
    }

    let mut q_cols = Vec::with_capacity(k_eff);
    for j in 0..k_eff {
        let mut q_col = Vec::new();
        q_col
            .try_reserve_exact(n_rows)
            .map_err(|err| format!("Cannot allocate thin QR basis column: {err}"))?;
        for r in 0..n_rows {
            q_col.push(thin_q[(r, j)]);
        }
        q_cols.push(q_col);
    }

    let r_len = k_eff
        .checked_mul(n_cols)
        .ok_or("Thin QR R factor dimensions overflow.")?;
    let mut r_row_major = Vec::new();
    r_row_major
        .try_reserve_exact(r_len)
        .map_err(|err| format!("Cannot allocate thin QR R factor: {err}"))?;
    for i in 0..k_eff {
        for &piv_col in inv_perm {
            let val = if piv_col >= i {
                thin_r[(i, piv_col)]
            } else {
                0.0
            };
            r_row_major.push(val);
        }
    }

    Ok(ThinQr {
        q_cols,
        r_row_major,
    })
}

/// Computes an orthonormal column basis for `cols` using rank-revealing QR.
pub(crate) fn orthonormalize_columns_f64(
    cols: &[Vec<f64>],
    rel_tol: f64,
) -> crate::Result<Vec<Vec<f64>>> {
    Ok(thin_qr_columns_f64(cols, rel_tol)?.q_cols)
}

/// Computes an orthonormal column basis from a row-major `rows x cols` getter.
pub(crate) fn orthonormalize_row_major_f64(
    rows: usize,
    cols: usize,
    get_val: impl Fn(usize, usize) -> f64,
    rel_tol: f64,
) -> crate::Result<Vec<Vec<f64>>> {
    if rows == 0 || cols == 0 {
        return Ok(Vec::new());
    }
    let mut columns = Vec::with_capacity(cols);
    for j in 0..cols {
        let mut col = Vec::new();
        col.try_reserve_exact(rows)
            .map_err(|err| format!("Cannot allocate orthonormal basis column: {err}"))?;
        for r in 0..rows {
            col.push(get_val(r, j));
        }
        columns.push(col);
    }
    orthonormalize_columns_f64(&columns, rel_tol)
}

/// Solves `P * B = W` in the least-squares sense via full-rank unpivoted QR
/// (`P` is `l x k` row-major, `W` is `l x n` row-major), rejecting rank deficiency.
pub(crate) fn solve_full_rank_qr_f64(
    p_row_major: &[f64],
    l: usize,
    k: usize,
    w_row_major: &[f64],
    n: usize,
    rel_tol: f64,
    rank_def_err: &str,
) -> crate::Result<Vec<f64>> {
    let p_len = l
        .checked_mul(k)
        .ok_or("QR solve left matrix dimensions overflow.")?;
    let w_len = l
        .checked_mul(n)
        .ok_or("QR solve right matrix dimensions overflow.")?;
    if p_row_major.len() != p_len || w_row_major.len() != w_len {
        return Err("QR solve input shape mismatch.".into());
    }
    if !rel_tol.is_finite() || rel_tol < 0.0 {
        return Err("QR solve relative tolerance must be finite and nonnegative.".into());
    }
    if !p_row_major.iter().all(|v| v.is_finite()) || !w_row_major.iter().all(|v| v.is_finite()) {
        return Err("Nonfinite entry encountered in full-rank QR solve.".into());
    }
    if k == 0 || n == 0 {
        return Ok(Vec::new());
    }
    if l < k {
        return Err(rank_def_err.to_owned());
    }

    let p_mat = MatRef::from_row_major_slice(p_row_major, l, k);
    let w_mat = MatRef::from_row_major_slice(w_row_major, l, n);
    let qr = p_mat.qr();
    let r = qr.thin_R();

    let mut max_diag = 0.0_f64;
    for j in 0..k {
        let diag = r[(j, j)].abs();
        if !diag.is_finite() {
            return Err(rank_def_err.to_owned());
        }
        max_diag = max_diag.max(diag);
    }
    if max_diag == 0.0 {
        return Err(rank_def_err.to_owned());
    }
    let threshold = max_diag * rel_tol;
    for j in 0..k {
        if r[(j, j)].abs() <= threshold {
            return Err(rank_def_err.to_owned());
        }
    }

    let q_p = qr.compute_thin_Q();
    let out_len = k
        .checked_mul(n)
        .ok_or("QR solve output dimensions overflow.")?;
    let mut out = Vec::new();
    out.try_reserve_exact(out_len)
        .map_err(|err| format!("Cannot allocate QR solve output: {err}"))?;
    out.resize(out_len, 0.0_f64);

    {
        let mut rhs = MatMut::from_row_major_slice_mut(&mut out, k, n);
        faer::linalg::matmul::matmul(
            rhs.rb_mut(),
            Accum::Replace,
            q_p.as_ref().transpose(),
            w_mat,
            1.0_f64,
            Par::Seq,
        );
        faer::linalg::triangular_solve::solve_upper_triangular_in_place(r, rhs, Par::Seq);
    }
    Ok(out)
}

/// Computes `C[m x k] = A[m x n] * B[n x k]` on row-major `f32` slices.
pub(crate) fn matmul_row_major_f32(
    a: &[f32],
    m: usize,
    n: usize,
    b: &[f32],
    k: usize,
) -> crate::Result<Vec<f32>> {
    let a_len = m
        .checked_mul(n)
        .ok_or("F32 matmul left dimensions overflow.")?;
    let b_len = n
        .checked_mul(k)
        .ok_or("F32 matmul right dimensions overflow.")?;
    if a.len() != a_len || b.len() != b_len {
        return Err("F32 matmul input shape mismatch.".into());
    }
    let out_len = m
        .checked_mul(k)
        .ok_or("F32 matmul output dimensions overflow.")?;
    let mut c = Vec::new();
    c.try_reserve_exact(out_len)
        .map_err(|err| format!("Cannot allocate f32 matmul output: {err}"))?;
    c.resize(out_len, 0.0_f32);
    if m == 0 || n == 0 || k == 0 {
        return Ok(c);
    }
    let a_ref = MatRef::from_row_major_slice(a, m, n);
    let b_ref = MatRef::from_row_major_slice(b, n, k);
    let c_mut = MatMut::from_row_major_slice_mut(&mut c, m, k);
    faer::linalg::matmul::matmul(c_mut, Accum::Replace, a_ref, b_ref, 1.0_f32, Par::Seq);
    Ok(c)
}

/// Computes `C[m x k] = A[m x n] * B[n x k]` on row-major `f64` slices.
pub(crate) fn matmul_row_major_f64(
    a: &[f64],
    m: usize,
    n: usize,
    b: &[f64],
    k: usize,
) -> crate::Result<Vec<f64>> {
    let a_len = m
        .checked_mul(n)
        .ok_or("F64 matmul left dimensions overflow.")?;
    let b_len = n
        .checked_mul(k)
        .ok_or("F64 matmul right dimensions overflow.")?;
    if a.len() != a_len || b.len() != b_len {
        return Err("F64 matmul input shape mismatch.".into());
    }
    let out_len = m
        .checked_mul(k)
        .ok_or("F64 matmul output dimensions overflow.")?;
    let mut c = Vec::new();
    c.try_reserve_exact(out_len)
        .map_err(|err| format!("Cannot allocate f64 matmul output: {err}"))?;
    c.resize(out_len, 0.0_f64);
    if m == 0 || n == 0 || k == 0 {
        return Ok(c);
    }
    let a_ref = MatRef::from_row_major_slice(a, m, n);
    let b_ref = MatRef::from_row_major_slice(b, n, k);
    let c_mut = MatMut::from_row_major_slice_mut(&mut c, m, k);
    faer::linalg::matmul::matmul(c_mut, Accum::Replace, a_ref, b_ref, 1.0_f64, Par::Seq);
    Ok(c)
}

/// Computes `Z[n x k] = D^T[n x m] * Q[m x k]` from row-major `f32` inputs,
/// widening bounded row panels into `f64` per worker to avoid full-matrix widening.
pub(crate) fn matmul_dt_q_f32_to_f64(
    d: &[f32],
    m: usize,
    n: usize,
    q: &[f32],
    k: usize,
    workers: usize,
) -> crate::Result<Vec<f64>> {
    let d_len = m
        .checked_mul(n)
        .ok_or("Transpose matmul left dimensions overflow.")?;
    let q_len = m
        .checked_mul(k)
        .ok_or("Transpose matmul right dimensions overflow.")?;
    if d.len() != d_len || q.len() != q_len {
        return Err("Transpose matmul input shape mismatch.".into());
    }
    let z_len = n
        .checked_mul(k)
        .ok_or("Transpose matmul output dimensions overflow.")?;
    let mut z = Vec::new();
    z.try_reserve_exact(z_len)
        .map_err(|err| format!("Cannot allocate transpose matmul output: {err}"))?;
    z.resize(z_len, 0.0_f64);
    if m == 0 || n == 0 || k == 0 {
        return Ok(z);
    }

    let worker_count = workers.clamp(1, m);
    let chunk_rows = m.div_ceil(worker_count);
    let panel_cap = (1_500_000_usize / n.max(1)).clamp(1, 256);

    let partials: Vec<crate::Result<Vec<f64>>> = std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(worker_count);
        for chunk_idx in 0..worker_count {
            let row_start = chunk_idx * chunk_rows;
            if row_start >= m {
                break;
            }
            let row_end = (row_start + chunk_rows).min(m);
            handles.push(scope.spawn(move || {
                let mut local = Vec::new();
                local
                    .try_reserve_exact(z_len)
                    .map_err(|err| format!("Cannot allocate transpose matmul scratch: {err}"))?;
                local.resize(z_len, 0.0_f64);

                let panel_rows = panel_cap.min(row_end - row_start);
                let mut d_panel = Vec::new();
                d_panel
                    .try_reserve_exact(panel_rows * n)
                    .map_err(|err| format!("Cannot allocate D panel scratch: {err}"))?;
                let mut q_panel = Vec::new();
                q_panel
                    .try_reserve_exact(panel_rows * k)
                    .map_err(|err| format!("Cannot allocate Q panel scratch: {err}"))?;

                let mut z_mut = MatMut::from_row_major_slice_mut(&mut local, n, k);
                for p_start in (row_start..row_end).step_by(panel_rows) {
                    let p_end = (p_start + panel_rows).min(row_end);
                    let p_len = p_end - p_start;
                    d_panel.clear();
                    d_panel.extend(d[p_start * n..p_end * n].iter().copied().map(f64::from));
                    q_panel.clear();
                    q_panel.extend(q[p_start * k..p_end * k].iter().copied().map(f64::from));

                    let d_ref = MatRef::from_row_major_slice(&d_panel, p_len, n);
                    let q_ref = MatRef::from_row_major_slice(&q_panel, p_len, k);
                    faer::linalg::matmul::matmul(
                        z_mut.rb_mut(),
                        Accum::Add,
                        d_ref.transpose(),
                        q_ref,
                        1.0_f64,
                        Par::Seq,
                    );
                }
                Ok(local)
            }));
        }
        handles
            .into_iter()
            .map(|handle| {
                handle
                    .join()
                    .unwrap_or_else(|_| Err("Transpose matmul worker panicked.".into()))
            })
            .collect()
    });

    for partial in partials {
        let partial = partial?;
        for (dst, src) in z.iter_mut().zip(partial) {
            *dst += src;
        }
    }
    Ok(z)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cholesky_rejects_non_positive_definite_and_solves_spd() -> crate::Result<()> {
        let spd = vec![4.0, 2.0, 2.0, 3.0];
        let factor = CholeskyFactor::from_row_major_f64(&spd, 2, "not-pd")?;
        let mut rhs = vec![8.0, 7.0];
        factor.solve_in_place_f64(&mut rhs)?;
        // 4*1.25 + 2*1.5 = 8; 2*1.25 + 3*1.5 = 7
        assert!((rhs[0] - 1.25).abs() < 1e-12);
        assert!((rhs[1] - 1.5).abs() < 1e-12);

        let singular = vec![1.0, 1.0, 1.0, 1.0];
        let err = match CholeskyFactor::from_row_major_f64(&singular, 2, "exact-non-pd-msg") {
            Ok(_) => return Err("Expected singular matrix to fail Cholesky.".into()),
            Err(msg) => msg,
        };
        assert_eq!(err, "exact-non-pd-msg");

        let indef = vec![1.0, 2.0, 2.0, 1.0];
        assert!(CholeskyFactor::from_row_major_f64(&indef, 2, "exact-non-pd-msg").is_err());
        Ok(())
    }

    #[test]
    fn thin_qr_rank_deficient_reconstructs_and_orthonormalizes() -> crate::Result<()> {
        let cols = vec![
            vec![1.0, 2.0, -1.0, 0.5],
            vec![2.0, 4.0, -2.0, 1.0],
            vec![0.0, 1.0, 1.0, -2.0],
            vec![1.0, 3.0, 0.0, -1.5],
        ];
        let qr = thin_qr_columns_f64(&cols, 1e-12)?;
        let k_eff = qr.q_cols.len();
        assert_eq!(k_eff, 2);

        for (i, qi) in qr.q_cols.iter().enumerate() {
            for (j, qj) in qr.q_cols.iter().enumerate() {
                let dot: f64 = qi.iter().zip(qj).map(|(&a, &b)| a * b).sum();
                let expected = if i == j { 1.0 } else { 0.0 };
                assert!((dot - expected).abs() < 1e-12);
            }
        }

        for (j, col) in cols.iter().enumerate() {
            for (r, &expected) in col.iter().enumerate() {
                let mut got = 0.0_f64;
                for i in 0..k_eff {
                    got += qr.q_cols[i][r] * qr.r_row_major[i * cols.len() + j];
                }
                assert!((got - expected).abs() < 1e-12);
            }
        }

        let zero_qr = thin_qr_columns_f64(&[vec![0.0; 4], vec![0.0; 4]], 1e-12)?;
        assert!(zero_qr.q_cols.is_empty());
        assert!(zero_qr.r_row_major.is_empty());
        Ok(())
    }

    #[test]
    fn symmetric_eigen_psd_returns_descending_and_handles_zero_matrix() -> crate::Result<()> {
        let zero_mat = vec![0.0_f64; 9];
        let (zero_evals, zero_vecs) = symmetric_eigen_psd_f64(&zero_mat, 3)?;
        assert_eq!(zero_evals, vec![0.0, 0.0, 0.0]);
        assert_eq!(
            zero_vecs,
            vec![
                vec![1.0, 0.0, 0.0],
                vec![0.0, 1.0, 0.0],
                vec![0.0, 0.0, 1.0],
            ]
        );

        let mat = vec![
            5.0, 2.0, 0.5, //
            2.0, 3.0, -1.0, //
            0.5, -1.0, 2.0,
        ];
        let (evals, evecs) = symmetric_eigen_psd_f64(&mat, 3)?;
        assert_eq!(evals.len(), 3);
        for w in evals.windows(2) {
            assert!(w[0] >= w[1]);
        }
        for (j, &lambda) in evals.iter().enumerate() {
            let v = &evecs[j];
            for r in 0..3 {
                let av_r: f64 = (0..3).map(|c| mat[r * 3 + c] * v[c]).sum();
                assert!((av_r - lambda * v[r]).abs() < 1e-11);
            }
        }
        Ok(())
    }

    #[test]
    fn thin_svd_tall_and_wide_reconstruct_accurately() -> crate::Result<()> {
        let tall = vec![
            3.0, 1.0, //
            1.0, 3.0, //
            0.0, 2.0, //
            -1.0, 1.0,
        ];
        let svd_tall = thin_svd_f64(&tall, 4, 2, 1e-12)?;
        assert_eq!(svd_tall.sigmas.len(), 2);
        assert!(svd_tall.sigmas[0] >= svd_tall.sigmas[1]);
        for r in 0..4 {
            for c in 0..2 {
                let mut got = 0.0_f64;
                for k in 0..svd_tall.sigmas.len() {
                    got += svd_tall.sigmas[k] * svd_tall.u_cols[k][r] * svd_tall.v_cols[k][c];
                }
                assert!((got - tall[r * 2 + c]).abs() < 1e-12);
            }
        }

        let wide = vec![
            1.0, -2.0, 0.5, 3.0, //
            2.0, 1.0, -1.5, 0.5,
        ];
        let svd_wide = thin_svd_f64(&wide, 2, 4, 1e-12)?;
        assert_eq!(svd_wide.sigmas.len(), 2);
        for r in 0..2 {
            for c in 0..4 {
                let mut got = 0.0_f64;
                for k in 0..svd_wide.sigmas.len() {
                    got += svd_wide.sigmas[k] * svd_wide.u_cols[k][r] * svd_wide.v_cols[k][c];
                }
                assert!((got - wide[r * 4 + c]).abs() < 1e-12);
            }
        }
        Ok(())
    }

    #[test]
    fn nonfinite_inputs_are_rejected_without_panicking() {
        assert!(CholeskyFactor::from_row_major_f64(&[1.0, f64::NAN, 0.0, 1.0], 2, "pd").is_err());
        assert!(symmetric_eigen_psd_f64(&[f64::INFINITY, 0.0, 0.0, 1.0], 2).is_err());
        assert!(thin_svd_f64(&[1.0, f64::NAN], 1, 2, 1e-12).is_err());
        assert!(thin_qr_columns_f64(&[vec![1.0, f64::NEG_INFINITY]], 1e-12).is_err());
        assert!(
            solve_full_rank_qr_f64(&[1.0, f64::NAN], 2, 1, &[1.0, 2.0], 1, 1e-12, "rank").is_err()
        );
    }

    #[test]
    fn matmul_dt_q_f32_to_f64_matches_scalar_f64_reference() -> crate::Result<()> {
        let m = 530_usize;
        let n = 19_usize;
        let k = 7_usize;
        let mut d = Vec::with_capacity(m * n);
        for r in 0..m {
            for c in 0..n {
                let raw = u8::try_from((r * 13 + c * 7) % 97).map_err(|e| e.to_string())?;
                d.push((f32::from(raw) - 48.0_f32) * 0.125_f32);
            }
        }
        let mut q = Vec::with_capacity(m * k);
        for r in 0..m {
            for j in 0..k {
                let raw = u8::try_from((r * 5 + j * 11) % 61).map_err(|e| e.to_string())?;
                q.push((f32::from(raw) - 30.0_f32) * 0.0625_f32);
            }
        }

        let got = matmul_dt_q_f32_to_f64(&d, m, n, &q, k, 4)?;
        let mut expected = vec![0.0_f64; n * k];
        for r in 0..m {
            for c in 0..n {
                let dv = f64::from(d[r * n + c]);
                for j in 0..k {
                    expected[c * k + j] += dv * f64::from(q[r * k + j]);
                }
            }
        }
        for (a, b) in got.iter().zip(&expected) {
            assert!((a - b).abs() < 1e-10);
        }
        Ok(())
    }
}
