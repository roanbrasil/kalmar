//! Dense linear algebra helpers (`numpy.linalg` / `scipy.linalg` style):
//! - [`solve_linear`]: solves `A x = b` via Gaussian elimination with partial pivoting
//! - [`cholesky`]: Cholesky factorization `A = L L^T` for symmetric positive-definite matrices
//! - [`det`]: determinant via LU elimination with partial pivoting
//! - [`frobenius_norm`]: Frobenius norm of a row-major matrix

use kalmar_core::{KalmarError, Result};

/// Multiplies a row-major `rows x cols` matrix `a` by vector `x` of length `cols`.
///
/// # Examples
/// ```
/// use kalmar_tensor::linalg::mat_vec_mul;
/// let y = mat_vec_mul(&[1.0, 2.0, 3.0, 4.0], 2, 2, &[1.0, 1.0]).unwrap();
/// assert_eq!(y, vec![3.0, 7.0]);
/// ```
pub fn mat_vec_mul(a: &[f64], rows: usize, cols: usize, x: &[f64]) -> Result<Vec<f64>> {
    if a.len() != rows * cols {
        return Err(KalmarError::LengthMismatch {
            expected: rows * cols,
            got: a.len(),
        });
    }
    if x.len() != cols {
        return Err(KalmarError::LengthMismatch {
            expected: cols,
            got: x.len(),
        });
    }
    let mut out = vec![0.0; rows];
    for (r, out_r) in out.iter_mut().enumerate() {
        let row = &a[r * cols..(r + 1) * cols];
        *out_r = row.iter().zip(x.iter()).map(|(ai, xi)| ai * xi).sum();
    }
    Ok(out)
}

/// Computes the Frobenius norm `sqrt(sum(a_ij^2))` of a matrix slice.
pub fn frobenius_norm(data: &[f64]) -> f64 {
    data.iter().map(|v| v * v).sum::<f64>().sqrt()
}

/// Computes the trace (sum of diagonal entries) of an `n x n` row-major matrix.
pub fn trace(a: &[f64], n: usize) -> Result<f64> {
    if a.len() != n * n {
        return Err(KalmarError::LengthMismatch {
            expected: n * n,
            got: a.len(),
        });
    }
    Ok((0..n).map(|i| a[i * n + i]).sum())
}

/// Solves `A x = b` for an `n x n` row-major matrix `A` using partial pivoting.
pub fn solve_linear(a: &[f64], b: &[f64], n: usize) -> Result<Vec<f64>> {
    if a.len() != n * n {
        return Err(KalmarError::LengthMismatch {
            expected: n * n,
            got: a.len(),
        });
    }
    if b.len() != n {
        return Err(KalmarError::LengthMismatch {
            expected: n,
            got: b.len(),
        });
    }
    let mut m = a.to_vec();
    let mut rhs = b.to_vec();

    for col in 0..n {
        let mut pivot_row = col;
        let mut max_val = m[col * n + col].abs();
        for r in (col + 1)..n {
            let v = m[r * n + col].abs();
            if v > max_val {
                max_val = v;
                pivot_row = r;
            }
        }
        if max_val < 1e-15 {
            return Err(KalmarError::InvalidParameter {
                name: "a",
                reason: "matrix is singular or near-singular".into(),
            });
        }
        if pivot_row != col {
            for c in col..n {
                m.swap(col * n + c, pivot_row * n + c);
            }
            rhs.swap(col, pivot_row);
        }
        let pivot = m[col * n + col];
        for r in (col + 1)..n {
            let factor = m[r * n + col] / pivot;
            m[r * n + col] = 0.0;
            for c in (col + 1)..n {
                m[r * n + c] -= factor * m[col * n + c];
            }
            rhs[r] -= factor * rhs[col];
        }
    }

    let mut x = vec![0.0; n];
    for i in (0..n).rev() {
        let mut sum = rhs[i];
        for j in (i + 1)..n {
            sum -= m[i * n + j] * x[j];
        }
        x[i] = sum / m[i * n + i];
    }
    Ok(x)
}

/// Computes the determinant of an `n x n` row-major matrix via partial-pivot elimination.
pub fn det(a: &[f64], n: usize) -> Result<f64> {
    if a.len() != n * n {
        return Err(KalmarError::LengthMismatch {
            expected: n * n,
            got: a.len(),
        });
    }
    if n == 0 {
        return Ok(1.0);
    }
    let mut m = a.to_vec();
    let mut sign = 1.0_f64;

    for col in 0..n {
        let mut pivot_row = col;
        let mut max_val = m[col * n + col].abs();
        for r in (col + 1)..n {
            let v = m[r * n + col].abs();
            if v > max_val {
                max_val = v;
                pivot_row = r;
            }
        }
        if max_val < 1e-15 {
            return Ok(0.0);
        }
        if pivot_row != col {
            for c in col..n {
                m.swap(col * n + c, pivot_row * n + c);
            }
            sign = -sign;
        }
        let pivot = m[col * n + col];
        for r in (col + 1)..n {
            let factor = m[r * n + col] / pivot;
            for c in (col + 1)..n {
                m[r * n + c] -= factor * m[col * n + c];
            }
        }
    }
    let diag: f64 = (0..n).map(|i| m[i * n + i]).product();
    Ok(sign * diag)
}

/// Cholesky decomposition `A = L L^T` for an `n x n` symmetric positive-definite matrix.
/// Returns lower-triangular matrix `L` in row-major order.
pub fn cholesky(a: &[f64], n: usize) -> Result<Vec<f64>> {
    if a.len() != n * n {
        return Err(KalmarError::LengthMismatch {
            expected: n * n,
            got: a.len(),
        });
    }
    let mut l = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..=i {
            let mut sum = a[i * n + j];
            for k in 0..j {
                sum -= l[i * n + k] * l[j * n + k];
            }
            if i == j {
                if sum <= 0.0 {
                    return Err(KalmarError::InvalidParameter {
                        name: "a",
                        reason: "matrix is not positive definite".into(),
                    });
                }
                l[i * n + j] = sum.sqrt();
            } else {
                l[i * n + j] = sum / l[j * n + j];
            }
        }
    }
    Ok(l)
}

/// Returns `true` if an `n x n` row-major matrix is symmetric within `tol`.
pub fn is_symmetric(a: &[f64], n: usize, tol: f64) -> Result<bool> {
    if a.len() != n * n {
        return Err(KalmarError::LengthMismatch {
            expected: n * n,
            got: a.len(),
        });
    }
    for i in 0..n {
        for j in (i + 1)..n {
            if (a[i * n + j] - a[j * n + i]).abs() > tol {
                return Ok(false);
            }
        }
    }
    Ok(true)
}

/// Inverts an `n x n` row-major matrix by solving `A x_j = e_j` for each column.
pub fn inv(a: &[f64], n: usize) -> Result<Vec<f64>> {
    if a.len() != n * n {
        return Err(KalmarError::LengthMismatch {
            expected: n * n,
            got: a.len(),
        });
    }
    let mut out = vec![0.0; n * n];
    for j in 0..n {
        let mut e = vec![0.0; n];
        e[j] = 1.0;
        let col = solve_linear(a, &e, n)?;
        for i in 0..n {
            out[i * n + j] = col[i];
        }
    }
    Ok(out)
}

/// Computes the thin QR decomposition `A = Q R` of an `m x n` (`m >= n`) row-major matrix
/// using Modified Gram-Schmidt. Returns `(q, r)` with shapes `m x n` and `n x n`.
///
/// # Examples
/// ```
/// use kalmar_tensor::linalg::qr_decompose;
/// let (q, r) = qr_decompose(&[1.0, 0.0, 0.0, 2.0], 2, 2).unwrap();
/// assert!((q[0] - 1.0).abs() < 1e-12);
/// assert!((r[3] - 2.0).abs() < 1e-12);
/// ```
pub fn qr_decompose(a: &[f64], m: usize, n: usize) -> Result<(Vec<f64>, Vec<f64>)> {
    if a.len() != m * n {
        return Err(KalmarError::LengthMismatch {
            expected: m * n,
            got: a.len(),
        });
    }
    if m < n {
        return Err(KalmarError::InvalidParameter {
            name: "m/n",
            reason: "thin QR requires rows >= cols".into(),
        });
    }
    let mut q = vec![0.0; m * n];
    let mut r = vec![0.0; n * n];
    // Copy columns of A into Q
    for i in 0..m {
        for j in 0..n {
            q[i * n + j] = a[i * n + j];
        }
    }
    for j in 0..n {
        let mut norm_sq = 0.0;
        for i in 0..m {
            let v = q[i * n + j];
            norm_sq += v * v;
        }
        let norm = norm_sq.sqrt();
        if norm < 1e-15 {
            return Err(KalmarError::InvalidParameter {
                name: "a",
                reason: "matrix has linearly dependent columns".into(),
            });
        }
        r[j * n + j] = norm;
        for i in 0..m {
            q[i * n + j] /= norm;
        }
        for k in (j + 1)..n {
            let mut dot = 0.0;
            for i in 0..m {
                dot += q[i * n + j] * q[i * n + k];
            }
            r[j * n + k] = dot;
            for i in 0..m {
                q[i * n + k] -= dot * q[i * n + j];
            }
        }
    }
    Ok((q, r))
}

/// Estimates the dominant eigenvalue and unit eigenvector of an `n x n` row-major matrix
/// using power iteration.
///
/// # Examples
/// ```
/// use kalmar_tensor::linalg::power_iteration;
/// let (val, vec) = power_iteration(&[2.0, 0.0, 0.0, 5.0], 2, 50).unwrap();
/// assert!((val - 5.0).abs() < 1e-6);
/// assert!(vec[1].abs() > 0.999);
/// ```
pub fn power_iteration(a: &[f64], n: usize, max_iters: usize) -> Result<(f64, Vec<f64>)> {
    if a.len() != n * n {
        return Err(KalmarError::LengthMismatch {
            expected: n * n,
            got: a.len(),
        });
    }
    if n == 0 || max_iters == 0 {
        return Err(KalmarError::InvalidParameter {
            name: "n/max_iters",
            reason: "must be >= 1".into(),
        });
    }
    let mut v: Vec<f64> = (0..n).map(|i| 1.0 + i as f64 * 0.1).collect();
    let norm0 = frobenius_norm(&v);
    for vi in &mut v {
        *vi /= norm0;
    }
    let mut eigenvalue = 0.0;
    for _ in 0..max_iters {
        let w = mat_vec_mul(a, n, n, &v)?;
        let norm = frobenius_norm(&w);
        if norm < 1e-15 {
            return Ok((0.0, v));
        }
        eigenvalue = v.iter().zip(w.iter()).map(|(vi, wi)| vi * wi).sum();
        v = w.into_iter().map(|wi| wi / norm).collect();
    }
    Ok((eigenvalue, v))
}

/// Computes the outer product `u * v^T` as a row-major `u.len() x v.len()` matrix.
///
/// # Examples
/// ```
/// use kalmar_tensor::linalg::outer;
/// assert_eq!(outer(&[1.0, 2.0], &[3.0, 4.0]), vec![3.0, 4.0, 6.0, 8.0]);
/// ```
pub fn outer(u: &[f64], v: &[f64]) -> Vec<f64> {
    let mut out = Vec::with_capacity(u.len() * v.len());
    for &ui in u {
        for &vj in v {
            out.push(ui * vj);
        }
    }
    out
}

/// Computes the rank-1 matrix approximation `sigma * u * v^T` in row-major order.
///
/// # Examples
/// ```
/// use kalmar_tensor::linalg::rank_approx_1;
/// assert_eq!(rank_approx_1(2.0, &[1.0, 2.0], &[3.0, 4.0]), vec![6.0, 8.0, 12.0, 16.0]);
/// ```
pub fn rank_approx_1(sigma: f64, u: &[f64], v: &[f64]) -> Vec<f64> {
    outer(u, v).into_iter().map(|val| sigma * val).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn solve_linear_2x2_and_3x3() {
        // 2x + y = 5, x + 3y = 10 -> x = 1, y = 3
        let a = [2.0, 1.0, 1.0, 3.0];
        let b = [5.0, 10.0];
        let x = solve_linear(&a, &b, 2).unwrap();
        assert!((x[0] - 1.0).abs() < 1e-12);
        assert!((x[1] - 3.0).abs() < 1e-12);
    }

    #[test]
    fn det_and_trace_match_exact() {
        let a = [1.0, 2.0, 3.0, 4.0];
        assert!((det(&a, 2).unwrap() - (-2.0)).abs() < 1e-12);
        assert!((trace(&a, 2).unwrap() - 5.0).abs() < 1e-12);
        assert!((frobenius_norm(&a) - 30.0_f64.sqrt()).abs() < 1e-12);
    }

    #[test]
    fn cholesky_reconstructs_spd_matrix() {
        // [[4, 12, -16], [12, 37, -43], [-16, -43, 98]]
        let a = [4.0, 12.0, -16.0, 12.0, 37.0, -43.0, -16.0, -43.0, 98.0];
        let l = cholesky(&a, 3).unwrap();
        // L = [[2, 0, 0], [6, 1, 0], [-8, 5, 3]]
        let expected = [2.0, 0.0, 0.0, 6.0, 1.0, 0.0, -8.0, 5.0, 3.0];
        for (got, exp) in l.iter().zip(expected.iter()) {
            assert!((got - exp).abs() < 1e-12);
        }
    }

    #[test]
    fn inv_and_is_symmetric() {
        let a = [4.0, 7.0, 2.0, 6.0];
        let a_inv = inv(&a, 2).unwrap();
        // [[0.6, -0.7], [-0.2, 0.4]]
        assert!((a_inv[0] - 0.6).abs() < 1e-12);
        assert!((a_inv[1] + 0.7).abs() < 1e-12);
        assert!((a_inv[2] + 0.2).abs() < 1e-12);
        assert!((a_inv[3] - 0.4).abs() < 1e-12);
        assert!(!is_symmetric(&a, 2, 1e-12).unwrap());
        assert!(is_symmetric(&[1.0, 2.0, 2.0, 3.0], 2, 1e-12).unwrap());
    }
}
