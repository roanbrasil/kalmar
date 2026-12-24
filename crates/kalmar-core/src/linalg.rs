//! Fast kernels shared by the Kalmar crates.

use crate::{KalmarError, Matrix, Result};

/// Read-only matrix that can be transposed without moving data.
#[derive(Debug, Clone, Copy)]
pub struct MatrixView<'a> {
    // Invariant: `data` has `rows * cols` elements, and the strides cover exactly those.
    data: &'a [f64],
    rows: usize,
    cols: usize,
    row_stride: usize,
    col_stride: usize,
}

impl<'a> MatrixView<'a> {
    /// View of row-major `data`.
    pub fn new(data: &'a [f64], rows: usize, cols: usize) -> Result<Self> {
        if rows.checked_mul(cols) != Some(data.len()) {
            return Err(KalmarError::LengthMismatch {
                expected: rows.saturating_mul(cols),
                got: data.len(),
            });
        }
        Ok(Self {
            data,
            rows,
            cols,
            row_stride: cols,
            col_stride: 1,
        })
    }

    pub fn transposed(self) -> Self {
        Self {
            rows: self.cols,
            cols: self.rows,
            row_stride: self.col_stride,
            col_stride: self.row_stride,
            ..self
        }
    }

    pub fn rows(&self) -> usize {
        self.rows
    }

    pub fn cols(&self) -> usize {
        self.cols
    }
}

impl Matrix {
    pub fn view(&self) -> Result<MatrixView<'_>> {
        MatrixView::new(&self.data, self.rows, self.cols)
    }
}

/// Writes the row-major product `a @ b` to `out`.
pub fn multiply(a: MatrixView, b: MatrixView, out: &mut [f64]) -> Result<()> {
    if a.cols != b.rows {
        return Err(KalmarError::LengthMismatch {
            expected: a.cols,
            got: b.rows,
        });
    }
    if a.rows.checked_mul(b.cols) != Some(out.len()) {
        return Err(KalmarError::LengthMismatch {
            expected: a.rows.saturating_mul(b.cols),
            got: out.len(),
        });
    }
    if out.is_empty() || a.cols == 0 {
        out.fill(0.0);
        return Ok(());
    }
    // SAFETY: by the invariant of `MatrixView`, the strides of `a` and `b` stay inside their
    // slices. `out` has `a.rows * b.cols` elements, as checked above, and is borrowed mutably,
    // so it does not overlap the inputs.
    unsafe {
        matrixmultiply::dgemm(
            a.rows,
            a.cols,
            b.cols,
            1.0,
            a.data.as_ptr(),
            a.row_stride as isize,
            a.col_stride as isize,
            b.data.as_ptr(),
            b.row_stride as isize,
            b.col_stride as isize,
            0.0,
            out.as_mut_ptr(),
            b.cols as isize,
            1,
        );
    }
    Ok(())
}

/// Dot product over the shorter length. Sums in lanes, which the compiler can vectorize.
pub fn dot(a: &[f64], b: &[f64]) -> f64 {
    const LANES: usize = 8;
    let n = a.len().min(b.len());
    let (a, b) = (&a[..n], &b[..n]);
    let ((chunks_a, rest_a), (chunks_b, rest_b)) = (a.as_chunks::<LANES>(), b.as_chunks::<LANES>());
    let tail: f64 = rest_a.iter().zip(rest_b).map(|(x, y)| x * y).sum();
    let mut lanes = [0.0; LANES];
    for (x, y) in chunks_a.iter().zip(chunks_b) {
        for i in 0..LANES {
            lanes[i] += x[i] * y[i];
        }
    }
    lanes.iter().sum::<f64>() + tail
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn products_match_the_definition_in_every_orientation() {
        let a: Vec<f64> = (0..15).map(|i| f64::from(i * 7 % 11) - 4.0).collect();
        let b: Vec<f64> = (0..15).map(|i| f64::from(i * 5 % 13) - 6.0).collect();
        // Shapes [3, 5] and [5, 3], each reached directly and by transposing.
        let element = |m: &[f64], cols: usize, r: usize, c: usize| m[r * cols + c];
        let left = [
            MatrixView::new(&a, 3, 5).unwrap(),
            MatrixView::new(&a, 5, 3).unwrap().transposed(),
        ];
        let right = [
            MatrixView::new(&b, 5, 3).unwrap(),
            MatrixView::new(&b, 3, 5).unwrap().transposed(),
        ];
        for (i, l) in left.into_iter().enumerate() {
            for (j, r) in right.into_iter().enumerate() {
                let mut out = vec![f64::NAN; 9];
                multiply(l, r, &mut out).unwrap();
                for (n, value) in out.iter().enumerate() {
                    let expected: f64 = (0..5)
                        .map(|k| {
                            let x = [element(&a, 5, n / 3, k), element(&a, 3, k, n / 3)][i];
                            let y = [element(&b, 3, k, n % 3), element(&b, 5, n % 3, k)][j];
                            x * y
                        })
                        .sum();
                    assert!((value - expected).abs() < 1e-12);
                }
            }
        }
    }

    #[test]
    fn wrong_sizes_are_rejected() {
        let data = [1.0; 6];
        assert!(MatrixView::new(&data, 2, 2).is_err());
        // The product of these sizes wraps around to 6.
        assert!(MatrixView::new(&data, usize::MAX / 2 + 4, 2).is_err());
        let m = MatrixView::new(&data, 2, 3).unwrap();
        assert!(multiply(m, m, &mut [0.0; 4]).is_err());
        assert!(multiply(m, m.transposed(), &mut [0.0; 3]).is_err());
        assert!(multiply(m, m.transposed(), &mut [0.0; 4]).is_ok());
    }

    #[test]
    fn dot_covers_full_lanes_and_the_rest() {
        for n in [0, 3, 8, 21] {
            let v: Vec<f64> = (0..n).map(f64::from).collect();
            assert_eq!(dot(&v, &v), v.iter().map(|x| x * x).sum());
        }
    }
}
