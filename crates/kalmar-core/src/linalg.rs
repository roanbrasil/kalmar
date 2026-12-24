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

/// Defines a function that runs a build of its body for AVX2 when the CPU has it. Both builds
/// give the same result to the last bit, because AVX2 alone does not fuse operations.
macro_rules! with_avx2 {
    ($(#[$doc:meta])* pub fn $name:ident($($arg:ident: $type:ty),*) -> $out:ty $body:block) => {
        $(#[$doc])*
        #[inline]
        pub fn $name($($arg: $type),*) -> $out {
            #[inline(always)]
            fn portable($($arg: $type),*) -> $out $body

            #[cfg(target_arch = "x86_64")]
            {
                #[target_feature(enable = "avx2")]
                fn avx2($($arg: $type),*) -> $out {
                    portable($($arg),*)
                }
                if std::is_x86_feature_detected!("avx2") {
                    // SAFETY: the CPU has AVX2, as checked above.
                    return unsafe { avx2($($arg),*) };
                }
            }
            portable($($arg),*)
        }
    };
}

/// Values processed together, which the compiler turns into SIMD instructions.
const LANES: usize = 16;

with_avx2! {
    /// Dot product over the shorter length.
    pub fn dot(a: &[f64], b: &[f64]) -> f64 {
        let n = a.len().min(b.len());
        let ((chunks_a, rest_a), (chunks_b, rest_b)) =
            (a[..n].as_chunks::<LANES>(), b[..n].as_chunks::<LANES>());
        let tail: f64 = rest_a.iter().zip(rest_b).map(|(x, y)| x * y).sum();
        let mut lanes = [0.0; LANES];
        for (x, y) in chunks_a.iter().zip(chunks_b) {
            for i in 0..LANES {
                lanes[i] += x[i] * y[i];
            }
        }
        lanes.iter().sum::<f64>() + tail
    }
}

with_avx2! {
    /// Mean of a slice, or NaN if it is empty. Exact when all values are equal.
    pub fn mean(values: &[f64]) -> f64 {
        let n = values.len() as f64;
        let Some(&first) = values.first() else {
            return f64::NAN;
        };
        let (chunks, rest) = values.as_chunks::<LANES>();
        let mut lanes = [0.0; LANES];
        for chunk in chunks {
            for (lane, v) in lanes.iter_mut().zip(chunk) {
                *lane += v - first;
            }
        }
        let sum = lanes.iter().sum::<f64>() + rest.iter().map(|v| v - first).sum::<f64>();
        if sum.is_finite() {
            first + sum / n
        } else {
            // Dividing first avoids overflow of the sum.
            values.iter().map(|v| v / n).sum()
        }
    }
}

with_avx2! {
    /// Whether no value is infinite or NaN.
    pub fn all_finite(values: &[f64]) -> bool {
        values
            .chunks(1024)
            .all(|chunk| chunk.iter().fold(true, |ok, v| ok & v.is_finite()))
    }
}

with_avx2! {
    /// `y += factor * x`, over the shorter length.
    pub fn add_scaled(y: &mut [f64], factor: f64, x: &[f64]) -> () {
        y.iter_mut().zip(x).for_each(|(y, x)| *y += factor * x);
    }
}

/// Points per group in [`nearest_in_groups`].
pub const GROUP: usize = 8;

with_avx2! {
    /// Updates `nearest`, the `k` smallest squared distances from `query` and the index of their
    /// points, in ascending order. Equal distances keep the order of the points.
    ///
    /// `groups` holds [`GROUP`] points at a time: all their values of the first feature, then of
    /// the second, and so on. Points filled with NaN are ignored. `first` is the index of the
    /// first point.
    pub fn nearest_in_groups(
        groups: &[f64],
        first: usize,
        query: &[f64],
        k: usize,
        nearest: &mut Vec<(f64, usize)>
    ) -> () {
        for (g, group) in groups.chunks_exact(GROUP * query.len()).enumerate() {
            let mut distances = [0.0; GROUP];
            for (values, q) in group.as_chunks::<GROUP>().0.iter().zip(query) {
                for (d, v) in distances.iter_mut().zip(values) {
                    *d += (q - v) * (q - v);
                }
            }
            // Almost every group is too far away, so check all its points at once first.
            let full = nearest.len() == k;
            let worst = match nearest.last() {
                Some(&(d, _)) if full => d,
                _ => f64::INFINITY,
            };
            if full && !distances.iter().fold(false, |any, &d| any | (d < worst)) {
                continue;
            }
            for (i, &d) in distances.iter().enumerate() {
                let closer = match nearest.last() {
                    Some(&(worst, _)) if nearest.len() == k => d < worst,
                    _ => d <= f64::INFINITY,
                };
                if closer {
                    let place = nearest.partition_point(|&(other, _)| other <= d);
                    nearest.insert(place, (d, first + g * GROUP + i));
                    nearest.truncate(k);
                }
            }
        }
    }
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
    fn mean_is_exact_for_equal_values_and_does_not_overflow() {
        assert_eq!(mean(&[0.1; 1001]), 0.1);
        assert_eq!(mean(&[f64::MAX; 40]), f64::MAX);
        assert!(mean(&[f64::MAX, -f64::MAX]).abs() < 1e-300);
        let v: Vec<f64> = (0..101).map(f64::from).collect();
        assert_eq!(mean(&v), 50.0);
        assert!(mean(&[]).is_nan());
    }

    #[test]
    fn all_finite_finds_a_bad_value_anywhere() {
        assert!(all_finite(&[]));
        for i in [0, 1023, 1024, 2999] {
            for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
                let mut v = vec![1.0; 3000];
                assert!(all_finite(&v));
                v[i] = bad;
                assert!(!all_finite(&v));
            }
        }
    }

    #[test]
    fn dot_covers_full_lanes_and_the_rest() {
        for n in [0, 3, 16, 37] {
            let v: Vec<f64> = (0..n).map(f64::from).collect();
            assert_eq!(dot(&v, &v), v.iter().map(|x| x * x).sum());
        }
    }
}
