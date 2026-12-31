//! Lightweight N-dimensional tensor primitives (NumPy / PyTorch-style foundation).

pub mod activations;
pub mod autograd;
mod axes;
pub mod backend;
pub mod execution;
pub mod init;
pub mod linalg;
pub mod losses;
pub mod nn;
pub mod npy;
pub mod ops;
pub mod schedulers;
pub mod seq2seq;
pub mod transformer;

use kalmar_core::linalg::{multiply, MatrixView};
use kalmar_core::{KalmarError, Result};

/// Row-major dense `f64` tensor.
#[derive(Debug, Clone, PartialEq)]
pub struct Tensor {
    shape: Vec<usize>,
    data: Vec<f64>,
}

/// Shape that two tensors broadcast to.
fn broadcast_shape(a: &[usize], b: &[usize]) -> Result<Vec<usize>> {
    let rank = a.len().max(b.len());
    let size = |shape: &[usize], d: usize| {
        let missing = rank - shape.len();
        if d < missing {
            1
        } else {
            shape[d - missing]
        }
    };
    (0..rank)
        .map(|d| match (size(a, d), size(b, d)) {
            (x, y) if x == y => Ok(x),
            (1, y) => Ok(y),
            (x, 1) => Ok(x),
            _ => Err(KalmarError::InvalidParameter {
                name: "shape",
                reason: format!("{a:?} and {b:?} do not broadcast"),
            }),
        })
        .collect()
}

/// Walks `shape` in row-major order, one run along the last dimension at a time. `visit` gets the
/// flat offset of the run in each operand, whether each operand advances along the run (or
/// repeats one value), and the length of the run. Every operand must broadcast to `shape`.
fn for_each_run<const N: usize>(
    shape: &[usize],
    operands: [&[usize]; N],
    mut visit: impl FnMut([usize; N], [bool; N], usize),
) {
    if shape.contains(&0) {
        return;
    }
    let Some((&run, outer)) = shape.split_last() else {
        return visit([0; N], [false; N], 1);
    };
    let strides = operands.map(|operand| {
        let mut strides = vec![0; shape.len()];
        let mut stride = 1;
        for (d, &size) in operand.iter().enumerate().rev() {
            // A repeated dimension stays at the same offset.
            if size > 1 {
                strides[shape.len() - operand.len() + d] = stride;
            }
            stride *= size;
        }
        strides
    });
    let advances = std::array::from_fn(|i| strides[i][outer.len()] == 1);
    let mut index = vec![0; outer.len()];
    let mut offsets = [0; N];
    loop {
        visit(offsets, advances, run);
        let mut d = outer.len();
        loop {
            if d == 0 {
                return;
            }
            d -= 1;
            index[d] += 1;
            if index[d] < outer[d] {
                for (offset, stride) in offsets.iter_mut().zip(&strides) {
                    *offset += stride[d];
                }
                break;
            }
            for (offset, stride) in offsets.iter_mut().zip(&strides) {
                *offset -= stride[d] * (outer[d] - 1);
            }
            index[d] = 0;
        }
    }
}

impl Tensor {
    /// Tensor without dimensions that holds one number.
    pub fn scalar(value: f64) -> Self {
        Self {
            shape: Vec::new(),
            data: vec![value],
        }
    }

    /// Creates a tensor from shape and flat row-major data.
    pub fn from_vec(shape: Vec<usize>, data: Vec<f64>) -> Result<Self> {
        let expected = axes::size(&shape)?;
        if data.len() != expected {
            return Err(KalmarError::LengthMismatch {
                expected,
                got: data.len(),
            });
        }
        Ok(Self { shape, data })
    }

    pub fn zeros(shape: Vec<usize>) -> Self {
        let len: usize = shape.iter().product();
        Self {
            shape,
            data: vec![0.0; len],
        }
    }

    pub fn ones(shape: Vec<usize>) -> Self {
        let len: usize = shape.iter().product();
        Self {
            shape,
            data: vec![1.0; len],
        }
    }

    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    pub fn numel(&self) -> usize {
        self.data.len()
    }

    pub fn data(&self) -> &[f64] {
        &self.data
    }

    pub fn reshape(&self, new_shape: Vec<usize>) -> Result<Self> {
        let expected = axes::size(&new_shape)?;
        if expected != self.data.len() {
            return Err(KalmarError::LengthMismatch {
                expected,
                got: self.data.len(),
            });
        }
        Ok(Self {
            shape: new_shape,
            data: self.data.clone(),
        })
    }

    /// Applies `f` to every element.
    pub fn map(&self, f: impl Fn(f64) -> f64) -> Self {
        Self {
            shape: self.shape.clone(),
            data: self.data.iter().map(|&v| f(v)).collect(),
        }
    }

    /// Combines two tensors element by element with NumPy broadcasting: shapes are aligned at the
    /// last dimension, and dimensions of size 1 are repeated.
    pub fn zip_with(&self, other: &Self, f: impl Fn(f64, f64) -> f64) -> Result<Self> {
        if self.shape == other.shape {
            let pairs = self.data.iter().zip(&other.data);
            return Ok(Self {
                shape: self.shape.clone(),
                data: pairs.map(|(&a, &b)| f(a, b)).collect(),
            });
        }
        let shape = broadcast_shape(&self.shape, &other.shape)?;
        let mut data = Vec::with_capacity(shape.iter().product());
        for_each_run(
            &shape,
            [&self.shape, &other.shape],
            |[a, b], advances, run| {
                let (a, b) = (&self.data[a..], &other.data[b..]);
                match advances {
                    [true, true] => data.extend(a[..run].iter().zip(b).map(|(&a, &b)| f(a, b))),
                    [true, false] => data.extend(a[..run].iter().map(|&a| f(a, b[0]))),
                    [false, true] => data.extend(b[..run].iter().map(|&b| f(a[0], b))),
                    [false, false] => data.extend(std::iter::repeat_n(f(a[0], b[0]), run)),
                }
            },
        );
        Ok(Self { shape, data })
    }

    /// Sums over the dimensions that broadcasting `shape` to this tensor would repeat.
    pub(crate) fn sum_to(&self, shape: &[usize]) -> Self {
        let mut out = Self::zeros(shape.to_vec());
        let mut rest = self.data.as_slice();
        for_each_run(&self.shape, [shape], |[o], [advances], run| {
            let (values, tail) = rest.split_at(run);
            rest = tail;
            if advances {
                out.data[o..]
                    .iter_mut()
                    .zip(values)
                    .for_each(|(o, v)| *o += v);
            } else {
                out.data[o] += values.iter().sum::<f64>();
            }
        });
        out
    }

    /// Element-wise sum with broadcasting.
    /// 2D broadcasting addition supporting `[m, n] + [1, n]`, `[m, n] + [m, 1]`, or matching shapes.
    pub fn add_broadcast(&self, other: &Self) -> Result<Self> {
        if self.shape == other.shape {
            return self.add(other);
        }
        if self.shape.len() != 2 || other.shape.len() != 2 {
            return Err(KalmarError::InvalidParameter {
                name: "shape",
                reason: "add_broadcast requires 2D tensors".into(),
            });
        }
        let (m, n) = (self.shape[0], self.shape[1]);
        let (om, on) = (other.shape[0], other.shape[1]);
        if om == 1 && on == n {
            let mut data = Vec::with_capacity(m * n);
            for r in 0..m {
                for c in 0..n {
                    data.push(self.data[r * n + c] + other.data[c]);
                }
            }
            return Ok(Self {
                shape: vec![m, n],
                data,
            });
        }
        if om == m && on == 1 {
            let mut data = Vec::with_capacity(m * n);
            for r in 0..m {
                for c in 0..n {
                    data.push(self.data[r * n + c] + other.data[r]);
                }
            }
            return Ok(Self {
                shape: vec![m, n],
                data,
            });
        }
        Err(KalmarError::InvalidParameter {
            name: "shape",
            reason: format!("cannot broadcast {:?} with {:?}", self.shape, other.shape),
        })
    }

    pub fn add(&self, other: &Self) -> Result<Self> {
        self.zip_with(other, |a, b| a + b)
    }

    /// Element-wise difference with broadcasting.
    pub fn sub(&self, other: &Self) -> Result<Self> {
        self.zip_with(other, |a, b| a - b)
    }

    /// Element-wise product with broadcasting.
    pub fn mul(&self, other: &Self) -> Result<Self> {
        self.zip_with(other, |a, b| a * b)
    }

    /// Element-wise quotient with broadcasting.
    pub fn div(&self, other: &Self) -> Result<Self> {
        self.zip_with(other, |a, b| a / b)
    }

    /// Sums over one dimension and keeps it with size 1, so the result broadcasts back.
    pub fn sum_axis(&self, axis: usize) -> Result<Self> {
        if axis >= self.shape.len() {
            return Err(KalmarError::InvalidParameter {
                name: "axis",
                reason: format!("must be below {}", self.shape.len()),
            });
        }
        let mut shape = self.shape.clone();
        shape[axis] = 1;
        Ok(self.sum_to(&shape))
    }

    pub fn scale(&self, factor: f64) -> Self {
        self.map(|v| v * factor)
    }

    pub fn relu(&self) -> Self {
        self.map(|v| v.max(0.0))
    }

    pub fn sigmoid(&self) -> Self {
        self.map(|v| 1.0 / (1.0 + (-v).exp()))
    }

    pub fn sum(&self) -> f64 {
        self.data.iter().sum()
    }

    pub fn mean(&self) -> Result<f64> {
        if self.data.is_empty() {
            return Err(KalmarError::EmptyInput("tensor"));
        }
        Ok(self.sum() / self.data.len() as f64)
    }

    /// Transposes a 2D tensor `[m, n] -> [n, m]`.
    pub fn transpose(&self) -> Result<Self> {
        if self.shape.len() != 2 {
            return Err(KalmarError::InvalidParameter {
                name: "shape",
                reason: "transpose currently supports 2D tensors".into(),
            });
        }
        let (rows, cols) = (self.shape[0], self.shape[1]);
        let mut data = vec![0.0; self.data.len()];
        for r in 0..rows {
            for c in 0..cols {
                data[c * rows + r] = self.data[r * cols + c];
            }
        }
        Ok(Self {
            shape: vec![cols, rows],
            data,
        })
    }

    /// Matrix multiplication for 2D tensors `[m, k] x [k, n] -> [m, n]`.
    pub fn matmul(&self, other: &Self) -> Result<Self> {
        product(self.as_matrix()?, other.as_matrix()?)
    }

    pub(crate) fn as_matrix(&self) -> Result<MatrixView<'_>> {
        let &[rows, cols] = self.shape.as_slice() else {
            return Err(KalmarError::InvalidParameter {
                name: "shape",
                reason: format!("matrix products need 2D tensors, got {:?}", self.shape),
            });
        };
        MatrixView::new(&self.data, rows, cols)
    }
}

pub(crate) fn product(a: MatrixView, b: MatrixView) -> Result<Tensor> {
    let mut out = Tensor::zeros(vec![a.rows(), b.cols()]);
    multiply(a, b, &mut out.data)?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matmul_and_transpose() {
        let a = Tensor::from_vec(vec![2, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
        let b = Tensor::from_vec(vec![3, 2], vec![7.0, 8.0, 9.0, 10.0, 11.0, 12.0]).unwrap();
        let c = a.matmul(&b).unwrap();
        assert_eq!(c.shape(), &[2, 2]);
        assert_eq!(c.data(), &[58.0, 64.0, 139.0, 154.0]);

        let at = a.transpose().unwrap();
        assert_eq!(at.shape(), &[3, 2]);
        assert_eq!(at.data(), &[1.0, 4.0, 2.0, 5.0, 3.0, 6.0]);
    }

    #[test]
    fn elementwise_and_activations() {
        let x = Tensor::from_vec(vec![2], vec![-1.0, 2.0]).unwrap();
        let y = Tensor::ones(vec![2]);
        assert_eq!(x.add(&y).unwrap().data(), &[0.0, 3.0]);
        assert_eq!(x.relu().data(), &[0.0, 2.0]);
        assert!((x.sigmoid().data()[0] - 0.2689414213699951).abs() < 1e-12);
    }

    #[test]
    fn broadcasting_follows_numpy() {
        let a = Tensor::from_vec(vec![2, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
        let row = Tensor::from_vec(vec![3], vec![10.0, 20.0, 30.0]).unwrap();
        let column = Tensor::from_vec(vec![2, 1], vec![100.0, 200.0]).unwrap();
        assert_eq!(
            a.add(&row).unwrap().data(),
            [11.0, 22.0, 33.0, 14.0, 25.0, 36.0]
        );
        assert_eq!(
            column.sub(&a).unwrap().data(),
            [99.0, 98.0, 97.0, 196.0, 195.0, 194.0]
        );
        let outer = column.add(&row).unwrap();
        assert_eq!(outer.shape(), [2, 3]);
        assert_eq!(outer.data(), [110.0, 120.0, 130.0, 210.0, 220.0, 230.0]);
        assert_eq!(a.mul(&Tensor::scalar(2.0)).unwrap(), a.scale(2.0));
        assert!(a.add(&Tensor::ones(vec![2])).is_err());

        // A middle dimension of size 1 on one side and a leading one on the other.
        let x = Tensor::from_vec(vec![2, 1, 2], vec![1.0, 2.0, 3.0, 4.0]).unwrap();
        let y = Tensor::from_vec(vec![2, 1], vec![10.0, 20.0]).unwrap();
        let sum = x.add(&y).unwrap();
        assert_eq!(sum.shape(), [2, 2, 2]);
        assert_eq!(sum.data(), [11.0, 12.0, 21.0, 22.0, 13.0, 14.0, 23.0, 24.0]);
        assert_eq!(sum.sum_axis(1).unwrap().data(), [32.0, 34.0, 36.0, 38.0]);
        assert!(sum.sum_axis(3).is_err());

        let empty = Tensor::zeros(vec![0, 3]);
        assert_eq!(empty.add(&row).unwrap(), empty);
    }
}
