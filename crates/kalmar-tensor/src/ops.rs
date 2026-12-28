//! NumPy / PyTorch-style structural and normalization operations on [`Tensor`].

use kalmar_core::{KalmarError, Result};

use crate::Tensor;

impl Tensor {
    /// Rolls tensor elements along `axis` by `shift` positions (wrapping around).
    ///
    /// Positive `shift` moves elements toward higher indices; negative moves them toward lower indices.
    pub fn roll(&self, shift: isize, axis: usize) -> Result<Self> {
        if axis >= self.shape.len() {
            return Err(KalmarError::InvalidParameter {
                name: "axis",
                reason: format!("axis {axis} out of bounds for rank {}", self.shape.len()),
            });
        }
        let axis_len = self.shape[axis];
        if self.data.is_empty() || axis_len <= 1 {
            return Ok(self.clone());
        }
        let s = shift.rem_euclid(axis_len as isize) as usize;
        if s == 0 {
            return Ok(self.clone());
        }

        let outer: usize = self.shape[..axis].iter().product();
        let inner: usize = self.shape[axis + 1..].iter().product();
        let mut out = vec![0.0; self.data.len()];

        for o in 0..outer {
            let base = o * axis_len * inner;
            for i in 0..axis_len {
                let dst_i = (i + s) % axis_len;
                let src_start = base + i * inner;
                let dst_start = base + dst_i * inner;
                out[dst_start..dst_start + inner]
                    .copy_from_slice(&self.data[src_start..src_start + inner]);
            }
        }

        Ok(Self {
            shape: self.shape.clone(),
            data: out,
        })
    }

    /// Concatenates a sequence of equal-shape tensors along a new `axis`.
    pub fn stack(tensors: &[&Tensor], axis: usize) -> Result<Self> {
        let Some(&first) = tensors.first() else {
            return Err(KalmarError::EmptyInput("tensors"));
        };
        let rank = first.shape.len();
        if axis > rank {
            return Err(KalmarError::InvalidParameter {
                name: "axis",
                reason: format!("axis {axis} out of bounds for stack on rank {rank}"),
            });
        }
        for t in &tensors[1..] {
            if t.shape != first.shape {
                return Err(KalmarError::InvalidParameter {
                    name: "shape",
                    reason: format!(
                        "all tensors in stack must have shape {:?}, got {:?}",
                        first.shape, t.shape
                    ),
                });
            }
        }

        let mut out_shape = first.shape.clone();
        out_shape.insert(axis, tensors.len());

        let outer: usize = first.shape[..axis].iter().product();
        let inner: usize = first.shape[axis..].iter().product();
        let count = tensors.len();
        let mut out = vec![0.0; first.data.len() * count];

        for o in 0..outer {
            for (k, t) in tensors.iter().enumerate() {
                let src_start = o * inner;
                let dst_start = (o * count + k) * inner;
                out[dst_start..dst_start + inner]
                    .copy_from_slice(&t.data[src_start..src_start + inner]);
            }
        }

        Ok(Self {
            shape: out_shape,
            data: out,
        })
    }

    /// L2-normalizes tensor fibers along `axis` (equivalent to `torch.nn.functional.normalize`).
    pub fn normalize(&self, axis: usize, eps: f64) -> Result<Self> {
        if axis >= self.shape.len() {
            return Err(KalmarError::InvalidParameter {
                name: "axis",
                reason: format!("axis {axis} out of bounds for rank {}", self.shape.len()),
            });
        }
        let axis_len = self.shape[axis];
        if self.data.is_empty() || axis_len == 0 {
            return Ok(self.clone());
        }

        let outer: usize = self.shape[..axis].iter().product();
        let inner: usize = self.shape[axis + 1..].iter().product();
        let mut out = vec![0.0; self.data.len()];

        for o in 0..outer {
            let base = o * axis_len * inner;
            for j in 0..inner {
                let mut sq_sum = 0.0;
                for i in 0..axis_len {
                    let v = self.data[base + i * inner + j];
                    sq_sum += v * v;
                }
                let denom = sq_sum.sqrt().max(eps);
                for i in 0..axis_len {
                    let idx = base + i * inner + j;
                    out[idx] = self.data[idx] / denom;
                }
            }
        }

        Ok(Self {
            shape: self.shape.clone(),
            data: out,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roll_wraps_rows_and_cols() {
        let t = Tensor::from_vec(vec![2, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
        let r_left = t.roll(-1, 1).unwrap();
        assert_eq!(r_left.data(), &[2.0, 3.0, 1.0, 5.0, 6.0, 4.0]);

        let r_right = t.roll(1, 1).unwrap();
        assert_eq!(r_right.data(), &[3.0, 1.0, 2.0, 6.0, 4.0, 5.0]);

        let r_rows = t.roll(-1, 0).unwrap();
        assert_eq!(r_rows.data(), &[4.0, 5.0, 6.0, 1.0, 2.0, 3.0]);
    }

    #[test]
    fn stack_builds_new_axis() {
        let a = Tensor::from_vec(vec![2, 2], vec![1.0, 2.0, 3.0, 4.0]).unwrap();
        let b = Tensor::from_vec(vec![2, 2], vec![5.0, 6.0, 7.0, 8.0]).unwrap();

        let s_last = Tensor::stack(&[&a, &b], 2).unwrap();
        assert_eq!(s_last.shape(), &[2, 2, 2]);
        assert_eq!(s_last.data(), &[1.0, 5.0, 2.0, 6.0, 3.0, 7.0, 4.0, 8.0]);

        let s_first = Tensor::stack(&[&a, &b], 0).unwrap();
        assert_eq!(s_first.shape(), &[2, 2, 2]);
        assert_eq!(s_first.data(), &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]);
    }

    #[test]
    fn normalize_unit_vectors_along_last_axis() {
        let v = Tensor::from_vec(vec![2, 2], vec![3.0, 4.0, 0.0, 5.0]).unwrap();
        let n = v.normalize(1, 1e-12).unwrap();
        assert!((n.data()[0] - 0.6).abs() < 1e-12);
        assert!((n.data()[1] - 0.8).abs() < 1e-12);
        assert!((n.data()[2] - 0.0).abs() < 1e-12);
        assert!((n.data()[3] - 1.0).abs() < 1e-12);
    }
}
