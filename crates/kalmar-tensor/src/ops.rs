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

    /// Splits a tensor into a vector of tensors along `axis`, removing that dimension
    /// (equivalent to `torch.unbind`).
    pub fn unbind(&self, axis: usize) -> Result<Vec<Self>> {
        if axis >= self.shape.len() {
            return Err(KalmarError::InvalidParameter {
                name: "axis",
                reason: format!("axis {axis} out of bounds for rank {}", self.shape.len()),
            });
        }
        let axis_len = self.shape[axis];
        let mut out_shape = self.shape.clone();
        out_shape.remove(axis);
        let outer: usize = self.shape[..axis].iter().product();
        let inner: usize = self.shape[axis + 1..].iter().product();
        let mut outputs = Vec::with_capacity(axis_len);

        for i in 0..axis_len {
            let mut data = Vec::with_capacity(outer * inner);
            for o in 0..outer {
                let start = (o * axis_len + i) * inner;
                data.extend_from_slice(&self.data[start..start + inner]);
            }
            outputs.push(Self {
                shape: out_shape.clone(),
                data,
            });
        }
        Ok(outputs)
    }

    /// Concatenates tensors along an existing `axis` (equivalent to `torch.cat` / `np.concatenate`).
    pub fn concat(tensors: &[&Tensor], axis: usize) -> Result<Self> {
        let Some(&first) = tensors.first() else {
            return Err(KalmarError::EmptyInput("tensors"));
        };
        let rank = first.shape.len();
        if axis >= rank {
            return Err(KalmarError::InvalidParameter {
                name: "axis",
                reason: format!("axis {axis} out of bounds for concat on rank {rank}"),
            });
        }
        let mut total_axis = 0usize;
        for t in tensors {
            if t.shape.len() != rank {
                return Err(KalmarError::InvalidParameter {
                    name: "shape",
                    reason: format!(
                        "rank mismatch in concat: expected {rank}, got {}",
                        t.shape.len()
                    ),
                });
            }
            for d in 0..rank {
                if d != axis && t.shape[d] != first.shape[d] {
                    return Err(KalmarError::InvalidParameter {
                        name: "shape",
                        reason: format!("dimension {d} mismatch in concat"),
                    });
                }
            }
            total_axis += t.shape[axis];
        }
        let mut out_shape = first.shape.clone();
        out_shape[axis] = total_axis;
        let outer: usize = first.shape[..axis].iter().product();
        let inner: usize = first.shape[axis + 1..].iter().product();
        let mut out = Vec::with_capacity(outer * total_axis * inner);

        for o in 0..outer {
            for t in tensors {
                let span = t.shape[axis] * inner;
                let start = o * span;
                out.extend_from_slice(&t.data[start..start + span]);
            }
        }
        Ok(Self {
            shape: out_shape,
            data: out,
        })
    }

    /// Elementwise clamp into `[min, max]`.
    pub fn clamp(&self, min: f64, max: f64) -> Self {
        Self {
            shape: self.shape.clone(),
            data: self.data.iter().map(|&v| v.clamp(min, max)).collect(),
        }
    }

    /// Elementwise absolute value.
    pub fn abs(&self) -> Self {
        Self {
            shape: self.shape.clone(),
            data: self.data.iter().map(|&v| v.abs()).collect(),
        }
    }

    /// Elementwise natural exponential.
    pub fn exp(&self) -> Self {
        Self {
            shape: self.shape.clone(),
            data: self.data.iter().map(|&v| v.exp()).collect(),
        }
    }

    /// Elementwise natural logarithm.
    pub fn ln(&self) -> Self {
        Self {
            shape: self.shape.clone(),
            data: self.data.iter().map(|&v| v.ln()).collect(),
        }
    }

    /// Elementwise square root.
    pub fn sqrt(&self) -> Self {
        Self {
            shape: self.shape.clone(),
            data: self.data.iter().map(|&v| v.sqrt()).collect(),
        }
    }

    /// Creates a 1D tensor of `steps` evenly spaced values in `[start, end]`.
    pub fn linspace(start: f64, end: f64, steps: usize) -> Self {
        if steps == 0 {
            return Self {
                shape: vec![0],
                data: Vec::new(),
            };
        }
        if steps == 1 {
            return Self {
                shape: vec![1],
                data: vec![start],
            };
        }
        let step = (end - start) / (steps - 1) as f64;
        let data = (0..steps).map(|i| start + step * i as f64).collect();
        Self {
            shape: vec![steps],
            data,
        }
    }

    /// Returns the flat index of the maximum element.
    pub fn argmax(&self) -> Option<usize> {
        self.data
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, _)| i)
    }

    /// Returns the flat index of the minimum element.
    pub fn argmin(&self) -> Option<usize> {
        self.data
            .iter()
            .enumerate()
            .min_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, _)| i)
    }

    /// Creates a 1D tensor with values `[start, start + step, ...)` strictly before `end`
    /// (for positive `step`) or strictly after `end` (for negative `step`).
    pub fn arange(start: f64, end: f64, step: f64) -> Result<Self> {
        if step == 0.0 || !step.is_finite() {
            return Err(KalmarError::InvalidParameter {
                name: "step",
                reason: "must be finite and non-zero".into(),
            });
        }
        let mut data = Vec::new();
        let mut v = start;
        if step > 0.0 {
            while v < end {
                data.push(v);
                v += step;
            }
        } else {
            while v > end {
                data.push(v);
                v += step;
            }
        }
        Ok(Self {
            shape: vec![data.len()],
            data,
        })
    }

    /// Creates an `n x n` identity matrix.
    pub fn eye(n: usize) -> Self {
        let mut data = vec![0.0; n * n];
        for i in 0..n {
            data[i * n + i] = 1.0;
        }
        Self {
            shape: vec![n, n],
            data,
        }
    }

    /// Elementwise power `x^exp`.
    pub fn powf(&self, exp: f64) -> Self {
        Self {
            shape: self.shape.clone(),
            data: self.data.iter().map(|&v| v.powf(exp)).collect(),
        }
    }

    /// Elementwise negation `-x`.
    pub fn neg(&self) -> Self {
        Self {
            shape: self.shape.clone(),
            data: self.data.iter().map(|&v| -v).collect(),
        }
    }

    /// Elementwise hyperbolic tangent.
    pub fn tanh(&self) -> Self {
        Self {
            shape: self.shape.clone(),
            data: self.data.iter().map(|&v| v.tanh()).collect(),
        }
    }

    /// Elementwise rounding to nearest integer.
    pub fn round(&self) -> Self {
        Self {
            shape: self.shape.clone(),
            data: self.data.iter().map(|&v| v.round()).collect(),
        }
    }

    /// Removes dimensions of size 1.
    pub fn squeeze(&self) -> Self {
        let shape: Vec<usize> = self.shape.iter().copied().filter(|&d| d != 1).collect();
        Self {
            shape,
            data: self.data.clone(),
        }
    }

    /// Inserts a dimension of size 1 at `axis`.
    pub fn unsqueeze(&self, axis: usize) -> Result<Self> {
        if axis > self.shape.len() {
            return Err(KalmarError::InvalidParameter {
                name: "axis",
                reason: format!(
                    "axis {axis} out of bounds for unsqueeze on rank {}",
                    self.shape.len()
                ),
            });
        }
        let mut shape = self.shape.clone();
        shape.insert(axis, 1);
        Ok(Self {
            shape,
            data: self.data.clone(),
        })
    }

    /// Returns a 1D flattened copy of the tensor.
    pub fn flatten(&self) -> Self {
        Self {
            shape: vec![self.data.len()],
            data: self.data.clone(),
        }
    }

    /// Elementwise floor.
    pub fn floor(&self) -> Self {
        Self {
            shape: self.shape.clone(),
            data: self.data.iter().map(|&v| v.floor()).collect(),
        }
    }

    /// Elementwise ceiling.
    pub fn ceil(&self) -> Self {
        Self {
            shape: self.shape.clone(),
            data: self.data.iter().map(|&v| v.ceil()).collect(),
        }
    }

    /// Elementwise sine.
    pub fn sin(&self) -> Self {
        Self {
            shape: self.shape.clone(),
            data: self.data.iter().map(|&v| v.sin()).collect(),
        }
    }

    /// Elementwise cosine.
    pub fn cos(&self) -> Self {
        Self {
            shape: self.shape.clone(),
            data: self.data.iter().map(|&v| v.cos()).collect(),
        }
    }

    /// Elementwise sign (`-1.0`, `0.0`, or `1.0`).
    pub fn sign(&self) -> Self {
        Self {
            shape: self.shape.clone(),
            data: self
                .data
                .iter()
                .map(|&v| {
                    if v > 0.0 {
                        1.0
                    } else if v < 0.0 {
                        -1.0
                    } else {
                        0.0
                    }
                })
                .collect(),
        }
    }

    /// Elementwise reciprocal `1.0 / x`.
    pub fn recip(&self) -> Self {
        Self {
            shape: self.shape.clone(),
            data: self.data.iter().map(|&v| 1.0 / v).collect(),
        }
    }

    /// Creates a tensor of `shape` filled with `value`.
    pub fn full(shape: Vec<usize>, value: f64) -> Self {
        let len: usize = shape.iter().product();
        Self {
            shape,
            data: vec![value; len],
        }
    }

    /// Creates a tensor of zeros with the same shape as `self`.
    pub fn zeros_like(&self) -> Self {
        Self::zeros(self.shape.clone())
    }

    /// Creates a tensor of ones with the same shape as `self`.
    pub fn ones_like(&self) -> Self {
        Self::ones(self.shape.clone())
    }

    /// Returns the minimum element value, or `None` if empty.
    pub fn min(&self) -> Option<f64> {
        self.data.iter().copied().min_by(|a, b| a.total_cmp(b))
    }

    /// Returns the maximum element value, or `None` if empty.
    pub fn max(&self) -> Option<f64> {
        self.data.iter().copied().max_by(|a, b| a.total_cmp(b))
    }

    /// Dot product between two equal-length 1D tensors.
    pub fn dot(&self, other: &Self) -> Result<f64> {
        if self.shape.len() != 1 || other.shape.len() != 1 {
            return Err(KalmarError::InvalidParameter {
                name: "shape",
                reason: "dot requires 1D tensors".into(),
            });
        }
        if self.data.len() != other.data.len() {
            return Err(KalmarError::LengthMismatch {
                expected: self.data.len(),
                got: other.data.len(),
            });
        }
        Ok(self.data.iter().zip(&other.data).map(|(a, b)| a * b).sum())
    }

    /// Population variance over all elements.
    pub fn var(&self) -> Result<f64> {
        let m = self.mean()?;
        Ok(self.data.iter().map(|&v| (v - m).powi(2)).sum::<f64>() / self.data.len() as f64)
    }

    /// Population standard deviation over all elements.
    pub fn std_dev(&self) -> Result<f64> {
        Ok(self.var()?.sqrt())
    }

    /// Product of all elements.
    pub fn prod(&self) -> f64 {
        self.data.iter().product()
    }

    /// Cumulative sum over the flattened tensor.
    pub fn cumsum(&self) -> Self {
        let mut acc = 0.0;
        let data = self
            .data
            .iter()
            .map(|&v| {
                acc += v;
                acc
            })
            .collect();
        Self {
            shape: vec![self.data.len()],
            data,
        }
    }

    /// Cumulative product over the flattened tensor.
    pub fn cumprod(&self) -> Self {
        let mut acc = 1.0;
        let data = self
            .data
            .iter()
            .map(|&v| {
                acc *= v;
                acc
            })
            .collect();
        Self {
            shape: vec![self.data.len()],
            data,
        }
    }

    /// Returns the diagonal of a 2D tensor as a 1D tensor.
    pub fn diag(&self) -> Result<Self> {
        if self.shape.len() != 2 {
            return Err(KalmarError::InvalidParameter {
                name: "shape",
                reason: "diag requires a 2D tensor".into(),
            });
        }
        let n = self.shape[0].min(self.shape[1]);
        let cols = self.shape[1];
        let data = (0..n).map(|i| self.data[i * cols + i]).collect();
        Ok(Self {
            shape: vec![n],
            data,
        })
    }

    /// Returns the trace (sum of main diagonal) of a 2D tensor.
    pub fn trace(&self) -> Result<f64> {
        Ok(self.diag()?.sum())
    }

    /// Returns the lower triangular part of a 2D tensor (elements above the diagonal zeroed).
    pub fn tril(&self) -> Result<Self> {
        if self.shape.len() != 2 {
            return Err(KalmarError::InvalidParameter {
                name: "shape",
                reason: "tril requires a 2D tensor".into(),
            });
        }
        let (rows, cols) = (self.shape[0], self.shape[1]);
        let mut data = vec![0.0; rows * cols];
        for r in 0..rows {
            for c in 0..=r.min(cols.saturating_sub(1)) {
                data[r * cols + c] = self.data[r * cols + c];
            }
        }
        Ok(Self {
            shape: vec![rows, cols],
            data,
        })
    }

    /// Returns the upper triangular part of a 2D tensor (elements below the diagonal zeroed).
    pub fn triu(&self) -> Result<Self> {
        if self.shape.len() != 2 {
            return Err(KalmarError::InvalidParameter {
                name: "shape",
                reason: "triu requires a 2D tensor".into(),
            });
        }
        let (rows, cols) = (self.shape[0], self.shape[1]);
        let mut data = vec![0.0; rows * cols];
        for r in 0..rows {
            for c in r..cols {
                data[r * cols + c] = self.data[r * cols + c];
            }
        }
        Ok(Self {
            shape: vec![rows, cols],
            data,
        })
    }

    /// Elementwise conditional select: `if mask[i] { self[i] } else { other[i] }`.
    pub fn where_cond(&self, mask: &[bool], other: &Self) -> Result<Self> {
        if self.shape != other.shape || mask.len() != self.data.len() {
            return Err(KalmarError::LengthMismatch {
                expected: self.data.len(),
                got: mask.len(),
            });
        }
        let data = self
            .data
            .iter()
            .zip(&other.data)
            .zip(mask)
            .map(|((&a, &b), &m)| if m { a } else { b })
            .collect();
        Ok(Self {
            shape: self.shape.clone(),
            data,
        })
    }

    /// Returns `true` if every element is finite (not `NaN` or infinite).
    pub fn all_finite(&self) -> bool {
        self.data.iter().all(|v| v.is_finite())
    }

    /// Returns the mean along `axis`, removing that dimension.
    pub fn mean_axis(&self, axis: usize) -> Result<Self> {
        if axis >= self.shape.len() {
            return Err(KalmarError::InvalidParameter {
                name: "axis",
                reason: format!("axis {axis} out of bounds for rank {}", self.shape.len()),
            });
        }
        let n = self.shape[axis];
        if n == 0 {
            return Err(KalmarError::EmptyInput("axis"));
        }
        let s = self.sum_axis(axis)?;
        Ok(s.scale(1.0 / n as f64))
    }

    /// Returns the population variance along `axis`, removing that dimension.
    pub fn var_axis(&self, axis: usize) -> Result<Self> {
        if axis >= self.shape.len() {
            return Err(KalmarError::InvalidParameter {
                name: "axis",
                reason: format!("axis {axis} out of bounds for rank {}", self.shape.len()),
            });
        }
        let axis_len = self.shape[axis];
        if axis_len == 0 {
            return Err(KalmarError::EmptyInput("axis"));
        }
        let outer: usize = self.shape[..axis].iter().product();
        let inner: usize = self.shape[axis + 1..].iter().product();
        let mut out_shape = self.shape.clone();
        out_shape.remove(axis);
        let mut out = vec![0.0; outer * inner];

        for o in 0..outer {
            let base = o * axis_len * inner;
            for j in 0..inner {
                let mut sum = 0.0;
                for i in 0..axis_len {
                    sum += self.data[base + i * inner + j];
                }
                let mean = sum / axis_len as f64;
                let mut sq = 0.0;
                for i in 0..axis_len {
                    let d = self.data[base + i * inner + j] - mean;
                    sq += d * d;
                }
                out[o * inner + j] = sq / axis_len as f64;
            }
        }
        Ok(Self {
            shape: out_shape,
            data: out,
        })
    }

    /// Returns the population standard deviation along `axis`, removing that dimension.
    pub fn std_axis(&self, axis: usize) -> Result<Self> {
        Ok(self.var_axis(axis)?.sqrt())
    }

    /// Returns the minimum value along `axis`, removing that dimension.
    pub fn min_axis(&self, axis: usize) -> Result<Self> {
        if axis >= self.shape.len() {
            return Err(KalmarError::InvalidParameter {
                name: "axis",
                reason: format!("axis {axis} out of bounds for rank {}", self.shape.len()),
            });
        }
        let axis_len = self.shape[axis];
        if axis_len == 0 {
            return Err(KalmarError::EmptyInput("axis"));
        }
        let outer: usize = self.shape[..axis].iter().product();
        let inner: usize = self.shape[axis + 1..].iter().product();
        let mut out_shape = self.shape.clone();
        out_shape.remove(axis);
        let mut out = vec![0.0; outer * inner];

        for o in 0..outer {
            let base = o * axis_len * inner;
            for j in 0..inner {
                let mut best = self.data[base + j];
                for i in 1..axis_len {
                    let v = self.data[base + i * inner + j];
                    if v < best {
                        best = v;
                    }
                }
                out[o * inner + j] = best;
            }
        }
        Ok(Self {
            shape: out_shape,
            data: out,
        })
    }

    /// Returns the maximum value along `axis`, removing that dimension.
    pub fn max_axis(&self, axis: usize) -> Result<Self> {
        if axis >= self.shape.len() {
            return Err(KalmarError::InvalidParameter {
                name: "axis",
                reason: format!("axis {axis} out of bounds for rank {}", self.shape.len()),
            });
        }
        let axis_len = self.shape[axis];
        if axis_len == 0 {
            return Err(KalmarError::EmptyInput("axis"));
        }
        let outer: usize = self.shape[..axis].iter().product();
        let inner: usize = self.shape[axis + 1..].iter().product();
        let mut out_shape = self.shape.clone();
        out_shape.remove(axis);
        let mut out = vec![0.0; outer * inner];

        for o in 0..outer {
            let base = o * axis_len * inner;
            for j in 0..inner {
                let mut best = self.data[base + j];
                for i in 1..axis_len {
                    let v = self.data[base + i * inner + j];
                    if v > best {
                        best = v;
                    }
                }
                out[o * inner + j] = best;
            }
        }
        Ok(Self {
            shape: out_shape,
            data: out,
        })
    }

    /// Reverses elements along `axis`.
    pub fn flip(&self, axis: usize) -> Result<Self> {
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
        let outer: usize = self.shape[..axis].iter().product();
        let inner: usize = self.shape[axis + 1..].iter().product();
        let mut out = vec![0.0; self.data.len()];

        for o in 0..outer {
            let base = o * axis_len * inner;
            for i in 0..axis_len {
                let src = base + i * inner;
                let dst = base + (axis_len - 1 - i) * inner;
                out[dst..dst + inner].copy_from_slice(&self.data[src..src + inner]);
            }
        }
        Ok(Self {
            shape: self.shape.clone(),
            data: out,
        })
    }

    /// Pads `axis` with `before` and `after` copies of `value`.
    pub fn pad(&self, axis: usize, before: usize, after: usize, value: f64) -> Result<Self> {
        if axis >= self.shape.len() {
            return Err(KalmarError::InvalidParameter {
                name: "axis",
                reason: format!("axis {axis} out of bounds for rank {}", self.shape.len()),
            });
        }
        let axis_len = self.shape[axis];
        let new_axis_len = axis_len + before + after;
        let outer: usize = self.shape[..axis].iter().product();
        let inner: usize = self.shape[axis + 1..].iter().product();
        let mut out_shape = self.shape.clone();
        out_shape[axis] = new_axis_len;
        let mut out = vec![value; outer * new_axis_len * inner];

        for o in 0..outer {
            let src_base = o * axis_len * inner;
            let dst_base = o * new_axis_len * inner + before * inner;
            let span = axis_len * inner;
            out[dst_base..dst_base + span].copy_from_slice(&self.data[src_base..src_base + span]);
        }
        Ok(Self {
            shape: out_shape,
            data: out,
        })
    }

    /// Replaces elements where `mask[i]` is `true` with `value`.
    pub fn masked_fill(&self, mask: &[bool], value: f64) -> Result<Self> {
        if mask.len() != self.data.len() {
            return Err(KalmarError::LengthMismatch {
                expected: self.data.len(),
                got: mask.len(),
            });
        }
        let data = self
            .data
            .iter()
            .zip(mask)
            .map(|(&v, &m)| if m { value } else { v })
            .collect();
        Ok(Self {
            shape: self.shape.clone(),
            data,
        })
    }

    /// Returns the index of the maximum element along `axis`, removing that dimension.
    pub fn argmax_axis(&self, axis: usize) -> Result<Vec<usize>> {
        if axis >= self.shape.len() {
            return Err(KalmarError::InvalidParameter {
                name: "axis",
                reason: format!("axis {axis} out of bounds for rank {}", self.shape.len()),
            });
        }
        let axis_len = self.shape[axis];
        if axis_len == 0 {
            return Err(KalmarError::EmptyInput("axis"));
        }
        let outer: usize = self.shape[..axis].iter().product();
        let inner: usize = self.shape[axis + 1..].iter().product();
        let mut out = Vec::with_capacity(outer * inner);
        for o in 0..outer {
            let base = o * axis_len * inner;
            for j in 0..inner {
                let mut best_i = 0;
                let mut best_v = self.data[base + j];
                for i in 1..axis_len {
                    let v = self.data[base + i * inner + j];
                    if v > best_v {
                        best_v = v;
                        best_i = i;
                    }
                }
                out.push(best_i);
            }
        }
        Ok(out)
    }

    /// Returns the index of the minimum element along `axis`, removing that dimension.
    pub fn argmin_axis(&self, axis: usize) -> Result<Vec<usize>> {
        if axis >= self.shape.len() {
            return Err(KalmarError::InvalidParameter {
                name: "axis",
                reason: format!("axis {axis} out of bounds for rank {}", self.shape.len()),
            });
        }
        let axis_len = self.shape[axis];
        if axis_len == 0 {
            return Err(KalmarError::EmptyInput("axis"));
        }
        let outer: usize = self.shape[..axis].iter().product();
        let inner: usize = self.shape[axis + 1..].iter().product();
        let mut out = Vec::with_capacity(outer * inner);
        for o in 0..outer {
            let base = o * axis_len * inner;
            for j in 0..inner {
                let mut best_i = 0;
                let mut best_v = self.data[base + j];
                for i in 1..axis_len {
                    let v = self.data[base + i * inner + j];
                    if v < best_v {
                        best_v = v;
                        best_i = i;
                    }
                }
                out.push(best_i);
            }
        }
        Ok(out)
    }

    /// Repeats each slice along `axis` `repeats` times.
    pub fn repeat(&self, axis: usize, repeats: usize) -> Result<Self> {
        if axis >= self.shape.len() {
            return Err(KalmarError::InvalidParameter {
                name: "axis",
                reason: format!("axis {axis} out of bounds for rank {}", self.shape.len()),
            });
        }
        let axis_len = self.shape[axis];
        let outer: usize = self.shape[..axis].iter().product();
        let inner: usize = self.shape[axis + 1..].iter().product();
        let mut out_shape = self.shape.clone();
        out_shape[axis] = axis_len * repeats;
        let mut out = Vec::with_capacity(self.data.len() * repeats);
        for o in 0..outer {
            let base = o * axis_len * inner;
            for i in 0..axis_len {
                let slice = &self.data[base + i * inner..base + (i + 1) * inner];
                for _ in 0..repeats {
                    out.extend_from_slice(slice);
                }
            }
        }
        Ok(Self {
            shape: out_shape,
            data: out,
        })
    }

    /// Splits a tensor into chunks of size `chunk_size` along `axis`.
    pub fn split(&self, axis: usize, chunk_size: usize) -> Result<Vec<Self>> {
        if axis >= self.shape.len() {
            return Err(KalmarError::InvalidParameter {
                name: "axis",
                reason: format!("axis {axis} out of bounds for rank {}", self.shape.len()),
            });
        }
        if chunk_size == 0 {
            return Err(KalmarError::InvalidParameter {
                name: "chunk_size",
                reason: "must be >= 1".into(),
            });
        }
        let axis_len = self.shape[axis];
        let outer: usize = self.shape[..axis].iter().product();
        let inner: usize = self.shape[axis + 1..].iter().product();
        let mut chunks = Vec::new();
        let mut start_i = 0;
        while start_i < axis_len {
            let len_i = chunk_size.min(axis_len - start_i);
            let mut out_shape = self.shape.clone();
            out_shape[axis] = len_i;
            let mut data = Vec::with_capacity(outer * len_i * inner);
            for o in 0..outer {
                let base = o * axis_len * inner;
                let s = base + start_i * inner;
                data.extend_from_slice(&self.data[s..s + len_i * inner]);
            }
            chunks.push(Self {
                shape: out_shape,
                data,
            });
            start_i += len_i;
        }
        Ok(chunks)
    }

    /// Tiles the flattened tensor `reps` times.
    pub fn tile(&self, reps: usize) -> Self {
        let mut data = Vec::with_capacity(self.data.len() * reps);
        for _ in 0..reps {
            data.extend_from_slice(&self.data);
        }
        Self {
            shape: vec![data.len()],
            data,
        }
    }

    /// Gathers elements from the flattened tensor at the given `indices`.
    pub fn take(&self, indices: &[usize]) -> Result<Self> {
        let mut data = Vec::with_capacity(indices.len());
        for &idx in indices {
            let &v = self
                .data
                .get(idx)
                .ok_or_else(|| KalmarError::InvalidParameter {
                    name: "indices",
                    reason: format!("index {idx} out of bounds for len {}", self.data.len()),
                })?;
            data.push(v);
        }
        Ok(Self {
            shape: vec![indices.len()],
            data,
        })
    }

    /// Returns a copy with `values[k]` added at flattened position `indices[k]`.
    pub fn scatter_add(&self, indices: &[usize], values: &[f64]) -> Result<Self> {
        if indices.len() != values.len() {
            return Err(KalmarError::LengthMismatch {
                expected: indices.len(),
                got: values.len(),
            });
        }
        let mut data = self.data.clone();
        for (&idx, &val) in indices.iter().zip(values) {
            let slot = data
                .get_mut(idx)
                .ok_or_else(|| KalmarError::InvalidParameter {
                    name: "indices",
                    reason: format!("index {idx} out of bounds for len {}", self.data.len()),
                })?;
            *slot += val;
        }
        Ok(Self {
            shape: self.shape.clone(),
            data,
        })
    }

    /// Computes the L2 (Frobenius) norm over all elements.
    pub fn norm(&self) -> f64 {
        self.data.iter().map(|&v| v * v).sum::<f64>().sqrt()
    }

    /// Clips the tensor's L2 norm in-place style, returning a scaled copy if `norm > max_norm`.
    pub fn clip_norm(&self, max_norm: f64) -> Result<Self> {
        if max_norm <= 0.0 || !max_norm.is_finite() {
            return Err(KalmarError::InvalidParameter {
                name: "max_norm",
                reason: "must be finite and > 0".into(),
            });
        }
        let n = self.norm();
        if n > max_norm {
            Ok(self.scale(max_norm / n))
        } else {
            Ok(self.clone())
        }
    }

    /// Elementwise approximate equality check matching `numpy.allclose` semantics (`|a-b| <= atol + rtol*|b|`).
    pub fn allclose(&self, other: &Self, rtol: f64, atol: f64) -> bool {
        if self.shape != other.shape {
            return false;
        }
        self.data
            .iter()
            .zip(&other.data)
            .all(|(&a, &b)| (a - b).abs() <= atol + rtol * b.abs())
    }

    /// Creates a 1D tensor of `steps` logarithmically spaced values (`10^start` to `10^end`).
    pub fn logspace(start: f64, end: f64, steps: usize) -> Self {
        let lin = Self::linspace(start, end, steps);
        Self {
            shape: lin.shape,
            data: lin.data.into_iter().map(|v| 10.0_f64.powf(v)).collect(),
        }
    }

    /// Creates a 1D tensor of `steps` geometrically spaced values in `[start, end]` (`start, end > 0`).
    pub fn geomspace(start: f64, end: f64, steps: usize) -> Result<Self> {
        if start <= 0.0 || end <= 0.0 {
            return Err(KalmarError::InvalidParameter {
                name: "start/end",
                reason: "geomspace requires positive start and end".into(),
            });
        }
        let lin = Self::linspace(start.ln(), end.ln(), steps);
        Ok(Self {
            shape: lin.shape,
            data: lin.data.into_iter().map(|v| v.exp()).collect(),
        })
    }

    /// Elementwise `exp(x) - 1`.
    pub fn expm1(&self) -> Self {
        Self {
            shape: self.shape.clone(),
            data: self.data.iter().map(|&v| v.exp_m1()).collect(),
        }
    }

    /// Elementwise `ln(1 + x)`.
    pub fn ln_1p(&self) -> Self {
        Self {
            shape: self.shape.clone(),
            data: self.data.iter().map(|&v| v.ln_1p()).collect(),
        }
    }

    /// Elementwise hyperbolic sine.
    pub fn sinh(&self) -> Self {
        Self {
            shape: self.shape.clone(),
            data: self.data.iter().map(|&v| v.sinh()).collect(),
        }
    }

    /// Elementwise hyperbolic cosine.
    pub fn cosh(&self) -> Self {
        Self {
            shape: self.shape.clone(),
            data: self.data.iter().map(|&v| v.cosh()).collect(),
        }
    }

    /// Elementwise arctangent.
    pub fn atan(&self) -> Self {
        Self {
            shape: self.shape.clone(),
            data: self.data.iter().map(|&v| v.atan()).collect(),
        }
    }

    /// Elementwise normalized sinc `sin(pi*x) / (pi*x)` with `sinc(0) = 1`.
    pub fn sinc(&self) -> Self {
        Self {
            shape: self.shape.clone(),
            data: self
                .data
                .iter()
                .map(|&v| {
                    if v == 0.0 {
                        1.0
                    } else {
                        let px = std::f64::consts::PI * v;
                        px.sin() / px
                    }
                })
                .collect(),
        }
    }

    /// Elementwise linear interpolation `self + t * (other - self)`.
    pub fn lerp(&self, other: &Self, t: f64) -> Result<Self> {
        if self.shape != other.shape {
            return Err(KalmarError::InvalidParameter {
                name: "shape",
                reason: "lerp requires matching shapes".into(),
            });
        }
        let data = self
            .data
            .iter()
            .zip(&other.data)
            .map(|(&a, &b)| a + t * (b - a))
            .collect();
        Ok(Self {
            shape: self.shape.clone(),
            data,
        })
    }

    /// Replaces `NaN` with `nan_val`, `+inf` with `posinf`, and `-inf` with `neginf`.
    pub fn nan_to_num(&self, nan_val: f64, posinf: f64, neginf: f64) -> Self {
        let data = self
            .data
            .iter()
            .map(|&v| {
                if v.is_nan() {
                    nan_val
                } else if v == f64::INFINITY {
                    posinf
                } else if v == f64::NEG_INFINITY {
                    neginf
                } else {
                    v
                }
            })
            .collect();
        Self {
            shape: self.shape.clone(),
            data,
        }
    }

    /// Returns `true` if any element is `NaN`.
    pub fn any_nan(&self) -> bool {
        self.data.iter().any(|v| v.is_nan())
    }

    /// Returns `true` if any element is infinite.
    pub fn any_inf(&self) -> bool {
        self.data.iter().any(|v| v.is_infinite())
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
    fn unbind_concat_math_and_linspace() {
        let t = Tensor::from_vec(vec![2, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
        let parts = t.unbind(1).unwrap();
        assert_eq!(parts.len(), 3);
        assert_eq!(parts[0].data(), &[1.0, 4.0]);

        let rejoined = Tensor::stack(&[&parts[0], &parts[1], &parts[2]], 1).unwrap();
        assert_eq!(rejoined, t);

        let a = Tensor::from_vec(vec![2, 2], vec![1.0, 2.0, 3.0, 4.0]).unwrap();
        let b = Tensor::from_vec(vec![1, 2], vec![5.0, 6.0]).unwrap();
        let c = Tensor::concat(&[&a, &b], 0).unwrap();
        assert_eq!(c.shape(), &[3, 2]);
        assert_eq!(c.data(), &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);

        let ls = Tensor::linspace(0.0, 1.0, 5);
        assert_eq!(ls.data(), &[0.0, 0.25, 0.5, 0.75, 1.0]);
        assert_eq!(ls.argmax(), Some(4));
        assert_eq!(ls.argmin(), Some(0));

        assert_eq!(
            Tensor::from_vec(vec![3], vec![-2.0, 0.5, 5.0])
                .unwrap()
                .clamp(0.0, 1.0)
                .data(),
            &[0.0, 0.5, 1.0]
        );
        assert_eq!(
            Tensor::from_vec(vec![2], vec![-3.0, 4.0])
                .unwrap()
                .abs()
                .data(),
            &[3.0, 4.0]
        );
    }

    #[test]
    fn arange_eye_shape_and_elementwise_ops() {
        let ar = Tensor::arange(0.0, 5.0, 1.0).unwrap();
        assert_eq!(ar.data(), &[0.0, 1.0, 2.0, 3.0, 4.0]);

        let id = Tensor::eye(2);
        assert_eq!(id.shape(), &[2, 2]);
        assert_eq!(id.data(), &[1.0, 0.0, 0.0, 1.0]);

        let sq = id.unsqueeze(0).unwrap();
        assert_eq!(sq.shape(), &[1, 2, 2]);
        assert_eq!(sq.squeeze().shape(), &[2, 2]);
        assert_eq!(id.flatten().shape(), &[4]);

        let x = Tensor::from_vec(vec![2], vec![2.0, -3.0]).unwrap();
        assert_eq!(x.powf(2.0).data(), &[4.0, 9.0]);
        assert_eq!(x.neg().data(), &[-2.0, 3.0]);
        assert_eq!(
            Tensor::from_vec(vec![2], vec![1.4, 1.6])
                .unwrap()
                .round()
                .data(),
            &[1.0, 2.0]
        );
        assert!(x.tanh().data()[0] > 0.9);
    }

    #[test]
    fn batch3_math_creation_and_dot() {
        let t = Tensor::from_vec(vec![3], vec![-1.7, 0.0, 2.3]).unwrap();
        assert_eq!(t.floor().data(), &[-2.0, 0.0, 2.0]);
        assert_eq!(t.ceil().data(), &[-1.0, 0.0, 3.0]);
        assert_eq!(t.sign().data(), &[-1.0, 0.0, 1.0]);
        assert_eq!(t.min(), Some(-1.7));
        assert_eq!(t.max(), Some(2.3));
        assert_eq!(t.zeros_like().data(), &[0.0, 0.0, 0.0]);
        assert_eq!(t.ones_like().data(), &[1.0, 1.0, 1.0]);
        assert_eq!(Tensor::full(vec![2, 2], 7.0).data(), &[7.0, 7.0, 7.0, 7.0]);
        assert_eq!(
            Tensor::from_vec(vec![2], vec![2.0, 4.0])
                .unwrap()
                .recip()
                .data(),
            &[0.5, 0.25]
        );
        assert!(
            (Tensor::from_vec(vec![1], vec![0.0]).unwrap().cos().data()[0] - 1.0).abs() < 1e-12
        );
        assert!(Tensor::from_vec(vec![1], vec![0.0]).unwrap().sin().data()[0].abs() < 1e-12);

        let a = Tensor::from_vec(vec![3], vec![1.0, 2.0, 3.0]).unwrap();
        let b = Tensor::from_vec(vec![3], vec![4.0, 5.0, 6.0]).unwrap();
        assert!((a.dot(&b).unwrap() - 32.0).abs() < 1e-12);
    }

    #[test]
    fn batch4_stats_triangular_and_where() {
        let v = Tensor::from_vec(vec![4], vec![1.0, 2.0, 3.0, 4.0]).unwrap();
        assert!((v.var().unwrap() - 1.25).abs() < 1e-12);
        assert!((v.std_dev().unwrap() - 1.25_f64.sqrt()).abs() < 1e-12);
        assert!((v.prod() - 24.0).abs() < 1e-12);
        assert_eq!(v.cumsum().data(), &[1.0, 3.0, 6.0, 10.0]);
        assert_eq!(v.cumprod().data(), &[1.0, 2.0, 6.0, 24.0]);
        assert!(v.all_finite());

        let m = Tensor::from_vec(vec![2, 2], vec![1.0, 2.0, 3.0, 4.0]).unwrap();
        assert_eq!(m.diag().unwrap().data(), &[1.0, 4.0]);
        assert!((m.trace().unwrap() - 5.0).abs() < 1e-12);
        assert_eq!(m.tril().unwrap().data(), &[1.0, 0.0, 3.0, 4.0]);
        assert_eq!(m.triu().unwrap().data(), &[1.0, 2.0, 0.0, 4.0]);

        let other = Tensor::zeros(vec![4]);
        let selected = v.where_cond(&[true, false, true, false], &other).unwrap();
        assert_eq!(selected.data(), &[1.0, 0.0, 3.0, 0.0]);
    }

    #[test]
    fn batch5_axis_stats_flip_pad_and_masked_fill() {
        let m = Tensor::from_vec(vec![2, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
        assert_eq!(m.mean_axis(1).unwrap().data(), &[2.0, 5.0]);
        assert!((m.var_axis(1).unwrap().data()[0] - (2.0 / 3.0)).abs() < 1e-12);
        assert!((m.std_axis(1).unwrap().data()[0] - (2.0_f64 / 3.0).sqrt()).abs() < 1e-12);
        assert_eq!(m.min_axis(0).unwrap().data(), &[1.0, 2.0, 3.0]);
        assert_eq!(m.max_axis(0).unwrap().data(), &[4.0, 5.0, 6.0]);

        assert_eq!(m.flip(1).unwrap().data(), &[3.0, 2.0, 1.0, 6.0, 5.0, 4.0]);
        let padded = Tensor::from_vec(vec![2], vec![1.0, 2.0])
            .unwrap()
            .pad(0, 1, 2, -1.0)
            .unwrap();
        assert_eq!(padded.data(), &[-1.0, 1.0, 2.0, -1.0, -1.0]);

        let filled = Tensor::from_vec(vec![3], vec![1.0, 2.0, 3.0])
            .unwrap()
            .masked_fill(&[false, true, false], 0.0)
            .unwrap();
        assert_eq!(filled.data(), &[1.0, 0.0, 3.0]);
    }

    #[test]
    fn batch6_argmax_argmin_repeat_and_split() {
        let t = Tensor::from_vec(vec![2, 3], vec![1.0, 5.0, 3.0, 6.0, 2.0, 4.0]).unwrap();
        assert_eq!(t.argmax_axis(1).unwrap(), vec![1, 0]);
        assert_eq!(t.argmin_axis(1).unwrap(), vec![0, 1]);

        let rep = Tensor::from_vec(vec![2], vec![1.0, 2.0])
            .unwrap()
            .repeat(0, 3)
            .unwrap();
        assert_eq!(rep.data(), &[1.0, 1.0, 1.0, 2.0, 2.0, 2.0]);

        let parts = t.split(1, 2).unwrap();
        assert_eq!(parts.len(), 2);
        assert_eq!(parts[0].shape(), &[2, 2]);
        assert_eq!(parts[1].shape(), &[2, 1]);
    }

    #[test]
    fn batch7_tile_take_scatter_norm_and_allclose() {
        let t = Tensor::from_vec(vec![3], vec![1.0, 2.0, 3.0]).unwrap();
        assert_eq!(t.tile(2).data(), &[1.0, 2.0, 3.0, 1.0, 2.0, 3.0]);
        assert_eq!(t.take(&[2, 0, 2]).unwrap().data(), &[3.0, 1.0, 3.0]);
        assert_eq!(
            t.scatter_add(&[0, 2, 2], &[10.0, 5.0, 5.0]).unwrap().data(),
            &[11.0, 2.0, 13.0]
        );

        let v = Tensor::from_vec(vec![2], vec![3.0, 4.0]).unwrap();
        assert!((v.norm() - 5.0).abs() < 1e-12);
        let clipped = v.clip_norm(2.5).unwrap();
        assert!((clipped.norm() - 2.5).abs() < 1e-12);
        assert!(v.allclose(
            &Tensor::from_vec(vec![2], vec![3.0, 4.0001]).unwrap(),
            1e-3,
            1e-3
        ));
    }

    #[test]
    fn batch8_spaces_trig_lerp_and_nan_helpers() {
        let lg = Tensor::logspace(0.0, 2.0, 3);
        assert!((lg.data()[0] - 1.0).abs() < 1e-12);
        assert!((lg.data()[2] - 100.0).abs() < 1e-12);

        let gm = Tensor::geomspace(1.0, 16.0, 3).unwrap();
        assert!((gm.data()[1] - 4.0).abs() < 1e-12);

        let x = Tensor::from_vec(vec![2], vec![0.0, 1.0]).unwrap();
        assert!(x.expm1().data()[0].abs() < 1e-12);
        assert!(x.ln_1p().data()[0].abs() < 1e-12);
        assert!((x.cosh().data()[0] - 1.0).abs() < 1e-12);
        assert!(x.sinh().data()[0].abs() < 1e-12);
        assert!(x.atan().data()[0].abs() < 1e-12);
        assert!((x.sinc().data()[0] - 1.0).abs() < 1e-12);

        let y = Tensor::from_vec(vec![2], vec![10.0, 11.0]).unwrap();
        assert_eq!(x.lerp(&y, 0.5).unwrap().data(), &[5.0, 6.0]);

        let messy =
            Tensor::from_vec(vec![3], vec![f64::NAN, f64::INFINITY, f64::NEG_INFINITY]).unwrap();
        assert!(messy.any_nan());
        assert!(messy.any_inf());
        assert_eq!(messy.nan_to_num(0.0, 9.0, -9.0).data(), &[0.0, 9.0, -9.0]);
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
