//! Reverse-mode automatic differentiation over [`Tensor`] values.
//!
//! A [`Tape`] records every operation. [`Tape::backward`] then walks it in reverse to get the
//! gradient of a scalar with respect to each variable and parameter.
//!
//! ```
//! use kalmar_tensor::{Tensor, autograd::Tape};
//!
//! // f(w) = sum((x * w)^2)
//! let mut tape = Tape::new();
//! let x = tape.constant(Tensor::from_vec(vec![2], vec![1.0, 2.0])?);
//! let w = tape.var(Tensor::scalar(3.0));
//! let y = tape.mul(x, w)?;
//! let squared = tape.mul(y, y)?;
//! let f = tape.sum(squared);
//!
//! assert_eq!(tape.value(f).data(), [45.0]);
//! assert_eq!(tape.backward(f)?.get(w).unwrap().data(), [30.0]);
//! # Ok::<(), kalmar_core::KalmarError>(())
//! ```

use std::borrow::Cow;
use std::sync::atomic::{AtomicU64, Ordering};

use kalmar_core::{KalmarError, Result};

use crate::nn::{log_softmax, ParamId, Params};
use crate::{product, Tensor};

/// Value recorded on a [`Tape`]. Using it with another tape panics.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Var {
    tape: u64,
    index: usize,
}

#[derive(Debug, Clone)]
enum Op {
    Leaf,
    Add(usize, usize),
    Sub(usize, usize),
    Mul(usize, usize),
    Div(usize, usize),
    MatMul(usize, usize),
    BatchMatMul(usize, usize),
    Embedding(usize, Vec<usize>),
    Flash(usize, usize, usize, usize, bool),
    /// Product with the second matrix transposed.
    MatMulTransposed(usize, usize),
    Transpose(usize),
    /// Reshapes and sums differ only in how the gradient returns to the input shape.
    Reshape(usize),
    Sum(usize),
    Scale(usize, f64),
    Relu(usize),
    Sigmoid(usize),
    Tanh(usize),
    Exp(usize),
    Ln(usize),
    CrossEntropy(usize, Vec<usize>),
}

#[derive(Debug, Clone)]
struct Node<'p> {
    /// Parameters are borrowed, so that using them does not copy them.
    value: Cow<'p, Tensor>,
    op: Op,
    /// Whether a variable or parameter affects this value.
    tracked: bool,
}

/// Dynamic computation graph.
#[derive(Debug)]
pub struct Tape<'p> {
    id: u64,
    nodes: Vec<Node<'p>>,
    params: Option<&'p Params>,
    /// Position of each parameter that was used.
    used_params: Vec<Option<usize>>,
}

/// Result of [`Tape::backward`].
#[derive(Debug, Clone)]
pub struct Gradients {
    tape: u64,
    nodes: Vec<Option<Tensor>>,
    used_params: Vec<Option<usize>>,
}

impl Gradients {
    /// Gradient with respect to `v`, or `None` if `v` does not affect the target or is constant.
    pub fn get(&self, v: Var) -> Option<&Tensor> {
        assert_eq!(v.tape, self.tape, "variable belongs to another tape");
        self.nodes.get(v.index)?.as_ref()
    }

    /// Gradient with respect to a parameter, or `None` if it does not affect the target.
    pub fn param(&self, id: ParamId) -> Option<&Tensor> {
        let node = (*self.used_params.get(id.0)?)?;
        self.nodes[node].as_ref()
    }
}

impl Default for Tape<'_> {
    fn default() -> Self {
        Self::new()
    }
}

impl<'p> Tape<'p> {
    pub fn new() -> Self {
        static NEXT_ID: AtomicU64 = AtomicU64::new(0);
        Self {
            id: NEXT_ID.fetch_add(1, Ordering::Relaxed),
            nodes: Vec::new(),
            params: None,
            used_params: Vec::new(),
        }
    }

    /// Tape for a model whose weights live in `params`.
    pub fn with_params(params: &'p Params) -> Self {
        Self {
            params: Some(params),
            used_params: vec![None; params.len()],
            ..Self::new()
        }
    }

    /// Records an input to differentiate with respect to.
    pub fn var(&mut self, value: Tensor) -> Var {
        self.push(Cow::Owned(value), Op::Leaf, true)
    }

    /// Records an input that needs no gradient, such as training data.
    pub fn constant(&mut self, value: Tensor) -> Var {
        self.push(Cow::Owned(value), Op::Leaf, false)
    }

    /// Records a model parameter. Gradients of repeated uses add up.
    ///
    /// Panics if the tape was not created with the [`Params`] that hold `id`.
    pub fn param(&mut self, id: ParamId) -> Var {
        if let Some(index) = self.used_params.get(id.0).copied().flatten() {
            return Var {
                tape: self.id,
                index,
            };
        }
        let params = self.params.expect("tape was created without parameters");
        let v = self.push(Cow::Borrowed(params.get(id)), Op::Leaf, true);
        self.used_params[id.0] = Some(v.index);
        v
    }

    pub fn value(&self, v: Var) -> &Tensor {
        &self.nodes[self.index(v)].value
    }

    /// Sum with broadcasting.
    pub fn add(&mut self, a: Var, b: Var) -> Result<Var> {
        let value = self.value(a).add(self.value(b))?;
        Ok(self.record(value, &[a, b], Op::Add(a.index, b.index)))
    }

    /// Difference with broadcasting.
    pub fn sub(&mut self, a: Var, b: Var) -> Result<Var> {
        let value = self.value(a).sub(self.value(b))?;
        Ok(self.record(value, &[a, b], Op::Sub(a.index, b.index)))
    }

    /// Element-wise product with broadcasting.
    pub fn mul(&mut self, a: Var, b: Var) -> Result<Var> {
        let value = self.value(a).mul(self.value(b))?;
        Ok(self.record(value, &[a, b], Op::Mul(a.index, b.index)))
    }

    /// Element-wise quotient with broadcasting.
    pub fn div(&mut self, a: Var, b: Var) -> Result<Var> {
        let value = self.value(a).div(self.value(b))?;
        Ok(self.record(value, &[a, b], Op::Div(a.index, b.index)))
    }

    /// Product over the final two axes with matching batch dimensions.
    pub fn batch_matmul(&mut self, a: Var, b: Var) -> Result<Var> {
        let value = self.value(a).batch_matmul(self.value(b))?;
        Ok(self.record(value, &[a, b], Op::BatchMatMul(a.index, b.index)))
    }

    /// Gather embedding rows without allocating one-hot vectors.
    pub fn embedding(&mut self, weight: Var, ids: &[usize]) -> Result<Var> {
        let source = self.value(weight);
        let [rows, width] = *source.shape() else {
            return Err(super::execution::error("expected embedding matrix"));
        };
        if width == 0 || ids.iter().any(|&i| i >= rows) {
            return Err(super::execution::error("invalid embedding index or width"));
        }
        let mut data = Vec::with_capacity(super::axes::size(&[ids.len(), width])?);
        for &i in ids {
            data.extend_from_slice(&source.data[i * width..(i + 1) * width]);
        }
        Ok(self.record(
            Tensor::from_vec(vec![ids.len(), width], data)?,
            &[weight],
            Op::Embedding(weight.index, ids.to_vec()),
        ))
    }
    /// Bidirectional encoder attention or cross-attention with unequal sequence lengths.
    pub fn attend(&mut self, q: Var, k: Var, v: Var, h: usize) -> Result<Var> {
        let y =
            super::transformer::attention(self.value(q), self.value(k), self.value(v), h, false)?;
        Ok(self.record(
            y,
            &[q, k, v],
            Op::Flash(q.index, k.index, v.index, h, false),
        ))
    }
    pub fn flash(&mut self, q: Var, k: Var, v: Var, h: usize) -> Result<Var> {
        let y = super::transformer::flash(self.value(q), self.value(k), self.value(v), h)?;
        Ok(self.record(y, &[q, k, v], Op::Flash(q.index, k.index, v.index, h, true)))
    }
    /// Matrix product of 2D tensors.
    pub fn matmul(&mut self, a: Var, b: Var) -> Result<Var> {
        let value = self.value(a).matmul(self.value(b))?;
        Ok(self.record(value, &[a, b], Op::MatMul(a.index, b.index)))
    }

    /// `a @ b^T` for 2D tensors. Faster than transposing `b` first.
    pub fn matmul_transposed(&mut self, a: Var, b: Var) -> Result<Var> {
        let (left, right) = (self.value(a), self.value(b));
        let value = product(left.as_matrix()?, right.as_matrix()?.transposed())?;
        Ok(self.record(value, &[a, b], Op::MatMulTransposed(a.index, b.index)))
    }

    /// Transpose of a 2D tensor.
    pub fn transpose(&mut self, a: Var) -> Result<Var> {
        let value = self.value(a).transpose()?;
        Ok(self.record(value, &[a], Op::Transpose(a.index)))
    }

    pub fn reshape(&mut self, a: Var, shape: Vec<usize>) -> Result<Var> {
        let value = self.value(a).reshape(shape)?;
        Ok(self.record(value, &[a], Op::Reshape(a.index)))
    }

    /// Sum of all elements, as a scalar.
    pub fn sum(&mut self, a: Var) -> Var {
        let value = Tensor::scalar(self.value(a).sum());
        self.record(value, &[a], Op::Sum(a.index))
    }

    /// Sum over one dimension, which stays with size 1.
    pub fn sum_axis(&mut self, a: Var, axis: usize) -> Result<Var> {
        let value = self.value(a).sum_axis(axis)?;
        Ok(self.record(value, &[a], Op::Sum(a.index)))
    }

    /// Mean of all elements, as a scalar.
    pub fn mean(&mut self, a: Var) -> Result<Var> {
        let n = self.value(a).numel();
        if n == 0 {
            return Err(KalmarError::EmptyInput("tensor"));
        }
        let sum = self.sum(a);
        Ok(self.scale(sum, 1.0 / n as f64))
    }

    pub fn scale(&mut self, a: Var, factor: f64) -> Var {
        let value = self.value(a).scale(factor);
        self.record(value, &[a], Op::Scale(a.index, factor))
    }

    pub fn relu(&mut self, a: Var) -> Var {
        let value = self.value(a).relu();
        self.record(value, &[a], Op::Relu(a.index))
    }

    pub fn sigmoid(&mut self, a: Var) -> Var {
        let value = self.value(a).sigmoid();
        self.record(value, &[a], Op::Sigmoid(a.index))
    }

    pub fn tanh(&mut self, a: Var) -> Var {
        let value = self.value(a).map(f64::tanh);
        self.record(value, &[a], Op::Tanh(a.index))
    }

    pub fn exp(&mut self, a: Var) -> Var {
        let value = self.value(a).map(f64::exp);
        self.record(value, &[a], Op::Exp(a.index))
    }

    /// Natural logarithm.
    pub fn ln(&mut self, a: Var) -> Var {
        let value = self.value(a).map(f64::ln);
        self.record(value, &[a], Op::Ln(a.index))
    }

    /// Mean squared error between tensors of the same shape.
    pub fn mse(&mut self, prediction: Var, target: Var) -> Result<Var> {
        let (p, t) = (self.value(prediction).shape(), self.value(target).shape());
        if p != t {
            // Broadcasting here would hide mistakes such as [n] against [n, 1].
            return Err(KalmarError::InvalidParameter {
                name: "target",
                reason: format!("shape {t:?} differs from the prediction {p:?}"),
            });
        }
        let error = self.sub(prediction, target)?;
        let squared = self.mul(error, error)?;
        self.mean(squared)
    }

    /// Mean cross-entropy of `[batch, classes]` logits against one class index per row.
    pub fn cross_entropy(&mut self, logits: Var, targets: &[usize]) -> Result<Var> {
        let value = self.value(logits);
        let &[batch, classes] = value.shape() else {
            return Err(KalmarError::InvalidParameter {
                name: "logits",
                reason: "must have shape [batch, classes]".into(),
            });
        };
        if batch != targets.len() {
            return Err(KalmarError::LengthMismatch {
                expected: batch,
                got: targets.len(),
            });
        }
        if batch == 0 {
            return Err(KalmarError::EmptyInput("logits"));
        }
        if targets.iter().any(|&t| t >= classes) {
            return Err(KalmarError::InvalidParameter {
                name: "targets",
                reason: format!("must be below {classes}"),
            });
        }
        let total: f64 = value
            .data()
            .chunks_exact(classes)
            .zip(targets)
            .map(|(row, &t)| -log_softmax(row)[t])
            .sum();
        let loss = Tensor::scalar(total / batch as f64);
        let op = Op::CrossEntropy(logits.index, targets.to_vec());
        Ok(self.record(loss, &[logits], op))
    }

    /// Gradients of `target`, which must hold a single number.
    pub fn backward(&self, target: Var) -> Result<Gradients> {
        let last = self.index(target);
        let value = &self.nodes[last].value;
        if value.numel() != 1 {
            return Err(KalmarError::InvalidParameter {
                name: "target",
                reason: format!("must hold one number, but has shape {:?}", value.shape()),
            });
        }
        let mut grads: Vec<Option<Tensor>> = vec![None; last + 1];
        if self.nodes[last].tracked {
            grads[last] = Some(Tensor::ones(value.shape().to_vec()));
        }
        for index in (0..=last).rev() {
            if let Some(grad) = grads[index].take() {
                self.propagate(index, &grad, &mut grads)?;
                grads[index] = Some(grad);
            }
        }
        Ok(Gradients {
            tape: self.id,
            nodes: grads,
            used_params: self.used_params.clone(),
        })
    }

    /// Adds the contribution of one node to the gradients of its inputs.
    fn propagate(&self, index: usize, grad: &Tensor, grads: &mut [Option<Tensor>]) -> Result<()> {
        let node = &self.nodes[index];
        let value = |i: usize| -> &Tensor { &self.nodes[i].value };
        let mut add = |input: usize, contribution: Result<Tensor>| -> Result<()> {
            let mut contribution = contribution?;
            let shape = value(input).shape();
            if contribution.shape() != shape {
                contribution = contribution.sum_to(shape);
            }
            match &mut grads[input] {
                Some(sum) => sum
                    .data
                    .iter_mut()
                    .zip(&contribution.data)
                    .for_each(|(s, c)| *s += c),
                empty => *empty = Some(contribution),
            }
            Ok(())
        };
        let tracked = |i: usize| self.nodes[i].tracked;

        match &node.op {
            Op::Leaf => {}
            &Op::Add(a, b) => {
                if tracked(a) {
                    add(a, Ok(grad.clone()))?;
                }
                if tracked(b) {
                    add(b, Ok(grad.clone()))?;
                }
            }
            &Op::Sub(a, b) => {
                if tracked(a) {
                    add(a, Ok(grad.clone()))?;
                }
                if tracked(b) {
                    add(b, Ok(grad.scale(-1.0)))?;
                }
            }
            &Op::Mul(a, b) => {
                if tracked(a) {
                    add(a, grad.mul(value(b)))?;
                }
                if tracked(b) {
                    add(b, grad.mul(value(a)))?;
                }
            }
            &Op::Div(a, b) => {
                if tracked(a) {
                    add(a, grad.div(value(b)))?;
                }
                if tracked(b) {
                    let ratio = node.value.div(value(b))?;
                    add(b, grad.zip_with(&ratio, |g, r| -g * r))?;
                }
            }
            Op::Embedding(weight, ids) => {
                let shape = value(*weight).shape();
                let width = shape[1];
                let mut result = Tensor::zeros(shape.to_vec());
                for (&id, row) in ids.iter().zip(grad.data.chunks_exact(width)) {
                    for (dest, g) in result.data[id * width..(id + 1) * width]
                        .iter_mut()
                        .zip(row)
                    {
                        *dest += g;
                    }
                }
                add(*weight, Ok(result))?;
            }
            &Op::Flash(q, k, v, h, causal) => {
                let grads = super::transformer::backward(
                    value(q),
                    value(k),
                    value(v),
                    h,
                    &node.value,
                    grad,
                    causal,
                )?;
                for (i, g) in [q, k, v].into_iter().zip(grads) {
                    if tracked(i) {
                        add(i, Ok(g))?;
                    }
                }
            }
            &Op::BatchMatMul(a, b) => {
                let (da, db) = value(a).batch_matmul_backward(value(b), grad)?;
                if tracked(a) {
                    add(a, Ok(da))?;
                }
                if tracked(b) {
                    add(b, Ok(db))?;
                }
            }
            &Op::MatMul(a, b) => {
                if tracked(a) {
                    add(
                        a,
                        product(grad.as_matrix()?, value(b).as_matrix()?.transposed()),
                    )?;
                }
                if tracked(b) {
                    add(
                        b,
                        product(value(a).as_matrix()?.transposed(), grad.as_matrix()?),
                    )?;
                }
            }
            &Op::MatMulTransposed(a, b) => {
                if tracked(a) {
                    add(a, grad.matmul(value(b)))?;
                }
                if tracked(b) {
                    add(
                        b,
                        product(grad.as_matrix()?.transposed(), value(a).as_matrix()?),
                    )?;
                }
            }
            &Op::Transpose(a) => add(a, grad.transpose())?,
            &Op::Reshape(a) => add(a, grad.reshape(value(a).shape().to_vec()))?,
            &Op::Sum(a) => {
                let shape = value(a).shape().to_vec();
                add(a, Tensor::zeros(shape).add(grad))?;
            }
            &Op::Scale(a, factor) => add(a, Ok(grad.scale(factor)))?,
            &Op::Relu(a) => {
                let masked = grad.zip_with(value(a), |g, x| if x > 0.0 { g } else { 0.0 });
                add(a, masked)?;
            }
            &Op::Sigmoid(a) => add(a, grad.zip_with(&node.value, |g, y| g * y * (1.0 - y)))?,
            &Op::Tanh(a) => add(a, grad.zip_with(&node.value, |g, y| g * (1.0 - y * y)))?,
            &Op::Exp(a) => add(a, grad.mul(&node.value))?,
            &Op::Ln(a) => add(a, grad.div(value(a)))?,
            Op::CrossEntropy(a, targets) => {
                let logits = value(*a);
                let weight = grad.data()[0] / targets.len() as f64;
                let mut data = Vec::with_capacity(logits.numel());
                let rows = logits.data().chunks_exact(logits.shape()[1]);
                for (row, &target) in rows.zip(targets) {
                    let start = data.len();
                    data.extend(log_softmax(row).iter().map(|l| weight * l.exp()));
                    data[start + target] -= weight;
                }
                add(*a, Tensor::from_vec(logits.shape().to_vec(), data))?;
            }
        }
        Ok(())
    }

    fn index(&self, v: Var) -> usize {
        assert_eq!(v.tape, self.id, "variable belongs to another tape");
        v.index
    }

    fn record(&mut self, value: Tensor, inputs: &[Var], op: Op) -> Var {
        let tracked = inputs.iter().any(|v| self.nodes[v.index].tracked);
        self.push(Cow::Owned(value), op, tracked)
    }

    fn push(&mut self, value: Cow<'p, Tensor>, op: Op, tracked: bool) -> Var {
        self.nodes.push(Node { value, op, tracked });
        Var {
            tape: self.id,
            index: self.nodes.len() - 1,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tensor(shape: &[usize], data: &[f64]) -> Tensor {
        Tensor::from_vec(shape.to_vec(), data.to_vec()).unwrap()
    }

    /// Compares every gradient with a central finite difference.
    fn check(inputs: &[Tensor], f: impl Fn(&mut Tape, &[Var]) -> Result<Var>) {
        let run = |inputs: &[Tensor]| {
            let mut tape = Tape::new();
            let vars: Vec<Var> = inputs.iter().map(|t| tape.var(t.clone())).collect();
            let out = f(&mut tape, &vars).unwrap();
            // Weight the elements differently, so that swapped gradients do not cancel out.
            let shape = tape.value(out).shape().to_vec();
            let n = tape.value(out).numel();
            let weights = (0..n).map(|i| 1.0 + 0.3 * i as f64).collect();
            let weights = tape.constant(Tensor::from_vec(shape, weights).unwrap());
            let weighted = tape.mul(out, weights).unwrap();
            let total = tape.sum(weighted);
            let grads = tape.backward(total).unwrap();
            let grads: Vec<Tensor> = vars
                .iter()
                .map(|&v| grads.get(v).unwrap().clone())
                .collect();
            (tape.value(total).data()[0], grads)
        };
        let (_, grads) = run(inputs);
        let step = 1e-6;
        for (i, input) in inputs.iter().enumerate() {
            assert_eq!(grads[i].shape(), input.shape());
            for j in 0..input.numel() {
                let shifted = |delta: f64| {
                    let mut changed = inputs.to_vec();
                    changed[i].data[j] += delta;
                    run(&changed).0
                };
                let numeric = (shifted(step) - shifted(-step)) / (2.0 * step);
                let exact = grads[i].data()[j];
                assert!(
                    (numeric - exact).abs() < 1e-6 * exact.abs().max(1.0),
                    "input {i}, element {j}: {numeric} != {exact}"
                );
            }
        }
    }

    #[test]
    fn gradients_match_finite_differences() {
        let a = tensor(&[2, 3], &[0.5, -1.2, 2.0, 0.3, 1.1, -0.7]);
        let b = tensor(&[2, 3], &[1.5, 0.4, -0.9, 2.2, -1.3, 0.8]);
        let c = tensor(&[3, 2], &[0.2, -0.6, 1.4, 0.9, -1.1, 0.7]);
        let row = tensor(&[3], &[0.7, -1.6, 1.9]);
        let column = tensor(&[2, 1], &[1.3, -0.8]);

        for other in [&b, &row, &column] {
            let pair = [a.clone(), other.clone()];
            check(&pair, |t, v| t.add(v[0], v[1]));
            check(&pair, |t, v| t.sub(v[0], v[1]));
            check(&pair, |t, v| t.mul(v[0], v[1]));
            check(&pair, |t, v| t.div(v[0], v[1]));
            check(&pair, |t, v| t.sub(v[1], v[0]));
        }
        // Both operands are repeated.
        check(&[row.clone(), column.clone()], |t, v| t.div(v[0], v[1]));
        check(&[a.clone(), c], |t, v| t.matmul(v[0], v[1]));
        check(&[a.clone(), b.clone()], |t, v| {
            t.matmul_transposed(v[0], v[1])
        });

        let one = std::slice::from_ref(&a);
        check(one, |t, v| t.transpose(v[0]));
        check(one, |t, v| t.reshape(v[0], vec![6]));
        check(one, |t, v| Ok(t.sum(v[0])));
        check(one, |t, v| t.sum_axis(v[0], 0));
        check(one, |t, v| t.sum_axis(v[0], 1));
        check(one, |t, v| t.mean(v[0]));
        check(one, |t, v| Ok(t.scale(v[0], -2.5)));
        check(one, |t, v| Ok(t.relu(v[0])));
        check(one, |t, v| Ok(t.sigmoid(v[0])));
        check(one, |t, v| Ok(t.tanh(v[0])));
        check(one, |t, v| Ok(t.exp(v[0])));
        check(&[a.map(f64::abs)], |t, v| Ok(t.ln(v[0])));
        check(one, |t, v| t.cross_entropy(v[0], &[2, 0]));
        check(&[a.clone(), b], |t, v| t.mse(v[0], v[1]));
        // The same input on several paths.
        check(one, |t, v| {
            let s = t.sigmoid(v[0]);
            let p = t.mul(s, v[0])?;
            t.add(p, v[0])
        });
    }

    #[test]
    fn values_that_do_not_matter_have_no_gradient() {
        let mut tape = Tape::new();
        let x = tape.constant(Tensor::scalar(2.0));
        let w = tape.var(Tensor::scalar(3.0));
        let unused = tape.var(Tensor::scalar(5.0));
        let y = tape.mul(x, w).unwrap();
        let grads = tape.backward(y).unwrap();
        assert_eq!(grads.get(w).unwrap().data(), [2.0]);
        assert!(grads.get(x).is_none());
        assert!(grads.get(unused).is_none());
    }

    #[test]
    fn invalid_calls_return_errors() {
        let mut tape = Tape::new();
        let x = tape.var(Tensor::ones(vec![2, 3]));
        let flat = tape.var(Tensor::ones(vec![6]));
        assert!(tape.backward(x).is_err());
        assert!(tape.matmul(x, x).is_err());
        assert!(tape.mse(x, flat).is_err());
        assert!(tape.cross_entropy(x, &[0]).is_err());
        assert!(tape.cross_entropy(x, &[0, 3]).is_err());
        assert!(tape.cross_entropy(flat, &[0]).is_err());
    }

    #[test]
    #[should_panic(expected = "another tape")]
    fn variables_of_another_tape_are_rejected() {
        let x = Tape::new().var(Tensor::scalar(1.0));
        let mut other = Tape::new();
        other.var(Tensor::scalar(2.0));
        other.relu(x);
    }
}
