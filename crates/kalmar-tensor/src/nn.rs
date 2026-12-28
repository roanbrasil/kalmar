//! Neural network layers, parameters and optimizers.
//!
//! ```
//! use kalmar_tensor::autograd::Tape;
//! use kalmar_tensor::nn::{Adam, Mlp, Optimizer, Params};
//! use kalmar_tensor::Tensor;
//!
//! // XOR with one hidden layer.
//! let x = Tensor::from_vec(vec![4, 2], vec![0., 0., 0., 1., 1., 0., 1., 1.])?;
//! let y = [0, 1, 1, 0];
//! let mut params = Params::new(42);
//! let model = Mlp::new(&mut params, &[2, 16, 2])?;
//! let mut optimizer = Optimizer::Adam(Adam::new(params.numel(), 0.05));
//!
//! let mut loss = f64::INFINITY;
//! for _ in 0..300 {
//!     let mut tape = Tape::with_params(&params);
//!     let input = tape.constant(x.clone());
//!     let logits = model.forward(&mut tape, input)?;
//!     let error = tape.cross_entropy(logits, &y)?;
//!     loss = tape.value(error).data()[0];
//!     let gradients = tape.backward(error)?;
//!     optimizer.apply(&mut params, &gradients)?;
//! }
//! assert!(loss < 0.01);
//! # Ok::<(), kalmar_core::KalmarError>(())
//! ```

mod checkpoint;
pub use checkpoint::fit;
pub use checkpoint::TrainingState;
use kalmar_core::{KalmarError, Result};

use crate::autograd::{Gradients, Tape, Var};
use crate::Tensor;

/// Handle to a tensor in [`Params`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ParamId(pub(crate) usize);

/// Trainable tensors of a model. Layers keep only the [`ParamId`]s, so two layers can share a
/// weight, and an optimizer updates everything in one place.
#[derive(Debug, Clone, PartialEq)]
pub struct Params {
    tensors: Vec<Tensor>,
    random_state: u64,
}

impl Params {
    /// Empty set. `seed` makes the random initialization reproducible.
    pub fn new(seed: u64) -> Self {
        Self {
            tensors: Vec::new(),
            random_state: seed,
        }
    }

    pub fn add(&mut self, value: Tensor) -> ParamId {
        self.tensors.push(value);
        ParamId(self.tensors.len() - 1)
    }

    /// Adds a tensor with values drawn uniformly from `-bound..bound`.
    pub fn add_uniform(&mut self, shape: Vec<usize>, bound: f64) -> ParamId {
        let mut value = Tensor::zeros(shape);
        for v in &mut value.data {
            *v = bound * (2.0 * self.next_unit() - 1.0);
        }
        self.add(value)
    }

    /// Panics if `id` comes from another set that is larger than this one.
    pub fn get(&self, id: ParamId) -> &Tensor {
        &self.tensors[id.0]
    }

    /// Replaces a tensor by one of the same shape, for example to load trained weights.
    pub fn set(&mut self, id: ParamId, value: Tensor) -> Result<()> {
        let current = &mut self.tensors[id.0];
        if current.shape() != value.shape() {
            return Err(KalmarError::InvalidParameter {
                name: "value",
                reason: format!(
                    "shape {:?} differs from {:?}",
                    value.shape(),
                    current.shape()
                ),
            });
        }
        *current = value;
        Ok(())
    }

    /// Number of tensors.
    pub fn len(&self) -> usize {
        self.tensors.len()
    }

    pub fn is_empty(&self) -> bool {
        self.tensors.is_empty()
    }

    /// Number of trainable values in all tensors.
    pub fn numel(&self) -> usize {
        self.tensors.iter().map(Tensor::numel).sum()
    }

    /// Uniform in `0.0..1.0` (SplitMix64).
    fn next_unit(&mut self) -> f64 {
        self.random_state = self.random_state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.random_state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^= z >> 31;
        (z >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// Logarithm of the softmax. Exact also where the softmax itself rounds to 0.
pub(crate) fn log_softmax(logits: &[f64]) -> Vec<f64> {
    let max = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let log_sum = logits.iter().map(|l| (l - max).exp()).sum::<f64>().ln();
    logits.iter().map(|l| l - max - log_sum).collect()
}

/// Numerically stable softmax over a slice of logits.
pub fn softmax(logits: &[f64]) -> Result<Vec<f64>> {
    if logits.is_empty() {
        return Err(KalmarError::EmptyInput("logits"));
    }
    let max = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let exps: Vec<f64> = logits.iter().map(|&x| (x - max).exp()).collect();
    let sum: f64 = exps.iter().sum();
    Ok(exps.into_iter().map(|e| e / sum).collect())
}

/// Mean Squared Error loss between predictions and targets.
pub fn mse_loss(preds: &[f64], targets: &[f64]) -> Result<f64> {
    if preds.is_empty() {
        return Err(KalmarError::EmptyInput("preds"));
    }
    if preds.len() != targets.len() {
        return Err(KalmarError::LengthMismatch {
            expected: preds.len(),
            got: targets.len(),
        });
    }
    let sum: f64 = preds
        .iter()
        .zip(targets.iter())
        .map(|(p, t)| (p - t).powi(2))
        .sum();
    Ok(sum / preds.len() as f64)
}

/// Layer Normalization (`torch.nn.LayerNorm`) over a 1D slice.
pub fn layer_norm(xs: &[f64], eps: f64) -> Result<Vec<f64>> {
    if xs.is_empty() {
        return Err(KalmarError::EmptyInput("xs"));
    }
    let mean = xs.iter().sum::<f64>() / xs.len() as f64;
    let var = xs.iter().map(|&x| (x - mean).powi(2)).sum::<f64>() / xs.len() as f64;
    let denom = (var + eps).sqrt();
    Ok(xs.iter().map(|&x| (x - mean) / denom).collect())
}

/// Gaussian Error Linear Unit (GELU) approximation used in Transformers.
pub fn gelu(x: f64) -> f64 {
    let c = (2.0 / std::f64::consts::PI).sqrt();
    0.5 * x * (1.0 + (c * (x + 0.044715 * x.powi(3))).tanh())
}

/// Sigmoid Linear Unit (SiLU / Swish): `x * sigmoid(x)`.
pub fn silu(x: f64) -> f64 {
    x / (1.0 + (-x).exp())
}

/// Root Mean Square Normalization (`RMSNorm`), used in LLaMA / Mistral models.
pub fn rms_norm(xs: &[f64], eps: f64) -> Result<Vec<f64>> {
    if xs.is_empty() {
        return Err(KalmarError::EmptyInput("xs"));
    }
    let rms = (xs.iter().map(|&x| x * x).sum::<f64>() / xs.len() as f64 + eps).sqrt();
    Ok(xs.iter().map(|&x| x / rms).collect())
}

/// Scaled dot-product attention: `softmax((Q @ K^T) / sqrt(d_k)) @ V`.
///
/// Expects 2D tensors `q: [seq_q, d_k]`, `k: [seq_k, d_k]`, `v: [seq_k, d_v]`.
pub fn scaled_dot_product_attention(q: &Tensor, k: &Tensor, v: &Tensor) -> Result<Tensor> {
    if q.shape().len() != 2 || k.shape().len() != 2 || v.shape().len() != 2 {
        return Err(KalmarError::InvalidParameter {
            name: "shape",
            reason: "q, k, v must be 2D tensors".into(),
        });
    }
    let (seq_q, d_k) = (q.shape()[0], q.shape()[1]);
    let (seq_k, d_k2) = (k.shape()[0], k.shape()[1]);
    let (seq_k2, d_v) = (v.shape()[0], v.shape()[1]);
    if d_k != d_k2 || seq_k != seq_k2 {
        return Err(KalmarError::LengthMismatch {
            expected: d_k,
            got: d_k2,
        });
    }
    let kt = k.transpose()?;
    let scores = q.matmul(&kt)?;
    let scale = (d_k as f64).sqrt();
    let mut weights = Vec::with_capacity(seq_q * seq_k);
    for r in 0..seq_q {
        let row: Vec<f64> = scores.data()[r * seq_k..(r + 1) * seq_k]
            .iter()
            .map(|&s| s / scale)
            .collect();
        weights.extend(softmax(&row)?);
    }
    let attn = Tensor::from_vec(vec![seq_q, seq_k], weights)?;
    let out = attn.matmul(v)?;
    debug_assert_eq!(out.shape(), &[seq_q, d_v]);
    Ok(out)
}

/// Multi-Head Attention splitting `d_model` across `n_heads` and concatenating head outputs.
pub fn multi_head_attention(q: &Tensor, k: &Tensor, v: &Tensor, n_heads: usize) -> Result<Tensor> {
    if n_heads == 0 {
        return Err(KalmarError::InvalidParameter {
            name: "n_heads",
            reason: "must be >= 1".into(),
        });
    }
    let (seq_q, d_model) = (q.shape()[0], q.shape()[1]);
    let seq_k = k.shape()[0];
    let d_v = v.shape()[1];
    if !d_model.is_multiple_of(n_heads) || !d_v.is_multiple_of(n_heads) {
        return Err(KalmarError::InvalidParameter {
            name: "n_heads",
            reason: "d_model and d_v must be divisible by n_heads".into(),
        });
    }
    let hd_k = d_model / n_heads;
    let hd_v = d_v / n_heads;
    let mut head_outs = Vec::with_capacity(n_heads);

    for h in 0..n_heads {
        let mut qh = Vec::with_capacity(seq_q * hd_k);
        let mut kh = Vec::with_capacity(seq_k * hd_k);
        let mut vh = Vec::with_capacity(seq_k * hd_v);
        for r in 0..seq_q {
            qh.extend_from_slice(&q.data()[r * d_model + h * hd_k..r * d_model + (h + 1) * hd_k]);
        }
        for r in 0..seq_k {
            kh.extend_from_slice(&k.data()[r * d_model + h * hd_k..r * d_model + (h + 1) * hd_k]);
            vh.extend_from_slice(&v.data()[r * d_v + h * hd_v..r * d_v + (h + 1) * hd_v]);
        }
        let out_h = scaled_dot_product_attention(
            &Tensor::from_vec(vec![seq_q, hd_k], qh)?,
            &Tensor::from_vec(vec![seq_k, hd_k], kh)?,
            &Tensor::from_vec(vec![seq_k, hd_v], vh)?,
        )?;
        head_outs.push(out_h);
    }

    let mut concat = Vec::with_capacity(seq_q * d_v);
    for r in 0..seq_q {
        for out_h in &head_outs {
            concat.extend_from_slice(&out_h.data()[r * hd_v..(r + 1) * hd_v]);
        }
    }
    Tensor::from_vec(vec![seq_q, d_v], concat)
}

/// Cross-entropy loss for raw logits and a single target class index.
pub fn cross_entropy(logits: &[f64], target_idx: usize) -> Result<f64> {
    if target_idx >= logits.len() {
        return Err(KalmarError::InvalidParameter {
            name: "target_idx",
            reason: format!("out of bounds for {} classes", logits.len()),
        });
    }
    Ok(-log_softmax(logits)[target_idx])
}

/// Dense affine layer: `y = x @ W^T + b` where `W` has shape `[out_features, in_features]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Linear {
    pub weight: ParamId,
    pub bias: ParamId,
}

impl Linear {
    /// Random layer with the default initialization of PyTorch.
    pub fn new(params: &mut Params, in_features: usize, out_features: usize) -> Result<Self> {
        if in_features == 0 || out_features == 0 {
            return Err(KalmarError::InvalidParameter {
                name: "features",
                reason: "must be >= 1".into(),
            });
        }
        let bound = 1.0 / (in_features as f64).sqrt();
        Ok(Self {
            weight: params.add_uniform(vec![out_features, in_features], bound),
            bias: params.add_uniform(vec![out_features], bound),
        })
    }

    /// Forward pass for a batch `x` of shape `[batch, in_features]`.
    pub fn forward(&self, tape: &mut Tape, x: Var) -> Result<Var> {
        let (weight, bias) = (tape.param(self.weight), tape.param(self.bias));
        let product = tape.matmul_transposed(x, weight)?;
        tape.add(product, bias)
    }
}

/// Stack of [`Linear`] layers with ReLU between them.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Mlp {
    pub layers: Vec<Linear>,
}

impl Mlp {
    /// `sizes` holds the number of inputs, of units in each hidden layer, and of outputs.
    pub fn new(params: &mut Params, sizes: &[usize]) -> Result<Self> {
        if sizes.len() < 2 {
            return Err(KalmarError::InvalidParameter {
                name: "sizes",
                reason: "needs at least the input and output sizes".into(),
            });
        }
        let layers = sizes
            .windows(2)
            .map(|pair| Linear::new(params, pair[0], pair[1]))
            .collect::<Result<_>>()?;
        Ok(Self { layers })
    }

    /// Forward pass for a batch of shape `[batch, inputs]`. The last layer has no activation.
    pub fn forward(&self, tape: &mut Tape, x: Var) -> Result<Var> {
        let mut out = x;
        for (i, layer) in self.layers.iter().enumerate() {
            if i > 0 {
                out = tape.relu(out);
            }
            out = layer.forward(tape, out)?;
        }
        Ok(out)
    }
}

/// Huber loss (smooth L1 loss with transition threshold `delta`).
pub fn huber_loss(preds: &[f64], targets: &[f64], delta: f64) -> Result<f64> {
    if preds.is_empty() {
        return Err(KalmarError::EmptyInput("preds"));
    }
    if preds.len() != targets.len() {
        return Err(KalmarError::LengthMismatch {
            expected: preds.len(),
            got: targets.len(),
        });
    }
    if delta <= 0.0 || !delta.is_finite() {
        return Err(KalmarError::InvalidParameter {
            name: "delta",
            reason: "must be finite and > 0".into(),
        });
    }
    let total: f64 = preds
        .iter()
        .zip(targets)
        .map(|(&p, &t)| {
            let abs = (p - t).abs();
            if abs <= delta {
                0.5 * abs * abs
            } else {
                delta * (abs - 0.5 * delta)
            }
        })
        .sum();
    Ok(total / preds.len() as f64)
}

/// Numerically stable Binary Cross-Entropy with logits (`torch.nn.functional.binary_cross_entropy_with_logits`).
pub fn bce_with_logits_loss(logits: &[f64], targets: &[f64]) -> Result<f64> {
    if logits.is_empty() {
        return Err(KalmarError::EmptyInput("logits"));
    }
    if logits.len() != targets.len() {
        return Err(KalmarError::LengthMismatch {
            expected: logits.len(),
            got: targets.len(),
        });
    }
    let total: f64 = logits
        .iter()
        .zip(targets)
        .map(|(&z, &y)| z.max(0.0) - z * y + (1.0 + (-z.abs()).exp()).ln())
        .sum();
    Ok(total / logits.len() as f64)
}

/// Kullback-Leibler divergence `KL(p || q) = sum(p_i * ln(p_i / q_i))`.
pub fn kl_div_loss(p: &[f64], q: &[f64], eps: f64) -> Result<f64> {
    if p.is_empty() {
        return Err(KalmarError::EmptyInput("p"));
    }
    if p.len() != q.len() {
        return Err(KalmarError::LengthMismatch {
            expected: p.len(),
            got: q.len(),
        });
    }
    Ok(p.iter()
        .zip(q)
        .map(|(&pi, &qi)| {
            let pi_c = pi.max(0.0);
            if pi_c == 0.0 {
                0.0
            } else {
                pi_c * (pi_c / qi.max(eps)).ln()
            }
        })
        .sum())
}

/// Clips a gradient slice in-place so its L2 norm does not exceed `max_norm`.
/// Returns the original L2 norm before clipping.
pub fn clip_grad_norm(grads: &mut [f64], max_norm: f64) -> Result<f64> {
    if max_norm <= 0.0 || !max_norm.is_finite() {
        return Err(KalmarError::InvalidParameter {
            name: "max_norm",
            reason: "must be finite and > 0".into(),
        });
    }
    let norm = grads.iter().map(|&g| g * g).sum::<f64>().sqrt();
    if norm > max_norm {
        let scale = max_norm / norm;
        for g in grads.iter_mut() {
            *g *= scale;
        }
    }
    Ok(norm)
}

/// Cosine annealing learning rate schedule (`torch.optim.lr_scheduler.CosineAnnealingLR`).
pub fn cosine_lr_schedule(base_lr: f64, min_lr: f64, step: usize, total_steps: usize) -> f64 {
    if total_steps == 0 || step >= total_steps {
        return min_lr;
    }
    let progress = step as f64 / total_steps as f64;
    min_lr + 0.5 * (base_lr - min_lr) * (1.0 + (std::f64::consts::PI * progress).cos())
}

/// Linear warmup followed by cosine decay learning rate schedule.
pub fn warmup_cosine_lr_schedule(
    base_lr: f64,
    min_lr: f64,
    step: usize,
    warmup_steps: usize,
    total_steps: usize,
) -> f64 {
    if step < warmup_steps && warmup_steps > 0 {
        return base_lr * (step + 1) as f64 / warmup_steps as f64;
    }
    cosine_lr_schedule(
        base_lr,
        min_lr,
        step.saturating_sub(warmup_steps),
        total_steps.saturating_sub(warmup_steps),
    )
}

/// Stateful SGD optimizer with classical momentum.
#[derive(Debug, Clone)]
pub struct SgdMomentum {
    pub lr: f64,
    pub momentum: f64,
    velocity: Vec<f64>,
}

impl SgdMomentum {
    pub fn new(num_params: usize, lr: f64, momentum: f64) -> Self {
        Self {
            lr,
            momentum,
            velocity: vec![0.0; num_params],
        }
    }

    pub fn step(&mut self, params: &mut [f64], grads: &[f64]) -> Result<()> {
        if params.len() != grads.len() || params.len() != self.velocity.len() {
            return Err(KalmarError::LengthMismatch {
                expected: self.velocity.len(),
                got: grads.len(),
            });
        }
        for i in 0..params.len() {
            self.velocity[i] = self.momentum * self.velocity[i] + grads[i];
            params[i] -= self.lr * self.velocity[i];
        }
        Ok(())
    }
}

/// Stateful RMSprop optimizer.
#[derive(Debug, Clone)]
pub struct RMSprop {
    pub lr: f64,
    pub alpha: f64,
    pub eps: f64,
    sq_avg: Vec<f64>,
}

impl RMSprop {
    pub fn new(num_params: usize, lr: f64) -> Self {
        Self {
            lr,
            alpha: 0.99,
            eps: 1e-8,
            sq_avg: vec![0.0; num_params],
        }
    }

    pub fn step(&mut self, params: &mut [f64], grads: &[f64]) -> Result<()> {
        if params.len() != grads.len() || params.len() != self.sq_avg.len() {
            return Err(KalmarError::LengthMismatch {
                expected: self.sq_avg.len(),
                got: grads.len(),
            });
        }
        for i in 0..params.len() {
            let g = grads[i];
            self.sq_avg[i] = self.alpha * self.sq_avg[i] + (1.0 - self.alpha) * g * g;
            params[i] -= self.lr * g / (self.sq_avg[i].sqrt() + self.eps);
        }
        Ok(())
    }
}

/// Stateful Adagrad optimizer.
#[derive(Debug, Clone)]
pub struct Adagrad {
    pub lr: f64,
    pub eps: f64,
    acc: Vec<f64>,
}

impl Adagrad {
    pub fn new(num_params: usize, lr: f64) -> Self {
        Self {
            lr,
            eps: 1e-10,
            acc: vec![0.0; num_params],
        }
    }

    pub fn step(&mut self, params: &mut [f64], grads: &[f64]) -> Result<()> {
        if params.len() != grads.len() || params.len() != self.acc.len() {
            return Err(KalmarError::LengthMismatch {
                expected: self.acc.len(),
                got: grads.len(),
            });
        }
        for i in 0..params.len() {
            let g = grads[i];
            self.acc[i] += g * g;
            params[i] -= self.lr * g / (self.acc[i].sqrt() + self.eps);
        }
        Ok(())
    }
}

/// In-place SGD parameter update: `params[i] -= lr * grads[i]`.
pub fn sgd_step(params: &mut [f64], grads: &[f64], lr: f64) -> Result<()> {
    if params.len() != grads.len() {
        return Err(KalmarError::LengthMismatch {
            expected: params.len(),
            got: grads.len(),
        });
    }
    for (p, &g) in params.iter_mut().zip(grads.iter()) {
        *p -= lr * g;
    }
    Ok(())
}

/// Stateful Adam / AdamW optimizer with bias correction.
#[derive(Debug, Clone)]
pub struct Adam {
    pub lr: f64,
    pub beta1: f64,
    pub beta2: f64,
    pub eps: f64,
    pub weight_decay: f64,
    m: Vec<f64>,
    v: Vec<f64>,
    t: u64,
}

impl Adam {
    pub fn new(num_params: usize, lr: f64) -> Self {
        Self {
            lr,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            weight_decay: 0.0,
            m: vec![0.0; num_params],
            v: vec![0.0; num_params],
            t: 0,
        }
    }

    pub fn with_weight_decay(mut self, wd: f64) -> Self {
        self.weight_decay = wd;
        self
    }

    pub fn step(&mut self, params: &mut [f64], grads: &[f64]) -> Result<()> {
        if params.len() != grads.len() || params.len() != self.m.len() {
            return Err(KalmarError::LengthMismatch {
                expected: self.m.len(),
                got: grads.len(),
            });
        }
        self.t += 1;
        self.update(0, params, grads);
        Ok(())
    }

    /// Updates the values whose state starts at `offset`.
    fn update(&mut self, offset: usize, params: &mut [f64], grads: &[f64]) {
        let b1t = 1.0 - self.beta1.powf(self.t as f64);
        let b2t = 1.0 - self.beta2.powf(self.t as f64);
        let state = self.m[offset..].iter_mut().zip(&mut self.v[offset..]);
        for ((p, &g), (m, v)) in params.iter_mut().zip(grads).zip(state) {
            *m = self.beta1 * *m + (1.0 - self.beta1) * g;
            *v = self.beta2 * *v + (1.0 - self.beta2) * g * g;
            *p *= 1.0 - self.lr * self.weight_decay;
            *p -= self.lr * (*m / b1t) / ((*v / b2t).sqrt() + self.eps);
        }
    }
}

/// Selectable optimizer enum allowing users to switch between SGD and Adam/AdamW.
#[derive(Debug, Clone)]
pub enum Optimizer {
    Sgd { lr: f64 },
    Adam(Adam),
}

impl Optimizer {
    pub fn step(&mut self, params: &mut [f64], grads: &[f64]) -> Result<()> {
        match self {
            Self::Sgd { lr } => sgd_step(params, grads, *lr),
            Self::Adam(adam) => adam.step(params, grads),
        }
    }

    /// Updates all parameters that have a gradient. Adam must be created for `params.numel()`
    /// values.
    pub fn apply(&mut self, params: &mut Params, gradients: &Gradients) -> Result<()> {
        if let Self::Adam(adam) = self {
            if adam.m.len() != params.numel() {
                return Err(KalmarError::LengthMismatch {
                    expected: adam.m.len(),
                    got: params.numel(),
                });
            }
            adam.t += 1;
        }
        let mut offset = 0;
        for (i, tensor) in params.tensors.iter_mut().enumerate() {
            if let Some(grad) = gradients.param(ParamId(i)) {
                match self {
                    Self::Sgd { lr } => sgd_step(&mut tensor.data, grad.data(), *lr)?,
                    Self::Adam(adam) => adam.update(offset, &mut tensor.data, grad.data()),
                }
            }
            offset += tensor.numel();
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn softmax_sums_to_one() {
        let p = softmax(&[1.0, 2.0, 3.0]).unwrap();
        let sum: f64 = p.iter().sum();
        assert!((sum - 1.0).abs() < 1e-12);
        assert!(p[2] > p[1] && p[1] > p[0]);
    }

    #[test]
    fn cross_entropy_decreases_for_confident_target() {
        let low = cross_entropy(&[5.0, 0.0, 0.0], 0).unwrap();
        let high = cross_entropy(&[0.0, 5.0, 0.0], 0).unwrap();
        assert!(low < high);
    }

    #[test]
    fn cross_entropy_stays_exact_for_very_unlikely_targets() {
        assert!((cross_entropy(&[0.0, 100.0], 0).unwrap() - 100.0).abs() < 1e-12);
    }

    #[test]
    fn sgd_step_moves_against_the_gradient() {
        let mut params = vec![1.0, 2.0];
        sgd_step(&mut params, &[0.5, -1.0], 0.1).unwrap();
        assert!((params[0] - 0.95).abs() < 1e-12);
        assert!((params[1] - 2.1).abs() < 1e-12);
    }

    #[test]
    fn linear_layer_applies_weight_and_bias() {
        let mut params = Params::new(0);
        let layer = Linear::new(&mut params, 2, 2).unwrap();
        let weight = Tensor::from_vec(vec![2, 2], vec![1.0, 2.0, 3.0, 4.0]).unwrap();
        params.set(layer.weight, weight).unwrap();
        let bias = Tensor::from_vec(vec![2], vec![0.5, -0.5]).unwrap();
        params.set(layer.bias, bias).unwrap();
        assert!(params.set(layer.bias, Tensor::ones(vec![3])).is_err());

        let mut tape = Tape::with_params(&params);
        let x = tape.constant(Tensor::ones(vec![1, 2]));
        let y = layer.forward(&mut tape, x).unwrap();
        assert_eq!(tape.value(y).shape(), [1, 2]);
        assert_eq!(tape.value(y).data(), [3.5, 6.5]);
    }

    #[test]
    fn a_shared_layer_accumulates_both_gradients() {
        let mut params = Params::new(1);
        let shared = params.add(Tensor::scalar(3.0));
        let unused = params.add(Tensor::scalar(1.0));
        let mut tape = Tape::with_params(&params);
        let (a, b) = (tape.param(shared), tape.param(shared));
        let square = tape.mul(a, b).unwrap();
        let grads = tape.backward(square).unwrap();
        assert_eq!(grads.param(shared).unwrap().data(), [6.0]);
        assert!(grads.param(unused).is_none());

        let mut optimizer = Optimizer::Sgd { lr: 0.5 };
        optimizer.apply(&mut params, &grads).unwrap();
        assert_eq!(params.get(shared).data(), [0.0]);
        assert_eq!(params.get(unused).data(), [1.0]);
        let mut wrong_size = Optimizer::Adam(Adam::new(1, 0.1));
        assert!(wrong_size.apply(&mut params, &grads).is_err());
    }

    /// Trains a 2-4-3 network with tanh for 50 steps from fixed weights.
    fn train(mut optimizer: Optimizer) -> (Vec<f64>, Tensor) {
        let mut params = Params::new(0);
        let pattern = |n: usize, shape: &[usize]| {
            let len = shape.iter().product();
            let data = (0..len)
                .map(|i| (((i * 37 + n) % 19) as f64 - 9.0) / 20.0)
                .collect();
            Tensor::from_vec(shape.to_vec(), data).unwrap()
        };
        let mut layer = |n: usize, shape: [usize; 2]| Linear {
            weight: params.add(pattern(n, &shape)),
            bias: params.add(pattern(n + 1, &shape[..1])),
        };
        let (hidden, output) = (layer(1, [4, 2]), layer(3, [3, 4]));
        let x = (0..16).map(|i| ((i * 7 % 11) as f64 - 5.0) / 4.0).collect();
        let x = Tensor::from_vec(vec![8, 2], x).unwrap();
        let y: Vec<usize> = (0..8).map(|i| i % 3).collect();

        let mut losses = Vec::new();
        for _ in 0..50 {
            let mut tape = Tape::with_params(&params);
            let input = tape.constant(x.clone());
            let h = hidden.forward(&mut tape, input).unwrap();
            let h = tape.tanh(h);
            let logits = output.forward(&mut tape, h).unwrap();
            let loss = tape.cross_entropy(logits, &y).unwrap();
            losses.push(tape.value(loss).data()[0]);
            let grads = tape.backward(loss).unwrap();
            optimizer.apply(&mut params, &grads).unwrap();
        }
        (losses, params.get(hidden.weight).clone())
    }

    fn assert_close(actual: &[f64], expected: &[f64]) {
        assert_eq!(actual.len(), expected.len());
        for (a, e) in actual.iter().zip(expected) {
            assert!((a - e).abs() < 1e-9, "{actual:?} != {expected:?}");
        }
    }

    #[test]
    fn training_matches_pytorch() {
        // Reference values: PyTorch 2.11 with float64.
        let (losses, weight) = train(Optimizer::Sgd { lr: 0.5 });
        let picked = [losses[0], losses[1], losses[10], losses[49]];
        assert_close(
            &picked,
            &[
                1.1048238086858229,
                1.0601978735078619,
                0.7199727532522479,
                0.23356806564500454,
            ],
        );
        assert_close(
            weight.data(),
            &[
                -0.5820219584564414,
                -1.7500996368854849,
                0.4143054567950368,
                1.7473531448169257,
                0.3660313564820202,
                1.5745192570743747,
                0.2505413475864482,
                1.026871764980176,
            ],
        );

        let adamw = Adam::new(27, 0.05).with_weight_decay(0.01);
        let (losses, weight) = train(Optimizer::Adam(adamw));
        let picked = [losses[0], losses[1], losses[10], losses[49]];
        assert_close(
            &picked,
            &[
                1.1048238086858229,
                1.040451699975232,
                0.6325708914463013,
                0.07424662170847632,
            ],
        );
        assert_close(
            weight.data(),
            &[
                -0.9714566772149763,
                -2.1865056094220408,
                0.4994161455813131,
                2.2963498952751067,
                0.4780520417114762,
                2.1926848777961574,
                0.6550179865894482,
                1.9265910725963504,
            ],
        );
    }

    #[test]
    fn rms_norm_and_attention_shapes_and_values() {
        let rn = rms_norm(&[3.0, 4.0], 0.0).unwrap();
        let mean_sq = rn.iter().map(|v| v * v).sum::<f64>() / rn.len() as f64;
        assert!((mean_sq - 1.0).abs() < 1e-12);

        let q = Tensor::from_vec(vec![2, 2], vec![1.0, 0.0, 0.0, 1.0]).unwrap();
        let k = q.clone();
        let v = Tensor::from_vec(vec![2, 2], vec![1.0, 2.0, 3.0, 4.0]).unwrap();
        let out = scaled_dot_product_attention(&q, &k, &v).unwrap();
        assert_eq!(out.shape(), &[2, 2]);
        assert!(out.data()[0] < out.data()[2]);

        let mha = multi_head_attention(&q, &k, &v, 2).unwrap();
        assert_eq!(mha.shape(), &[2, 2]);
    }

    #[test]
    fn layer_norm_mse_and_modern_activations() {
        let ln = layer_norm(&[1.0, 2.0, 3.0], 1e-5).unwrap();
        let mean: f64 = ln.iter().sum::<f64>() / ln.len() as f64;
        assert!(mean.abs() < 1e-12);
        assert!(mse_loss(&[1.0, 2.0], &[1.0, 4.0]).unwrap() - 2.0 < 1e-12);
        assert!(gelu(1.0) > 0.8);
        assert!(silu(1.0) > 0.7);
    }

    #[test]
    fn extra_losses_and_clip_grad_norm() {
        let hl = huber_loss(&[0.0, 10.0], &[0.0, 0.0], 1.0).unwrap();
        assert!((hl - 4.75).abs() < 1e-12);

        let bce = bce_with_logits_loss(&[10.0, -10.0], &[1.0, 0.0]).unwrap();
        assert!(bce < 1e-3);

        let kl_same = kl_div_loss(&[0.5, 0.5], &[0.5, 0.5], 1e-12).unwrap();
        assert!(kl_same.abs() < 1e-12);

        let mut g = vec![3.0, 4.0];
        let orig = clip_grad_norm(&mut g, 2.5).unwrap();
        assert!((orig - 5.0).abs() < 1e-12);
        let new_norm = (g[0] * g[0] + g[1] * g[1]).sqrt();
        assert!((new_norm - 2.5).abs() < 1e-12);
    }

    #[test]
    fn extra_optimizers_and_warmup_cosine() {
        assert!((warmup_cosine_lr_schedule(0.1, 0.0, 0, 2, 10) - 0.05).abs() < 1e-12);
        assert!((warmup_cosine_lr_schedule(0.1, 0.0, 1, 2, 10) - 0.1).abs() < 1e-12);

        let mut p1 = vec![0.0];
        let mut sgd = SgdMomentum::new(1, 0.1, 0.9);
        let mut p2 = vec![0.0];
        let mut rms = RMSprop::new(1, 0.1);
        let mut p3 = vec![0.0];
        let mut ada = Adagrad::new(1, 0.5);
        for _ in 0..60 {
            let g1 = 2.0 * (p1[0] - 3.0);
            sgd.step(&mut p1, &[g1]).unwrap();
            let g2 = 2.0 * (p2[0] - 3.0);
            rms.step(&mut p2, &[g2]).unwrap();
            let g3 = 2.0 * (p3[0] - 3.0);
            ada.step(&mut p3, &[g3]).unwrap();
        }
        assert!((p1[0] - 3.0).abs() < 0.5);
        assert!((p2[0] - 3.0).abs() < 0.5);
        assert!((p3[0] - 3.0).abs() < 0.5);
    }

    #[test]
    fn adam_and_optimizer_reduce_quadratic_loss() {
        // Minimize f(x) = (x - 3)^2 -> grad = 2(x - 3)
        let mut params = vec![0.0];
        let mut opt = Optimizer::Adam(Adam::new(1, 0.2).with_weight_decay(0.0));
        for _ in 0..80 {
            let g = 2.0 * (params[0] - 3.0);
            opt.step(&mut params, &[g]).unwrap();
        }
        assert!((params[0] - 3.0).abs() < 0.2);
    }
}
