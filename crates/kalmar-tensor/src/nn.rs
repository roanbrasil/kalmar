//! Lightweight neural network primitives: softmax, cross-entropy, `Linear`, and `SGD`.

use kalmar_core::{KalmarError, Result};

use crate::Tensor;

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

/// Cross-entropy loss for raw logits and a single target class index.
pub fn cross_entropy(logits: &[f64], target_idx: usize) -> Result<f64> {
    if target_idx >= logits.len() {
        return Err(KalmarError::InvalidParameter {
            name: "target_idx",
            reason: format!("out of bounds for {} classes", logits.len()),
        });
    }
    let probs = softmax(logits)?;
    Ok(-probs[target_idx].max(1e-15).ln())
}

/// Dense affine layer: `y = x @ W^T + b` where `W` has shape `[out_features, in_features]`.
#[derive(Debug, Clone, PartialEq)]
pub struct Linear {
    pub weight: Tensor,
    pub bias: Vec<f64>,
}

impl Linear {
    pub fn new(weight: Tensor, bias: Vec<f64>) -> Result<Self> {
        if weight.shape().len() != 2 {
            return Err(KalmarError::InvalidParameter {
                name: "weight",
                reason: "must be a 2D tensor [out_features, in_features]".into(),
            });
        }
        let out_features = weight.shape()[0];
        if bias.len() != out_features {
            return Err(KalmarError::LengthMismatch {
                expected: out_features,
                got: bias.len(),
            });
        }
        Ok(Self { weight, bias })
    }

    /// Forward pass for a batch `x` of shape `[batch, in_features]`.
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let wt = self.weight.transpose()?;
        let out = x.matmul(&wt)?;
        let rows = out.shape()[0];
        let cols = out.shape()[1];
        let mut data = out.data().to_vec();
        for r in 0..rows {
            for c in 0..cols {
                data[r * cols + c] += self.bias[c];
            }
        }
        Tensor::from_vec(vec![rows, cols], data)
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
        let b1t = self.beta1.powi(self.t as i32);
        let b2t = self.beta2.powi(self.t as i32);
        for i in 0..params.len() {
            let g = grads[i];
            self.m[i] = self.beta1 * self.m[i] + (1.0 - self.beta1) * g;
            self.v[i] = self.beta2 * self.v[i] + (1.0 - self.beta2) * g * g;
            let m_hat = self.m[i] / (1.0 - b1t);
            let v_hat = self.v[i] / (1.0 - b2t);
            if self.weight_decay > 0.0 {
                params[i] *= 1.0 - self.lr * self.weight_decay;
            }
            params[i] -= self.lr * m_hat / (v_hat.sqrt() + self.eps);
        }
        Ok(())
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
    fn linear_forward_and_sgd_step() {
        let w = Tensor::from_vec(vec![2, 2], vec![1.0, 2.0, 3.0, 4.0]).unwrap();
        let layer = Linear::new(w, vec![0.5, -0.5]).unwrap();
        let x = Tensor::from_vec(vec![1, 2], vec![1.0, 1.0]).unwrap();
        let y = layer.forward(&x).unwrap();
        assert_eq!(y.shape(), &[1, 2]);
        assert_eq!(y.data(), &[3.5, 6.5]);

        let mut params = vec![1.0, 2.0];
        sgd_step(&mut params, &[0.5, -1.0], 0.1).unwrap();
        assert!((params[0] - 0.95).abs() < 1e-12);
        assert!((params[1] - 2.1).abs() < 1e-12);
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
