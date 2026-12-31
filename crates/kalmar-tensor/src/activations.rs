//! Activation functions and scalar derivatives matching `torch.nn.functional`.

/// ReLU: `max(0, x)`.
pub fn relu(x: f64) -> f64 {
    x.max(0.0)
}

/// Derivative of ReLU.
pub fn relu_grad(x: f64) -> f64 {
    if x > 0.0 {
        1.0
    } else {
        0.0
    }
}

/// ReLU6: `clamp(x, 0, 6)`.
pub fn relu6(x: f64) -> f64 {
    x.clamp(0.0, 6.0)
}

/// LeakyReLU: `x` if `x >= 0`, else `negative_slope * x`.
pub fn leaky_relu(x: f64, negative_slope: f64) -> f64 {
    if x >= 0.0 {
        x
    } else {
        negative_slope * x
    }
}

/// ELU: `x` if `x > 0`, else `alpha * (exp(x) - 1)`.
pub fn elu(x: f64, alpha: f64) -> f64 {
    if x > 0.0 {
        x
    } else {
        alpha * x.exp_m1()
    }
}

/// CELU: `max(0, x) + min(0, alpha * (exp(x / alpha) - 1))`.
pub fn celu(x: f64, alpha: f64) -> f64 {
    x.max(0.0) + (alpha * (x / alpha).exp_m1()).min(0.0)
}

/// SELU (Self-Normalizing ELU) using the standard Klambauer et al. constants.
pub fn selu(x: f64) -> f64 {
    const ALPHA: f64 = 1.673_263_242_354_377_2;
    const SCALE: f64 = 1.050_700_987_355_480_5;
    SCALE * elu(x, ALPHA)
}

/// Softplus: `ln(1 + exp(x))` computed in a numerically stable way.
pub fn softplus(x: f64) -> f64 {
    if x > 20.0 {
        x
    } else {
        x.exp().ln_1p()
    }
}

/// Softsign: `x / (1 + |x|)`.
pub fn softsign(x: f64) -> f64 {
    x / (1.0 + x.abs())
}

/// Sigmoid: `1 / (1 + exp(-x))`.
pub fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

/// Derivative of sigmoid.
pub fn sigmoid_grad(x: f64) -> f64 {
    let s = sigmoid(x);
    s * (1.0 - s)
}

/// Log-sigmoid: `ln(sigmoid(x))` computed stably.
pub fn log_sigmoid(x: f64) -> f64 {
    -softplus(-x)
}

/// Derivative of `tanh`.
pub fn tanh_grad(x: f64) -> f64 {
    let t = x.tanh();
    1.0 - t * t
}

/// Hard sigmoid: `clamp((x + 3) / 6, 0, 1)`.
pub fn hard_sigmoid(x: f64) -> f64 {
    ((x + 3.0) / 6.0).clamp(0.0, 1.0)
}

/// Hard swish: `x * hard_sigmoid(x)`.
pub fn hard_swish(x: f64) -> f64 {
    x * hard_sigmoid(x)
}

/// Mish: `x * tanh(softplus(x))`.
pub fn mish(x: f64) -> f64 {
    x * softplus(x).tanh()
}

/// Tanhshrink: `x - tanh(x)`.
pub fn tanhshrink(x: f64) -> f64 {
    x - x.tanh()
}

/// Thresholded ReLU: `x` if `x > theta`, else `0.0`.
pub fn thresholded_relu(x: f64, theta: f64) -> f64 {
    if x > theta {
        x
    } else {
        0.0
    }
}

/// Swish / SiLU with scaling factor `beta`: `x * sigmoid(beta * x)`.
pub fn swish_beta(x: f64, beta: f64) -> f64 {
    x * sigmoid(beta * x)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn activation_values_and_derivatives() {
        assert_eq!(relu(-2.0), 0.0);
        assert_eq!(relu(3.0), 3.0);
        assert_eq!(relu_grad(-1.0), 0.0);
        assert_eq!(relu_grad(1.0), 1.0);
        assert_eq!(relu6(10.0), 6.0);
        assert!((leaky_relu(-2.0, 0.1) + 0.2).abs() < 1e-12);
        assert!(elu(0.0, 1.0).abs() < 1e-12);
        assert!(celu(0.0, 1.0).abs() < 1e-12);
        assert!(selu(0.0).abs() < 1e-12);
        assert!((softplus(0.0) - std::f64::consts::LN_2).abs() < 1e-12);
        assert!((softsign(1.0) - 0.5).abs() < 1e-12);
        assert!((sigmoid_grad(0.0) - 0.25).abs() < 1e-12);
        assert!((tanh_grad(0.0) - 1.0).abs() < 1e-12);
        assert!((hard_sigmoid(0.0) - 0.5).abs() < 1e-12);
        assert!((hard_swish(3.0) - 3.0).abs() < 1e-12);
        assert!(mish(0.0).abs() < 1e-12);
        assert!(tanhshrink(0.0).abs() < 1e-12);
        assert!((log_sigmoid(0.0) + std::f64::consts::LN_2).abs() < 1e-12);
        assert_eq!(thresholded_relu(0.5, 1.0), 0.0);
        assert_eq!(thresholded_relu(1.5, 1.0), 1.5);
        assert!((swish_beta(0.0, 2.0)).abs() < 1e-12);
    }
}
