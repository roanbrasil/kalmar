//! Common probability distributions and information-theoretic helpers.

use std::f64::consts::{PI, SQRT_2};

/// Standard normal probability density function `phi(x)`.
pub fn standard_normal_pdf(x: f64) -> f64 {
    (-0.5 * x * x).exp() / (2.0 * PI).sqrt()
}

/// Normal probability density function `N(mean, std^2)`.
pub fn normal_pdf(x: f64, mean: f64, std: f64) -> f64 {
    standard_normal_pdf((x - mean) / std) / std
}

/// Error function approximation (Abramowitz & Stegun 7.1.26, max error ~1.5e-7).
pub fn erf_approx(x: f64) -> f64 {
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let ax = x.abs();
    let t = 1.0 / (1.0 + 0.327_591_1 * ax);
    let y = 1.0
        - (((((1.061_405_429 * t - 1.453_152_027) * t) + 1.421_413_741) * t - 0.284_496_736) * t
            + 0.254_829_592)
            * t
            * (-ax * ax).exp();
    sign * y
}

/// Normal cumulative distribution function `Phi((x - mean) / std)`.
pub fn normal_cdf(x: f64, mean: f64, std: f64) -> f64 {
    0.5 * (1.0 + erf_approx((x - mean) / (std * SQRT_2)))
}

/// Exponential probability density function with rate `lambda > 0`.
pub fn exponential_pdf(x: f64, lambda: f64) -> f64 {
    if x < 0.0 {
        0.0
    } else {
        lambda * (-lambda * x).exp()
    }
}

/// Exponential cumulative distribution function with rate `lambda > 0`.
pub fn exponential_cdf(x: f64, lambda: f64) -> f64 {
    if x < 0.0 {
        0.0
    } else {
        1.0 - (-lambda * x).exp()
    }
}

/// Uniform probability density function on `[a, b]`.
pub fn uniform_pdf(x: f64, a: f64, b: f64) -> f64 {
    if x >= a && x <= b && b > a {
        1.0 / (b - a)
    } else {
        0.0
    }
}

/// Uniform cumulative distribution function on `[a, b]`.
pub fn uniform_cdf(x: f64, a: f64, b: f64) -> f64 {
    if x < a {
        0.0
    } else if x > b {
        1.0
    } else {
        (x - a) / (b - a)
    }
}

/// Bernoulli probability mass function for `k in {false, true}`.
pub fn bernoulli_pmf(k: bool, p: f64) -> f64 {
    if k {
        p
    } else {
        1.0 - p
    }
}

/// Shannon entropy (natural log) of a discrete probability vector.
pub fn entropy(probs: &[f64]) -> f64 {
    -probs
        .iter()
        .filter(|&&p| p > 0.0)
        .map(|&p| p * p.ln())
        .sum::<f64>()
}

/// Cross-entropy (natural log) `H(p, q) = -sum(p_i * ln(q_i))`.
pub fn cross_entropy(p: &[f64], q: &[f64], eps: f64) -> f64 {
    -p.iter()
        .zip(q)
        .filter(|(&pi, _)| pi > 0.0)
        .map(|(&pi, &qi)| pi * qi.max(eps).ln())
        .sum::<f64>()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn distributions_and_entropy() {
        assert!((standard_normal_pdf(0.0) - 0.398_942_280_4).abs() < 1e-6);
        assert!((normal_pdf(0.0, 0.0, 1.0) - standard_normal_pdf(0.0)).abs() < 1e-12);
        assert!((normal_cdf(0.0, 0.0, 1.0) - 0.5).abs() < 1e-6);
        assert!((exponential_pdf(0.0, 2.0) - 2.0).abs() < 1e-12);
        assert!((exponential_cdf(0.0, 2.0)).abs() < 1e-12);
        assert!((uniform_pdf(0.5, 0.0, 2.0) - 0.5).abs() < 1e-12);
        assert!((uniform_cdf(1.0, 0.0, 2.0) - 0.5).abs() < 1e-12);
        assert!((bernoulli_pmf(true, 0.7) - 0.7).abs() < 1e-12);
        assert!((entropy(&[0.5, 0.5]) - std::f64::consts::LN_2).abs() < 1e-12);
        assert!(
            (cross_entropy(&[0.5, 0.5], &[0.5, 0.5], 1e-12) - std::f64::consts::LN_2).abs() < 1e-12
        );
    }
}
