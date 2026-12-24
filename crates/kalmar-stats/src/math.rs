//! Core math, distance, robust statistics, and hypothesis testing helpers.

use kalmar_core::{KalmarError, Result};

use crate::{mean, variance};

fn check_same_non_empty(a: &[f64], b: &[f64]) -> Result<()> {
    if a.is_empty() {
        return Err(KalmarError::EmptyInput("a"));
    }
    if a.len() != b.len() {
        return Err(KalmarError::LengthMismatch {
            expected: a.len(),
            got: b.len(),
        });
    }
    Ok(())
}

/// Vector dot product.
pub fn dot(a: &[f64], b: &[f64]) -> Result<f64> {
    check_same_non_empty(a, b)?;
    Ok(a.iter().zip(b.iter()).map(|(x, y)| x * y).sum())
}

/// Euclidean (L2) norm of a vector.
pub fn l2_norm(v: &[f64]) -> Result<f64> {
    if v.is_empty() {
        return Err(KalmarError::EmptyInput("v"));
    }
    Ok(v.iter().map(|x| x * x).sum::<f64>().sqrt())
}

/// Cosine similarity in `[-1.0, 1.0]`.
pub fn cosine_similarity(a: &[f64], b: &[f64]) -> Result<f64> {
    let d = dot(a, b)?;
    let na = l2_norm(a)?;
    let nb = l2_norm(b)?;
    let denom = na * nb;
    Ok(if denom == 0.0 { 0.0 } else { d / denom })
}

/// Euclidean distance between two vectors.
pub fn euclidean_distance(a: &[f64], b: &[f64]) -> Result<f64> {
    check_same_non_empty(a, b)?;
    Ok(a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).powi(2))
        .sum::<f64>()
        .sqrt())
}

/// Numerically stable `log(sum(exp(xs)))`.
pub fn log_sum_exp(xs: &[f64]) -> Result<f64> {
    if xs.is_empty() {
        return Err(KalmarError::EmptyInput("xs"));
    }
    let max = xs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let sum: f64 = xs.iter().map(|&x| (x - max).exp()).sum();
    Ok(max + sum.ln())
}

/// Linearly interpolated quantile for `q` in `[0.0, 1.0]`.
pub fn quantile(xs: &[f64], q: f64) -> Result<f64> {
    if xs.is_empty() {
        return Err(KalmarError::EmptyInput("xs"));
    }
    if !(0.0..=1.0).contains(&q) {
        return Err(KalmarError::InvalidParameter {
            name: "q",
            reason: "must be in 0.0..=1.0".into(),
        });
    }
    let mut sorted = xs.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let pos = q * (sorted.len() - 1) as f64;
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    let frac = pos - lo as f64;
    Ok(sorted[lo] + frac * (sorted[hi] - sorted[lo]))
}

/// Median (50th percentile).
pub fn median(xs: &[f64]) -> Result<f64> {
    quantile(xs, 0.5)
}

/// Interquartile range (`Q3 - Q1`).
pub fn iqr(xs: &[f64]) -> Result<f64> {
    Ok(quantile(xs, 0.75)? - quantile(xs, 0.25)?)
}

/// Sample z-scores `(x - mean) / std_dev`.
pub fn z_scores(xs: &[f64]) -> Result<Vec<f64>> {
    let m = mean(xs)?;
    let s = variance(xs)?.sqrt();
    if s == 0.0 {
        return Ok(vec![0.0; xs.len()]);
    }
    Ok(xs.iter().map(|&x| (x - m) / s).collect())
}

/// 1D Wasserstein distance (Earth Mover's Distance) between equal-length sample vectors.
pub fn wasserstein_1d(a: &[f64], b: &[f64]) -> Result<f64> {
    check_same_non_empty(a, b)?;
    let mut sa = a.to_vec();
    let mut sb = b.to_vec();
    sa.sort_by(|x, y| x.total_cmp(y));
    sb.sort_by(|x, y| x.total_cmp(y));
    let sum: f64 = sa.iter().zip(sb.iter()).map(|(x, y)| (x - y).abs()).sum();
    Ok(sum / sa.len() as f64)
}

/// Welch's two-sample t-test statistic `(mean(a) - mean(b)) / sqrt(var(a)/n_a + var(b)/n_b)`.
pub fn welch_t_stat(a: &[f64], b: &[f64]) -> Result<f64> {
    let ma = mean(a)?;
    let mb = mean(b)?;
    let va = variance(a)?;
    let vb = variance(b)?;
    let denom = (va / a.len() as f64 + vb / b.len() as f64).sqrt();
    Ok(if denom == 0.0 { 0.0 } else { (ma - mb) / denom })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vector_math_basics() {
        let a = [1.0, 2.0, 3.0];
        let b = [2.0, 4.0, 6.0];
        assert!((dot(&a, &b).unwrap() - 28.0).abs() < 1e-12);
        assert!((cosine_similarity(&a, &b).unwrap() - 1.0).abs() < 1e-12);
        assert!((euclidean_distance(&[0.0, 0.0], &[3.0, 4.0]).unwrap() - 5.0).abs() < 1e-12);
    }

    #[test]
    fn robust_stats_and_welch() {
        let xs = [1.0, 2.0, 3.0, 4.0, 5.0];
        assert!((median(&xs).unwrap() - 3.0).abs() < 1e-12);
        assert!((iqr(&xs).unwrap() - 2.0).abs() < 1e-12);
        assert!(log_sum_exp(&[0.0, 0.0]).unwrap() > 0.69);
        assert!(welch_t_stat(&[10.0, 11.0, 12.0], &[1.0, 2.0, 3.0]).unwrap() > 5.0);
    }
}
