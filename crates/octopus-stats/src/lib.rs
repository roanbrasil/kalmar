//! Descriptive statistics, correlation, and distribution drift detection.

use octopus_core::{OctopusError, Result};

/// Arithmetic mean.
pub fn mean(xs: &[f64]) -> Result<f64> {
    if xs.is_empty() {
        return Err(OctopusError::EmptyInput("xs"));
    }
    Ok(xs.iter().sum::<f64>() / xs.len() as f64)
}

/// Sample variance (Bessel's correction, `n - 1`).
pub fn variance(xs: &[f64]) -> Result<f64> {
    if xs.len() < 2 {
        return Err(OctopusError::InvalidParameter {
            name: "xs",
            reason: "at least 2 values required for sample variance".into(),
        });
    }
    let m = mean(xs)?;
    let sum: f64 = xs.iter().map(|x| (x - m).powi(2)).sum();
    Ok(sum / (xs.len() - 1) as f64)
}

/// Sample standard deviation.
pub fn std_dev(xs: &[f64]) -> Result<f64> {
    Ok(variance(xs)?.sqrt())
}

/// Pearson correlation coefficient in `[-1.0, 1.0]`.
pub fn pearson(x: &[f64], y: &[f64]) -> Result<f64> {
    if x.is_empty() {
        return Err(OctopusError::EmptyInput("x"));
    }
    if x.len() != y.len() {
        return Err(OctopusError::LengthMismatch {
            expected: x.len(),
            got: y.len(),
        });
    }
    let mx = mean(x)?;
    let my = mean(y)?;
    let mut num = 0.0;
    let mut dx2 = 0.0;
    let mut dy2 = 0.0;
    for (&xi, &yi) in x.iter().zip(y.iter()) {
        let dx = xi - mx;
        let dy = yi - my;
        num += dx * dy;
        dx2 += dx * dx;
        dy2 += dy * dy;
    }
    let denom = (dx2 * dy2).sqrt();
    Ok(if denom == 0.0 { 0.0 } else { num / denom })
}

/// Population Stability Index (PSI) between two discrete probability distributions.
///
/// Common rule of thumb:
/// - `< 0.1`: no significant drift
/// - `0.1..0.2`: moderate drift
/// - `>= 0.2`: significant drift
pub fn psi(expected: &[f64], actual: &[f64]) -> Result<f64> {
    if expected.is_empty() {
        return Err(OctopusError::EmptyInput("expected"));
    }
    if expected.len() != actual.len() {
        return Err(OctopusError::LengthMismatch {
            expected: expected.len(),
            got: actual.len(),
        });
    }
    let eps = 1e-12;
    let score = expected
        .iter()
        .zip(actual.iter())
        .map(|(&e, &a)| {
            let e = e.max(eps);
            let a = a.max(eps);
            (a - e) * (a / e).ln()
        })
        .sum();
    Ok(score)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn descriptive_and_correlation() {
        let x = [1.0, 2.0, 3.0, 4.0];
        let y = [2.0, 4.0, 6.0, 8.0];
        assert!((mean(&x).unwrap() - 2.5).abs() < 1e-12);
        assert!((pearson(&x, &y).unwrap() - 1.0).abs() < 1e-12);
    }

    #[test]
    fn psi_identical_is_zero() {
        let dist = [0.2, 0.5, 0.3];
        assert!(psi(&dist, &dist).unwrap().abs() < 1e-12);
    }

    #[test]
    fn psi_detects_shift() {
        let expected = [0.5, 0.3, 0.2];
        let actual = [0.1, 0.2, 0.7];
        assert!(psi(&expected, &actual).unwrap() > 0.2);
    }
}
