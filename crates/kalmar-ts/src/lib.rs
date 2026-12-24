//! Time series smoothing, forecasting, and anomaly detection (`statsmodels` / `sktime` basics).

use kalmar_core::{KalmarError, Result};

/// Simple Exponential Smoothing (SES) returning the smoothed series.
pub fn simple_exponential_smoothing(xs: &[f64], alpha: f64) -> Result<Vec<f64>> {
    if xs.is_empty() {
        return Err(KalmarError::EmptyInput("xs"));
    }
    if !(0.0..=1.0).contains(&alpha) {
        return Err(KalmarError::InvalidParameter {
            name: "alpha",
            reason: "must be in 0.0..=1.0".into(),
        });
    }
    let mut out = Vec::with_capacity(xs.len());
    let mut level = xs[0];
    out.push(level);
    for &x in &xs[1..] {
        level = alpha * x + (1.0 - alpha) * level;
        out.push(level);
    }
    Ok(out)
}

/// Holt's linear trend smoothing returning `(level, trend)` forecast for `horizon` steps ahead.
pub fn holt_linear_forecast(xs: &[f64], alpha: f64, beta: f64, horizon: usize) -> Result<Vec<f64>> {
    if xs.len() < 2 {
        return Err(KalmarError::InvalidParameter {
            name: "xs",
            reason: "requires at least 2 observations".into(),
        });
    }
    if !(0.0..=1.0).contains(&alpha) || !(0.0..=1.0).contains(&beta) {
        return Err(KalmarError::InvalidParameter {
            name: "alpha/beta",
            reason: "must be in 0.0..=1.0".into(),
        });
    }
    let mut level = xs[0];
    let mut trend = xs[1] - xs[0];
    for &x in &xs[1..] {
        let prev_level = level;
        level = alpha * x + (1.0 - alpha) * (level + trend);
        trend = beta * (level - prev_level) + (1.0 - beta) * trend;
    }
    Ok((1..=horizon).map(|h| level + h as f64 * trend).collect())
}

/// Flags indices where `|x - mean| / std_dev > threshold`.
pub fn z_score_anomalies(xs: &[f64], threshold: f64) -> Result<Vec<usize>> {
    if xs.len() < 2 {
        return Err(KalmarError::InvalidParameter {
            name: "xs",
            reason: "requires at least 2 observations".into(),
        });
    }
    let mean = xs.iter().sum::<f64>() / xs.len() as f64;
    let var = xs.iter().map(|&x| (x - mean).powi(2)).sum::<f64>() / (xs.len() - 1) as f64;
    let std = var.sqrt();
    if std == 0.0 {
        return Ok(Vec::new());
    }
    Ok(xs
        .iter()
        .enumerate()
        .filter_map(|(i, &x)| (((x - mean).abs() / std) > threshold).then_some(i))
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ses_smooths_step_change() {
        let out = simple_exponential_smoothing(&[0.0, 10.0, 10.0], 0.5).unwrap();
        assert!((out[0] - 0.0).abs() < 1e-12);
        assert!((out[1] - 5.0).abs() < 1e-12);
        assert!((out[2] - 7.5).abs() < 1e-12);
    }

    #[test]
    fn holt_forecasts_linear_series() {
        let f = holt_linear_forecast(&[1.0, 2.0, 3.0, 4.0], 0.8, 0.8, 2).unwrap();
        assert!((f[0] - 5.0).abs() < 0.2);
        assert!((f[1] - 6.0).abs() < 0.3);
    }

    #[test]
    fn z_score_flags_spike() {
        let idxs = z_score_anomalies(&[1.0, 1.0, 1.0, 1.0, 1.0, 100.0], 1.5).unwrap();
        assert_eq!(idxs, vec![5]);
    }
}
