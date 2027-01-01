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

/// First-order difference `xs[i] - xs[i - lag]`.
pub fn diff(xs: &[f64], lag: usize) -> Result<Vec<f64>> {
    if lag == 0 || lag >= xs.len() {
        return Err(KalmarError::InvalidParameter {
            name: "lag",
            reason: "must be in 1..xs.len()".into(),
        });
    }
    Ok((lag..xs.len()).map(|i| xs[i] - xs[i - lag]).collect())
}

/// Builds a lagged feature matrix of shape `[xs.len() - lags, lags]`.
pub fn lag_features(xs: &[f64], lags: usize) -> Result<Vec<Vec<f64>>> {
    if lags == 0 || lags >= xs.len() {
        return Err(KalmarError::InvalidParameter {
            name: "lags",
            reason: "must be in 1..xs.len()".into(),
        });
    }
    Ok((lags..xs.len())
        .map(|i| (1..=lags).map(|l| xs[i - l]).collect())
        .collect())
}

/// Rolling population standard deviation over a sliding window of size `window`.
pub fn rolling_std(xs: &[f64], window: usize) -> Result<Vec<f64>> {
    if window == 0 || window > xs.len() {
        return Err(KalmarError::InvalidParameter {
            name: "window",
            reason: "must be in 1..=xs.len()".into(),
        });
    }
    Ok(xs
        .windows(window)
        .map(|w| {
            let m = w.iter().sum::<f64>() / window as f64;
            let var = w.iter().map(|&v| (v - m).powi(2)).sum::<f64>() / window as f64;
            var.sqrt()
        })
        .collect())
}

/// Flags indices outside `[Q1 - k * IQR, Q3 + k * IQR]`.
pub fn iqr_anomalies(xs: &[f64], k: f64) -> Result<Vec<usize>> {
    if xs.len() < 4 {
        return Err(KalmarError::InvalidParameter {
            name: "xs",
            reason: "requires at least 4 observations".into(),
        });
    }
    let mut sorted = xs.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let q = |p: f64| {
        let pos = p * (sorted.len() - 1) as f64;
        let lo = pos.floor() as usize;
        let hi = pos.ceil() as usize;
        sorted[lo] + (pos - lo as f64) * (sorted[hi] - sorted[lo])
    };
    let q1 = q(0.25);
    let q3 = q(0.75);
    let iqr = q3 - q1;
    let lo = q1 - k * iqr;
    let hi = q3 + k * iqr;
    Ok(xs
        .iter()
        .enumerate()
        .filter_map(|(i, &x)| (x < lo || x > hi).then_some(i))
        .collect())
}

/// Simple moving average over a sliding window of length `window`.
///
/// # Examples
/// ```
/// use kalmar_ts::sma;
/// assert_eq!(sma(&[1.0, 2.0, 3.0, 4.0], 2).unwrap(), vec![1.5, 2.5, 3.5]);
/// ```
pub fn sma(series: &[f64], window: usize) -> Result<Vec<f64>> {
    if window == 0 || window > series.len() {
        return Err(KalmarError::InvalidParameter {
            name: "window",
            reason: "must be in 1..=series.len()".into(),
        });
    }
    let mut out = Vec::with_capacity(series.len() - window + 1);
    for w in series.windows(window) {
        out.push(w.iter().sum::<f64>() / window as f64);
    }
    Ok(out)
}

/// Exponential moving average with smoothing factor `alpha` in `(0, 1]`.
pub fn ema(series: &[f64], alpha: f64) -> Result<Vec<f64>> {
    if series.is_empty() {
        return Err(KalmarError::EmptyInput("series"));
    }
    if !(alpha > 0.0 && alpha <= 1.0) {
        return Err(KalmarError::InvalidParameter {
            name: "alpha",
            reason: "must be in (0, 1]".into(),
        });
    }
    let mut out = Vec::with_capacity(series.len());
    let mut prev = series[0];
    out.push(prev);
    for &x in &series[1..] {
        prev = alpha * x + (1.0 - alpha) * prev;
        out.push(prev);
    }
    Ok(out)
}

/// Percentage change `(x[t] - x[t-1]) / x[t-1]` for each consecutive pair.
pub fn pct_change(series: &[f64]) -> Result<Vec<f64>> {
    if series.len() < 2 {
        return Err(KalmarError::InvalidParameter {
            name: "series",
            reason: "requires at least 2 observations".into(),
        });
    }
    let mut out = Vec::with_capacity(series.len() - 1);
    for w in series.windows(2) {
        if w[0] == 0.0 {
            out.push(f64::NAN);
        } else {
            out.push((w[1] - w[0]) / w[0]);
        }
    }
    Ok(out)
}

/// Computes the seasonal difference `x[t] - x[t - period]` for `t >= period`.
///
/// # Examples
/// ```
/// use kalmar_ts::seasonal_diff;
/// assert_eq!(seasonal_diff(&[10.0, 20.0, 12.0, 25.0], 2).unwrap(), vec![2.0, 5.0]);
/// ```
pub fn seasonal_diff(series: &[f64], period: usize) -> Result<Vec<f64>> {
    if period == 0 || period >= series.len() {
        return Err(KalmarError::InvalidParameter {
            name: "period",
            reason: "must be in 1..series.len()".into(),
        });
    }
    Ok(series[period..]
        .iter()
        .zip(series.iter())
        .map(|(curr, prev)| curr - prev)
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

    #[test]
    fn diff_lags_rolling_std_and_iqr_anomalies() {
        assert_eq!(
            diff(&[1.0, 3.0, 6.0, 10.0], 1).unwrap(),
            vec![2.0, 3.0, 4.0]
        );
        assert_eq!(
            lag_features(&[10.0, 20.0, 30.0, 40.0], 2).unwrap(),
            vec![vec![20.0, 10.0], vec![30.0, 20.0]]
        );
        let rs = rolling_std(&[1.0, 1.0, 3.0, 3.0], 2).unwrap();
        assert!((rs[0] - 0.0).abs() < 1e-12);
        assert!((rs[1] - 1.0).abs() < 1e-12);
        assert_eq!(
            iqr_anomalies(&[1.0, 2.0, 2.0, 3.0, 2.0, 50.0], 1.5).unwrap(),
            vec![5]
        );
    }

    #[test]
    fn sma_ema_and_pct_change() {
        assert_eq!(sma(&[1.0, 2.0, 3.0, 4.0], 2).unwrap(), vec![1.5, 2.5, 3.5]);
        let e = ema(&[10.0, 20.0], 0.5).unwrap();
        assert!((e[0] - 10.0).abs() < 1e-12);
        assert!((e[1] - 15.0).abs() < 1e-12);
        let pct = pct_change(&[10.0, 15.0, 12.0]).unwrap();
        assert!((pct[0] - 0.5).abs() < 1e-12);
        assert!((pct[1] + 0.2).abs() < 1e-12);
    }
}
