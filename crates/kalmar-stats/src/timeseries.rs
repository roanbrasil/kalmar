//! Exponential smoothing and classical seasonal decomposition.

use kalmar_core::{KalmarError, Result};

/// Simple exponential smoothing: `s[0] = xs[0]`, `s[t] = alpha * xs[t] + (1 - alpha) * s[t - 1]`.
pub fn exponential_smoothing(xs: &[f64], alpha: f64) -> Result<Vec<f64>> {
    let Some(&first) = xs.first() else {
        return Err(KalmarError::EmptyInput("xs"));
    };
    if !(alpha > 0.0 && alpha <= 1.0) {
        return Err(KalmarError::InvalidParameter {
            name: "alpha",
            reason: "must be in (0, 1]".into(),
        });
    }
    let mut level = first;
    Ok(xs
        .iter()
        .map(|&x| {
            level += alpha * (x - level);
            level
        })
        .collect())
}

/// Additive components with `trend + seasonal + residual = observed`.
///
/// The centered average has no value for the first and last `period / 2` points, so `trend` and
/// `residual` are NaN there.
#[derive(Debug, Clone, PartialEq)]
pub struct SeasonalDecomposition {
    pub trend: Vec<f64>,
    pub seasonal: Vec<f64>,
    pub residual: Vec<f64>,
}

/// Classical additive decomposition with a centered moving average. Needs two full periods.
pub fn seasonal_decompose(xs: &[f64], period: usize) -> Result<SeasonalDecomposition> {
    if period < 2 || xs.len() / period < 2 {
        return Err(KalmarError::InvalidParameter {
            name: "period",
            reason: "must be at least 2, with at least two full periods of data".into(),
        });
    }
    let half = period / 2;
    let mut trend = vec![f64::NAN; xs.len()];
    for t in half..xs.len() - half {
        let window = &xs[t - half..=t + half];
        let mut sum: f64 = window.iter().sum();
        if period.is_multiple_of(2) {
            // An even period spans period + 1 points, with half weight at both ends.
            sum -= 0.5 * (window[0] + window[period]);
        }
        trend[t] = sum / period as f64;
    }

    let (mut sums, mut counts) = (vec![0.0; period], vec![0usize; period]);
    for (t, (x, tr)) in xs.iter().zip(&trend).enumerate() {
        if !tr.is_nan() {
            sums[t % period] += x - tr;
            counts[t % period] += 1;
        }
    }
    let mut pattern: Vec<f64> = sums
        .iter()
        .zip(&counts)
        .map(|(s, &c)| s / c as f64)
        .collect();
    let center = pattern.iter().sum::<f64>() / period as f64;
    pattern.iter_mut().for_each(|p| *p -= center);

    let seasonal: Vec<f64> = (0..xs.len()).map(|t| pattern[t % period]).collect();
    let residual = xs
        .iter()
        .zip(&trend)
        .zip(&seasonal)
        .map(|((x, t), s)| x - t - s)
        .collect();
    Ok(SeasonalDecomposition {
        trend,
        seasonal,
        residual,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn smoothing_follows_the_recurrence() {
        assert_eq!(
            exponential_smoothing(&[2.0, 4.0, 8.0], 0.5).unwrap(),
            [2.0, 3.0, 5.5]
        );
        assert!(exponential_smoothing(&[1.0], 0.0).is_err());
        assert!(exponential_smoothing(&[], 0.5).is_err());
    }

    #[test]
    fn decomposition_recovers_a_known_trend_and_pattern() {
        for pattern in [vec![3.0, -1.0, -2.0], vec![2.0, -1.0, 1.0, -2.0]] {
            let period = pattern.len();
            let xs: Vec<f64> = (0..5 * period)
                .map(|t| 10.0 + 0.5 * t as f64 + pattern[t % period])
                .collect();
            let d = seasonal_decompose(&xs, period).unwrap();
            for t in 0..xs.len() {
                assert!((d.seasonal[t] - pattern[t % period]).abs() < 1e-9);
                let inside = t >= period / 2 && t < xs.len() - period / 2;
                assert_eq!(d.trend[t].is_nan(), !inside);
                if inside {
                    assert!((d.trend[t] - (10.0 + 0.5 * t as f64)).abs() < 1e-9);
                    assert!(d.residual[t].abs() < 1e-9);
                }
            }
        }
        assert!(seasonal_decompose(&[1.0; 5], 3).is_err());
    }
}
