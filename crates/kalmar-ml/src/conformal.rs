//! Split Conformal Prediction for distribution-free uncertainty quantification.
//!
//! Given calibration residuals `|y_i - y_hat_i|`, computes the finite-sample quantile `q`
//! so that new predictions receive guaranteed intervals `[y_hat - q, y_hat + q]` with
//! coverage at least `1 - alpha` under exchangeability.

use kalmar_core::{KalmarError, Result};

/// Finite-sample conformal quantile of ascending `scores`: the `ceil((n + 1)(1 - alpha))`-th
/// smallest score, or infinity when that rank exceeds `n`. With too few calibration samples no
/// finite threshold can guarantee coverage `1 - alpha`.
pub(crate) fn conformal_quantile(scores: &[f64], alpha: f64) -> f64 {
    let rank = ((scores.len() + 1) as f64 * (1.0 - alpha) - 1e-9).ceil() as usize;
    scores
        .get(rank.max(1) - 1)
        .copied()
        .unwrap_or(f64::INFINITY)
}

/// Calibrated split conformal regressor.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ConformalRegressor {
    pub alpha: f64,
    pub quantile: f64,
}

impl ConformalRegressor {
    /// Calibrates from observed targets `y_cal` and point predictions `y_pred_cal`.
    pub fn calibrate(y_cal: &[f64], y_pred_cal: &[f64], alpha: f64) -> Result<Self> {
        if y_cal.is_empty() {
            return Err(KalmarError::EmptyInput("y_cal"));
        }
        if y_cal.len() != y_pred_cal.len() {
            return Err(KalmarError::LengthMismatch {
                expected: y_cal.len(),
                got: y_pred_cal.len(),
            });
        }
        if !(alpha > 0.0 && alpha < 1.0) {
            return Err(KalmarError::InvalidParameter {
                name: "alpha",
                reason: "must be strictly between 0 and 1".into(),
            });
        }
        let mut scores: Vec<f64> = y_cal
            .iter()
            .zip(y_pred_cal.iter())
            .map(|(y, yp)| (y - yp).abs())
            .collect();
        scores.sort_by(|a, b| a.total_cmp(b));

        Ok(Self {
            alpha,
            quantile: conformal_quantile(&scores, alpha),
        })
    }

    /// Returns `(lower, upper)` prediction intervals for each point prediction.
    pub fn predict_intervals(&self, y_pred: &[f64]) -> Vec<(f64, f64)> {
        y_pred
            .iter()
            .map(|&p| (p - self.quantile, p + self.quantile))
            .collect()
    }

    /// Empirical coverage fraction on a test set.
    pub fn coverage(&self, y_true: &[f64], y_pred: &[f64]) -> Result<f64> {
        if y_true.is_empty() {
            return Err(KalmarError::EmptyInput("y_true"));
        }
        if y_true.len() != y_pred.len() {
            return Err(KalmarError::LengthMismatch {
                expected: y_true.len(),
                got: y_pred.len(),
            });
        }
        let covered = y_true
            .iter()
            .zip(y_pred.iter())
            .filter(|(&y, &p)| (y - p).abs() <= self.quantile)
            .count();
        Ok(covered as f64 / y_true.len() as f64)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn conformal_intervals_achieve_target_coverage() {
        let y_cal = [1.0, 2.1, 2.9, 4.2, 5.0, 6.1, 6.8, 8.2, 9.0, 10.1];
        let p_cal = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0];
        let cp = ConformalRegressor::calibrate(&y_cal, &p_cal, 0.2).unwrap();
        let intervals = cp.predict_intervals(&[5.0]);
        assert!(intervals[0].0 < 5.0 && intervals[0].1 > 5.0);
        assert!(cp.coverage(&y_cal, &p_cal).unwrap() >= 0.8);
    }

    #[test]
    fn small_calibration_sets_give_unbounded_intervals() {
        // Rank ceil(5 * 0.9) = 5 exceeds n = 4, so no finite interval has 90% coverage.
        let y = [1.0, 2.0, 3.0, 4.0];
        let small = ConformalRegressor::calibrate(&y, &[0.0; 4], 0.1).unwrap();
        assert_eq!(small.quantile, f64::INFINITY);

        // Rank ceil(10 * 0.9) = 9 is exactly the largest of nine scores.
        let y: Vec<f64> = (1..=9).map(f64::from).collect();
        let exact = ConformalRegressor::calibrate(&y, &[0.0; 9], 0.1).unwrap();
        assert_eq!(exact.quantile, 9.0);
    }
}
