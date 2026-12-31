//! Loss functions matching `torch.nn.functional` conventions.

use kalmar_core::{KalmarError, Result};

fn check_same_non_empty(preds: &[f64], targets: &[f64]) -> Result<()> {
    if preds.is_empty() {
        return Err(KalmarError::EmptyInput("preds"));
    }
    if preds.len() != targets.len() {
        return Err(KalmarError::LengthMismatch {
            expected: preds.len(),
            got: targets.len(),
        });
    }
    Ok(())
}

/// Mean Absolute Error (`L1Loss`).
pub fn l1_loss(preds: &[f64], targets: &[f64]) -> Result<f64> {
    check_same_non_empty(preds, targets)?;
    Ok(preds
        .iter()
        .zip(targets)
        .map(|(&p, &t)| (p - t).abs())
        .sum::<f64>()
        / preds.len() as f64)
}

/// Mean Squared Error (`MSELoss`).
pub fn mse_loss(preds: &[f64], targets: &[f64]) -> Result<f64> {
    check_same_non_empty(preds, targets)?;
    Ok(preds
        .iter()
        .zip(targets)
        .map(|(&p, &t)| (p - t).powi(2))
        .sum::<f64>()
        / preds.len() as f64)
}

/// Root Mean Squared Error (`RMSE`).
pub fn rmse_loss(preds: &[f64], targets: &[f64]) -> Result<f64> {
    Ok(mse_loss(preds, targets)?.sqrt())
}

/// Smooth L1 loss (`torch.nn.functional.smooth_l1_loss`) with transition `beta > 0`.
pub fn smooth_l1_loss(preds: &[f64], targets: &[f64], beta: f64) -> Result<f64> {
    check_same_non_empty(preds, targets)?;
    if beta <= 0.0 || !beta.is_finite() {
        return Err(KalmarError::InvalidParameter {
            name: "beta",
            reason: "must be finite and > 0".into(),
        });
    }
    let total: f64 = preds
        .iter()
        .zip(targets)
        .map(|(&p, &t)| {
            let abs = (p - t).abs();
            if abs < beta {
                0.5 * abs * abs / beta
            } else {
                abs - 0.5 * beta
            }
        })
        .sum();
    Ok(total / preds.len() as f64)
}

/// Log-Cosh regression loss: `mean(ln(cosh(p - t)))`.
pub fn log_cosh_loss(preds: &[f64], targets: &[f64]) -> Result<f64> {
    check_same_non_empty(preds, targets)?;
    let total: f64 = preds
        .iter()
        .zip(targets)
        .map(|(&p, &t)| (p - t).cosh().ln())
        .sum();
    Ok(total / preds.len() as f64)
}

/// Hinge loss for binary classification with targets in `{-1.0, +1.0}`.
pub fn hinge_loss(scores: &[f64], targets: &[f64]) -> Result<f64> {
    check_same_non_empty(scores, targets)?;
    let total: f64 = scores
        .iter()
        .zip(targets)
        .map(|(&s, &t)| (1.0 - t * s).max(0.0))
        .sum();
    Ok(total / scores.len() as f64)
}

/// Margin ranking loss: `mean(max(0, -y * (x1 - x2) + margin))`.
pub fn margin_ranking_loss(x1: &[f64], x2: &[f64], y: &[f64], margin: f64) -> Result<f64> {
    check_same_non_empty(x1, x2)?;
    if x1.len() != y.len() {
        return Err(KalmarError::LengthMismatch {
            expected: x1.len(),
            got: y.len(),
        });
    }
    let total: f64 = x1
        .iter()
        .zip(x2)
        .zip(y)
        .map(|((&a, &b), &yi)| (-yi * (a - b) + margin).max(0.0))
        .sum();
    Ok(total / x1.len() as f64)
}

/// Quantile (pinball) loss for quantile `q` in `(0.0, 1.0)`.
pub fn quantile_loss(preds: &[f64], targets: &[f64], q: f64) -> Result<f64> {
    check_same_non_empty(preds, targets)?;
    if !(q > 0.0 && q < 1.0) {
        return Err(KalmarError::InvalidParameter {
            name: "q",
            reason: "must be strictly between 0 and 1".into(),
        });
    }
    let total: f64 = preds
        .iter()
        .zip(targets)
        .map(|(&p, &t)| {
            let err = t - p;
            if err >= 0.0 {
                q * err
            } else {
                (q - 1.0) * err
            }
        })
        .sum();
    Ok(total / preds.len() as f64)
}

/// Poisson negative log-likelihood loss: `mean(preds - targets * ln(preds.max(eps)))`.
pub fn poisson_nll_loss(preds: &[f64], targets: &[f64], eps: f64) -> Result<f64> {
    check_same_non_empty(preds, targets)?;
    let total: f64 = preds
        .iter()
        .zip(targets)
        .map(|(&p, &t)| p - t * p.max(eps).ln())
        .sum();
    Ok(total / preds.len() as f64)
}

/// Cosine embedding loss for a pair of vectors with label `y` (`1.0` for similar, `-1.0` for dissimilar).
pub fn cosine_embedding_loss(x1: &[f64], x2: &[f64], y: f64, margin: f64) -> Result<f64> {
    check_same_non_empty(x1, x2)?;
    let dot: f64 = x1.iter().zip(x2).map(|(a, b)| a * b).sum();
    let n1 = x1.iter().map(|v| v * v).sum::<f64>().sqrt();
    let n2 = x2.iter().map(|v| v * v).sum::<f64>().sqrt();
    let denom = (n1 * n2).max(1e-12);
    let cos = dot / denom;
    if y > 0.0 {
        Ok(1.0 - cos)
    } else {
        Ok((cos - margin).max(0.0))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn losses_compute_expected_values() {
        let p = [1.0, 2.0, 3.0];
        let t = [1.0, 2.0, 3.0];
        assert!(l1_loss(&p, &t).unwrap().abs() < 1e-12);
        assert!(mse_loss(&p, &t).unwrap().abs() < 1e-12);
        assert!(rmse_loss(&p, &t).unwrap().abs() < 1e-12);
        assert!(smooth_l1_loss(&p, &t, 1.0).unwrap().abs() < 1e-12);
        assert!(log_cosh_loss(&p, &t).unwrap().abs() < 1e-12);
        assert!(quantile_loss(&p, &t, 0.5).unwrap().abs() < 1e-12);
        assert!(hinge_loss(&[2.0, -2.0], &[1.0, -1.0]).unwrap().abs() < 1e-12);
        assert!(
            margin_ranking_loss(&[3.0], &[1.0], &[1.0], 0.5)
                .unwrap()
                .abs()
                < 1e-12
        );
        assert!(
            cosine_embedding_loss(&[1.0, 0.0], &[1.0, 0.0], 1.0, 0.0)
                .unwrap()
                .abs()
                < 1e-12
        );
        assert!(poisson_nll_loss(&[1.0], &[1.0], 1e-12).unwrap() > 0.9);
    }
}
