//! Causal inference (`ATE`, `TLearner` CATE) and `ConformalClassifier`.

use kalmar_core::{Estimator, KalmarError, Matrix, Predictor, Result};

use crate::conformal::conformal_quantile;
use crate::{FittedLinearRegression, LinearRegression};

/// Estimates the Average Treatment Effect (ATE) as `mean(y | treated) - mean(y | control)`.
pub fn average_treatment_effect(y: &[f64], treated: &[bool]) -> Result<f64> {
    if y.is_empty() {
        return Err(KalmarError::EmptyInput("y"));
    }
    if y.len() != treated.len() {
        return Err(KalmarError::LengthMismatch {
            expected: y.len(),
            got: treated.len(),
        });
    }
    let (mut t_sum, mut t_cnt, mut c_sum, mut c_cnt) = (0.0, 0usize, 0.0, 0usize);
    for (&yi, &tr) in y.iter().zip(treated.iter()) {
        if tr {
            t_sum += yi;
            t_cnt += 1;
        } else {
            c_sum += yi;
            c_cnt += 1;
        }
    }
    if t_cnt == 0 || c_cnt == 0 {
        return Err(KalmarError::InvalidParameter {
            name: "treated",
            reason: "requires at least one treated and one control sample".into(),
        });
    }
    Ok(t_sum / t_cnt as f64 - c_sum / c_cnt as f64)
}

/// T-Learner meta-learner estimating Conditional Average Treatment Effect `CATE(x) = mu1(x) - mu0(x)`.
#[derive(Debug, Clone)]
pub struct TLearner {
    pub mu1: FittedLinearRegression,
    pub mu0: FittedLinearRegression,
}

impl TLearner {
    pub fn fit(x: &Matrix, y: &[f64], treated: &[bool], lr: f64, epochs: usize) -> Result<Self> {
        if x.rows != y.len() || x.rows != treated.len() {
            return Err(KalmarError::LengthMismatch {
                expected: x.rows,
                got: y.len(),
            });
        }
        let (mut x1, mut y1, mut x0, mut y0) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for r in 0..x.rows {
            if treated[r] {
                x1.extend_from_slice(x.row(r));
                y1.push(y[r]);
            } else {
                x0.extend_from_slice(x.row(r));
                y0.push(y[r]);
            }
        }
        if y1.is_empty() || y0.is_empty() {
            return Err(KalmarError::InvalidParameter {
                name: "treated",
                reason: "requires at least one treated and one control sample".into(),
            });
        }
        let m1 = Matrix::new(y1.len(), x.cols, x1)?;
        let m0 = Matrix::new(y0.len(), x.cols, x0)?;
        let mu1 = LinearRegression { lr, epochs }.fit(&m1, &y1)?;
        let mu0 = LinearRegression { lr, epochs }.fit(&m0, &y0)?;
        Ok(Self { mu1, mu0 })
    }

    pub fn predict_cate(&self, x: &Matrix) -> Result<Vec<f64>> {
        let p1 = self.mu1.predict(x)?;
        let p0 = self.mu0.predict(x)?;
        Ok(p1.into_iter().zip(p0).map(|(a, b)| a - b).collect())
    }
}

/// Split Conformal Classifier producing finite-sample prediction sets with coverage `>= 1 - alpha`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ConformalClassifier {
    pub alpha: f64,
    pub quantile: f64,
}

impl ConformalClassifier {
    /// Calibrates from probability rows `probs_cal` and true class indices `y_cal`.
    pub fn calibrate(probs_cal: &[Vec<f64>], y_cal: &[usize], alpha: f64) -> Result<Self> {
        if probs_cal.is_empty() {
            return Err(KalmarError::EmptyInput("probs_cal"));
        }
        if probs_cal.len() != y_cal.len() {
            return Err(KalmarError::LengthMismatch {
                expected: probs_cal.len(),
                got: y_cal.len(),
            });
        }
        if !(alpha > 0.0 && alpha < 1.0) {
            return Err(KalmarError::InvalidParameter {
                name: "alpha",
                reason: "must be strictly between 0 and 1".into(),
            });
        }
        if probs_cal.iter().zip(y_cal).any(|(p, &y)| y >= p.len()) {
            return Err(KalmarError::InvalidParameter {
                name: "y_cal",
                reason: "class index out of range for its probability row".into(),
            });
        }
        let mut scores: Vec<f64> = probs_cal
            .iter()
            .zip(y_cal.iter())
            .map(|(p, &y)| 1.0 - p[y])
            .collect();
        scores.sort_by(|a, b| a.total_cmp(b));
        Ok(Self {
            alpha,
            quantile: conformal_quantile(&scores, alpha),
        })
    }

    /// Returns the prediction set (indices of plausible classes) for a single probability vector.
    pub fn predict_set(&self, probs: &[f64]) -> Vec<usize> {
        probs
            .iter()
            .enumerate()
            .filter_map(|(cls, &p)| (1.0 - p <= self.quantile).then_some(cls))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ate_and_t_learner_estimate_positive_effect() {
        let x = Matrix::new(4, 1, vec![1.0, 2.0, 1.0, 2.0]).unwrap();
        let y = vec![12.0, 14.0, 2.0, 4.0];
        let treated = vec![true, true, false, false];
        let ate = average_treatment_effect(&y, &treated).unwrap();
        assert!((ate - 10.0).abs() < 1e-12);

        let tl = TLearner::fit(&x, &y, &treated, 0.05, 1000).unwrap();
        let cate = tl
            .predict_cate(&Matrix::new(1, 1, vec![1.5]).unwrap())
            .unwrap();
        assert!((cate[0] - 10.0).abs() < 0.5);
    }

    #[test]
    fn conformal_classifier_includes_true_label() {
        let probs = vec![vec![0.9, 0.1], vec![0.2, 0.8], vec![0.85, 0.15]];
        let y = vec![0, 1, 0];
        let cc = ConformalClassifier::calibrate(&probs, &y, 0.2).unwrap();
        assert!(cc.predict_set(&[0.9, 0.1]).contains(&0));
    }

    #[test]
    fn conformal_classifier_handles_small_sets_and_bad_labels() {
        let probs = vec![vec![0.9, 0.1], vec![0.2, 0.8]];
        let c = ConformalClassifier::calibrate(&probs, &[0, 1], 0.1).unwrap();
        assert_eq!(c.predict_set(&[0.99, 0.01]), vec![0, 1]);
        assert!(ConformalClassifier::calibrate(&probs, &[0, 2], 0.1).is_err());
    }
}
