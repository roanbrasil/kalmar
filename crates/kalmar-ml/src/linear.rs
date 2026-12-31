//! Regularized linear models & SVM: `Lasso`, `ElasticNet`, and `LinearSVM`.

use kalmar_core::{Estimator, KalmarError, Matrix, Predictor, Result};

fn soft_threshold(x: f64, lambda: f64) -> f64 {
    if x > lambda {
        x - lambda
    } else if x < -lambda {
        x + lambda
    } else if x.is_nan() {
        x
    } else {
        0.0
    }
}

/// L1-regularized linear regression (`sklearn.linear_model.Lasso`) via proximal gradient descent.
#[derive(Debug, Clone, Copy)]
pub struct Lasso {
    pub alpha: f64,
    pub lr: f64,
    pub epochs: usize,
}

impl Default for Lasso {
    fn default() -> Self {
        Self {
            alpha: 0.1,
            lr: 0.01,
            epochs: 1000,
        }
    }
}

/// ElasticNet regression (`sklearn.linear_model.ElasticNet`) combining L1 and L2 penalties.
#[derive(Debug, Clone, Copy)]
pub struct ElasticNet {
    pub alpha: f64,
    pub l1_ratio: f64,
    pub lr: f64,
    pub epochs: usize,
}

impl Default for ElasticNet {
    fn default() -> Self {
        Self {
            alpha: 0.1,
            l1_ratio: 0.5,
            lr: 0.01,
            epochs: 1000,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct FittedLinear {
    pub weights: Vec<f64>,
    pub bias: f64,
}

/// Minimizes `||y - Xw - b||^2 / (2n) + l1 * ||w||_1 + l2 / 2 * ||w||^2`, the objective
/// scikit-learn uses, so `alpha` has the same meaning. A learning rate that is too high for the
/// scale of the features makes the fit diverge, which is an error.
fn fit_elastic(
    x: &Matrix,
    y: &[f64],
    l1: f64,
    l2: f64,
    lr: f64,
    epochs: usize,
) -> Result<FittedLinear> {
    if x.rows == 0 || x.cols == 0 {
        return Err(KalmarError::EmptyInput("x"));
    }
    if x.rows != y.len() {
        return Err(KalmarError::LengthMismatch {
            expected: x.rows,
            got: y.len(),
        });
    }
    let mut weights = vec![0.0; x.cols];
    let mut bias = 0.0;
    let n = x.rows as f64;
    for _ in 0..epochs {
        let mut dw = vec![0.0; x.cols];
        let mut db = 0.0;
        for r in 0..x.rows {
            let row = x.row(r);
            let pred: f64 = row
                .iter()
                .zip(weights.iter())
                .map(|(a, b)| a * b)
                .sum::<f64>()
                + bias;
            let err = pred - y[r];
            for c in 0..x.cols {
                dw[c] += err * row[c];
            }
            db += err;
        }
        for c in 0..x.cols {
            let grad = dw[c] / n + l2 * weights[c];
            weights[c] = soft_threshold(weights[c] - lr * grad, lr * l1);
        }
        bias -= lr * db / n;
    }
    let model = FittedLinear { weights, bias };
    let objective = |m: &FittedLinear| -> Result<f64> {
        let residuals: f64 = m
            .predict(x)?
            .iter()
            .zip(y)
            .map(|(p, t)| (p - t).powi(2))
            .sum();
        let penalty: f64 = m
            .weights
            .iter()
            .map(|w| l1 * w.abs() + l2 / 2.0 * w * w)
            .sum();
        Ok(residuals / (2.0 * n) + penalty)
    };
    // A fit that converges never ends above the all-zero model it started from.
    let start = objective(&FittedLinear {
        weights: vec![0.0; x.cols],
        bias: 0.0,
    })?;
    let end = objective(&model)?;
    if !end.is_finite() || end > start * (1.0 + 1e-9) + 1e-12 {
        return Err(KalmarError::InvalidParameter {
            name: "lr",
            reason: "the fit diverged; scale the features or use a lower learning rate".into(),
        });
    }
    Ok(model)
}

impl Estimator<Matrix, Vec<f64>> for Lasso {
    type Fitted = FittedLinear;

    fn fit(self, x: &Matrix, y: &Vec<f64>) -> Result<Self::Fitted> {
        fit_elastic(x, y, self.alpha, 0.0, self.lr, self.epochs)
    }
}

impl Estimator<Matrix, Vec<f64>> for ElasticNet {
    type Fitted = FittedLinear;

    fn fit(self, x: &Matrix, y: &Vec<f64>) -> Result<Self::Fitted> {
        let l1 = self.alpha * self.l1_ratio;
        let l2 = self.alpha * (1.0 - self.l1_ratio);
        fit_elastic(x, y, l1, l2, self.lr, self.epochs)
    }
}

impl Predictor<Matrix> for FittedLinear {
    type Output = Vec<f64>;

    fn predict(&self, x: &Matrix) -> Result<Self::Output> {
        if x.cols != self.weights.len() {
            return Err(KalmarError::LengthMismatch {
                expected: self.weights.len(),
                got: x.cols,
            });
        }
        Ok((0..x.rows)
            .map(|r| {
                x.row(r)
                    .iter()
                    .zip(self.weights.iter())
                    .map(|(a, b)| a * b)
                    .sum::<f64>()
                    + self.bias
            })
            .collect())
    }
}

/// Binary Linear SVM (`sklearn.svm.LinearSVC`) trained via hinge-loss subgradient descent.
#[derive(Debug, Clone, Copy)]
pub struct LinearSVM {
    pub c: f64,
    pub lr: f64,
    pub epochs: usize,
}

impl Default for LinearSVM {
    fn default() -> Self {
        Self {
            c: 1.0,
            lr: 0.01,
            epochs: 500,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct FittedLinearSVM {
    pub weights: Vec<f64>,
    pub bias: f64,
}

impl Estimator<Matrix, Vec<bool>> for LinearSVM {
    type Fitted = FittedLinearSVM;

    fn fit(self, x: &Matrix, y: &Vec<bool>) -> Result<Self::Fitted> {
        if x.rows == 0 || x.cols == 0 {
            return Err(KalmarError::EmptyInput("x"));
        }
        if x.rows != y.len() {
            return Err(KalmarError::LengthMismatch {
                expected: x.rows,
                got: y.len(),
            });
        }
        let mut weights = vec![0.0; x.cols];
        let mut bias = 0.0;
        // `||w||^2 / 2 + C * sum(hinge)`, divided by `C * n` for per-sample updates.
        let lambda = 1.0 / (self.c.max(1e-12) * x.rows as f64);
        for _ in 0..self.epochs {
            for r in 0..x.rows {
                let row = x.row(r);
                let yi = if y[r] { 1.0 } else { -1.0 };
                let score: f64 = row
                    .iter()
                    .zip(weights.iter())
                    .map(|(a, b)| a * b)
                    .sum::<f64>()
                    + bias;
                if yi * score < 1.0 {
                    for c in 0..x.cols {
                        weights[c] -= self.lr * (lambda * weights[c] - yi * row[c]);
                    }
                    bias += self.lr * yi;
                } else {
                    for c in 0..x.cols {
                        weights[c] -= self.lr * (lambda * weights[c]);
                    }
                }
            }
        }
        Ok(FittedLinearSVM { weights, bias })
    }
}

impl Predictor<Matrix> for FittedLinearSVM {
    type Output = Vec<bool>;

    fn predict(&self, x: &Matrix) -> Result<Self::Output> {
        if x.cols != self.weights.len() {
            return Err(KalmarError::LengthMismatch {
                expected: self.weights.len(),
                got: x.cols,
            });
        }
        Ok((0..x.rows)
            .map(|r| {
                let score: f64 = x
                    .row(r)
                    .iter()
                    .zip(self.weights.iter())
                    .map(|(a, b)| a * b)
                    .sum::<f64>()
                    + self.bias;
                score >= 0.0
            })
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lasso_and_elastic_net_fit_line() {
        let x = Matrix::new(4, 1, vec![1.0, 2.0, 3.0, 4.0]).unwrap();
        let y = vec![2.0, 4.0, 6.0, 8.0];
        let lasso = Lasso {
            alpha: 0.01,
            lr: 0.05,
            epochs: 1500,
        }
        .fit(&x, &y)
        .unwrap();
        let en = ElasticNet {
            alpha: 0.01,
            l1_ratio: 0.5,
            lr: 0.05,
            epochs: 1500,
        }
        .fit(&x, &y)
        .unwrap();
        assert!(
            (lasso
                .predict(&Matrix::new(1, 1, vec![5.0]).unwrap())
                .unwrap()[0]
                - 10.0)
                .abs()
                < 0.3
        );
        assert!(
            (en.predict(&Matrix::new(1, 1, vec![5.0]).unwrap()).unwrap()[0] - 10.0).abs() < 0.3
        );
    }

    #[test]
    fn linear_svm_separates_binary_data() {
        let x = Matrix::new(4, 1, vec![-3.0, -1.0, 1.0, 3.0]).unwrap();
        let y = vec![false, false, true, true];
        let svm = LinearSVM::default().fit(&x, &y).unwrap();
        assert_eq!(svm.predict(&x).unwrap(), y);
    }

    #[test]
    fn penalties_match_the_scikit_learn_objective() {
        // One centered feature with mean(x^2) = 1 and y = 2x, so the solutions are closed-form.
        let x = Matrix::new(2, 1, vec![-1.0, 1.0]).unwrap();
        let y = vec![-2.0, 2.0];
        let lasso = Lasso {
            alpha: 0.5,
            lr: 0.1,
            epochs: 2000,
        }
        .fit(&x, &y)
        .unwrap();
        assert!((lasso.weights[0] - 1.5).abs() < 1e-6);
        let en = ElasticNet {
            alpha: 1.0,
            l1_ratio: 0.5,
            lr: 0.1,
            epochs: 2000,
        }
        .fit(&x, &y)
        .unwrap();
        assert!((en.weights[0] - 1.0).abs() < 1e-6);
    }

    #[test]
    fn svm_regularization_does_not_grow_with_the_sample_count() {
        // For x = +-1 the objective w^2 / 2 + C * n * max(0, 1 - w) has its minimum at w = 1
        // when C * n >= 1. Here C * n = 2.
        let n = 200;
        let data: Vec<f64> = (0..n)
            .map(|i| if i % 2 == 0 { 1.0 } else { -1.0 })
            .collect();
        let y: Vec<bool> = data.iter().map(|&v| v > 0.0).collect();
        let x = Matrix::new(n, 1, data).unwrap();
        let svm = LinearSVM {
            c: 0.01,
            ..LinearSVM::default()
        }
        .fit(&x, &y)
        .unwrap();
        assert!((svm.weights[0] - 1.0).abs() < 0.05, "{:?}", svm.weights);
    }

    #[test]
    fn a_fit_that_diverges_is_an_error() {
        let x = Matrix::new(5, 1, vec![10.0, 20.0, 30.0, 40.0, 50.0]).unwrap();
        let y: Vec<f64> = x.data.iter().map(|v| 2.0 * v + 1.0).collect();
        // Few epochs leave huge but finite weights; many end in NaN.
        for epochs in [5, 1000] {
            let lasso = Lasso {
                epochs,
                ..Lasso::default()
            };
            assert!(lasso.fit(&x, &y).is_err(), "{epochs}");
            let net = ElasticNet {
                epochs,
                ..ElasticNet::default()
            };
            assert!(net.fit(&x, &y).is_err(), "{epochs}");
        }
        // With a suitable rate, the result is the one of scikit-learn.
        let lasso = Lasso {
            lr: 1e-3,
            epochs: 100_000,
            ..Lasso::default()
        }
        .fit(&x, &y)
        .unwrap();
        assert!((lasso.weights[0] - 1.9995).abs() < 1e-6);
        assert!((lasso.bias - 1.015).abs() < 1e-4);
        assert!(soft_threshold(f64::NAN, 0.1).is_nan());
    }
}
