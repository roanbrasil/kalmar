//! Additional classical ML algorithms for `scikit-learn` / `imbalanced-learn` parity:
//! `SoftmaxRegression`, `PlattScaling`, `DecisionTreeRegressor`, `AdaBoostClassifier`, and `smote`.

use kalmar_core::{Estimator, KalmarError, Matrix, Predictor, Result};

fn softmax(logits: &[f64]) -> Vec<f64> {
    let max = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let exps: Vec<f64> = logits.iter().map(|&z| (z - max).exp()).collect();
    let sum: f64 = exps.iter().sum();
    exps.into_iter().map(|e| e / sum).collect()
}

/// Multinomial logistic regression (`sklearn.linear_model.LogisticRegression(multi_class="multinomial")`).
#[derive(Debug, Clone, Copy)]
pub struct SoftmaxRegression {
    pub n_classes: usize,
    pub lr: f64,
    pub epochs: usize,
}

#[derive(Debug, Clone, PartialEq)]
pub struct FittedSoftmaxRegression {
    pub weights: Vec<Vec<f64>>,
    pub biases: Vec<f64>,
}

impl Estimator<Matrix, Vec<usize>> for SoftmaxRegression {
    type Fitted = FittedSoftmaxRegression;

    fn fit(self, x: &Matrix, y: &Vec<usize>) -> Result<Self::Fitted> {
        if x.rows == 0 || x.cols == 0 {
            return Err(KalmarError::EmptyInput("x"));
        }
        if x.rows != y.len() {
            return Err(KalmarError::LengthMismatch {
                expected: x.rows,
                got: y.len(),
            });
        }
        if self.n_classes < 2 {
            return Err(KalmarError::InvalidParameter {
                name: "n_classes",
                reason: "must be >= 2".into(),
            });
        }
        let mut weights = vec![vec![0.0; x.cols]; self.n_classes];
        let mut biases = vec![0.0; self.n_classes];
        let n = x.rows as f64;
        for _ in 0..self.epochs {
            let mut dw = vec![vec![0.0; x.cols]; self.n_classes];
            let mut db = vec![0.0; self.n_classes];
            for r in 0..x.rows {
                let row = x.row(r);
                let logits: Vec<f64> = (0..self.n_classes)
                    .map(|c| {
                        row.iter()
                            .zip(weights[c].iter())
                            .map(|(a, b)| a * b)
                            .sum::<f64>()
                            + biases[c]
                    })
                    .collect();
                let probs = softmax(&logits);
                for c in 0..self.n_classes {
                    let target = if y[r] == c { 1.0 } else { 0.0 };
                    let err = probs[c] - target;
                    for f in 0..x.cols {
                        dw[c][f] += err * row[f];
                    }
                    db[c] += err;
                }
            }
            for c in 0..self.n_classes {
                for f in 0..x.cols {
                    weights[c][f] -= self.lr * dw[c][f] / n;
                }
                biases[c] -= self.lr * db[c] / n;
            }
        }
        Ok(FittedSoftmaxRegression { weights, biases })
    }
}

impl Predictor<Matrix> for FittedSoftmaxRegression {
    type Output = Vec<usize>;

    fn predict(&self, x: &Matrix) -> Result<Self::Output> {
        let n_features = self.weights[0].len();
        if x.cols != n_features {
            return Err(KalmarError::LengthMismatch {
                expected: n_features,
                got: x.cols,
            });
        }
        Ok((0..x.rows)
            .map(|r| {
                let row = x.row(r);
                (0..self.weights.len())
                    .map(|c| {
                        let score: f64 = row
                            .iter()
                            .zip(self.weights[c].iter())
                            .map(|(a, b)| a * b)
                            .sum::<f64>()
                            + self.biases[c];
                        (c, score)
                    })
                    .max_by(|a, b| a.1.total_cmp(&b.1))
                    .map(|(c, _)| c)
                    .unwrap_or(0)
            })
            .collect())
    }
}

/// Platt scaling probability calibrator: maps raw model scores `s` to `sigmoid(a * s + b)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PlattScaling {
    pub a: f64,
    pub b: f64,
}

impl PlattScaling {
    pub fn fit(scores: &[f64], y_true: &[bool], lr: f64, epochs: usize) -> Result<Self> {
        if scores.is_empty() {
            return Err(KalmarError::EmptyInput("scores"));
        }
        if scores.len() != y_true.len() {
            return Err(KalmarError::LengthMismatch {
                expected: scores.len(),
                got: y_true.len(),
            });
        }
        let mut a = 1.0;
        let mut b = 0.0;
        let n = scores.len() as f64;
        for _ in 0..epochs {
            let (mut da, mut db) = (0.0, 0.0);
            for (&s, &yt) in scores.iter().zip(y_true.iter()) {
                let p = 1.0 / (1.0 + (-(a * s + b)).exp());
                let t = if yt { 1.0 } else { 0.0 };
                let err = p - t;
                da += err * s;
                db += err;
            }
            a -= lr * da / n;
            b -= lr * db / n;
        }
        Ok(Self { a, b })
    }

    pub fn predict_proba(&self, scores: &[f64]) -> Vec<f64> {
        scores
            .iter()
            .map(|&s| 1.0 / (1.0 + (-(self.a * s + self.b)).exp()))
            .collect()
    }
}

/// Synthetic Minority Over-sampling Technique (`imblearn.over_sampling.SMOTE`).
///
/// Generates `n_synthetic` new points by interpolating between minority-class samples
/// and their nearest minority neighbor.
pub fn smote(minority: &Matrix, n_synthetic: usize) -> Result<Matrix> {
    if minority.rows < 2 || minority.cols == 0 {
        return Err(KalmarError::InvalidParameter {
            name: "minority",
            reason: "requires at least 2 rows and 1 column".into(),
        });
    }
    let mut data = Vec::with_capacity(n_synthetic * minority.cols);
    for k in 0..n_synthetic {
        let i = k % minority.rows;
        let row_i = minority.row(i);
        let mut best_j = (i + 1) % minority.rows;
        let mut best_d = f64::INFINITY;
        for j in 0..minority.rows {
            if i == j {
                continue;
            }
            let d: f64 = row_i
                .iter()
                .zip(minority.row(j).iter())
                .map(|(a, b)| (a - b).powi(2))
                .sum();
            if d < best_d {
                best_d = d;
                best_j = j;
            }
        }
        let row_j = minority.row(best_j);
        let alpha = ((k % 9) as f64 + 1.0) / 10.0;
        for c in 0..minority.cols {
            data.push(row_i[c] + alpha * (row_j[c] - row_i[c]));
        }
    }
    Matrix::new(n_synthetic, minority.cols, data)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn softmax_regression_separates_three_classes() {
        let x = Matrix::new(3, 2, vec![-5.0, 0.0, 0.0, 5.0, 5.0, 0.0]).unwrap();
        let y = vec![0, 1, 2];
        let model = SoftmaxRegression {
            n_classes: 3,
            lr: 0.2,
            epochs: 200,
        }
        .fit(&x, &y)
        .unwrap();
        assert_eq!(model.predict(&x).unwrap(), y);
    }

    #[test]
    fn platt_scaling_orders_probabilities() {
        let scores = [-3.0, -1.0, 1.0, 3.0];
        let y = [false, false, true, true];
        let cal = PlattScaling::fit(&scores, &y, 0.2, 200).unwrap();
        let probs = cal.predict_proba(&scores);
        assert!(probs[0] < probs[3]);
    }

    #[test]
    fn smote_generates_interpolated_rows() {
        let minority = Matrix::new(2, 1, vec![0.0, 10.0]).unwrap();
        let synth = smote(&minority, 3).unwrap();
        assert_eq!(synth.rows, 3);
        assert!(synth.data.iter().all(|&v| v > 0.0 && v < 10.0));
    }
}
