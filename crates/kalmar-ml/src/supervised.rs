//! Supervised classical ML algorithms inspired by `scikit-learn`.

use std::collections::HashMap;

use kalmar_core::{Estimator, KalmarError, Matrix, Predictor, Result};

fn sq_dist(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(x, y)| (x - y).powi(2)).sum()
}

/// k-Nearest Neighbors classifier (`sklearn.neighbors.KNeighborsClassifier`).
#[derive(Debug, Clone, Copy)]
pub struct KnnClassifier {
    pub k: usize,
}

#[derive(Debug, Clone, PartialEq)]
pub struct FittedKnnClassifier {
    pub k: usize,
    pub x_train: Matrix,
    pub y_train: Vec<usize>,
}

impl Estimator<Matrix, Vec<usize>> for KnnClassifier {
    type Fitted = FittedKnnClassifier;

    fn fit(self, x: &Matrix, y: &Vec<usize>) -> Result<Self::Fitted> {
        if self.k == 0 || self.k > x.rows {
            return Err(KalmarError::InvalidParameter {
                name: "k",
                reason: "must be in 1..=x.rows".into(),
            });
        }
        if x.rows != y.len() {
            return Err(KalmarError::LengthMismatch {
                expected: x.rows,
                got: y.len(),
            });
        }
        Ok(FittedKnnClassifier {
            k: self.k,
            x_train: x.clone(),
            y_train: y.clone(),
        })
    }
}

impl Predictor<Matrix> for FittedKnnClassifier {
    type Output = Vec<usize>;

    fn predict(&self, x: &Matrix) -> Result<Self::Output> {
        if x.cols != self.x_train.cols {
            return Err(KalmarError::LengthMismatch {
                expected: self.x_train.cols,
                got: x.cols,
            });
        }
        let mut preds = Vec::with_capacity(x.rows);
        for r in 0..x.rows {
            let row = x.row(r);
            let mut dists: Vec<(f64, usize)> = (0..self.x_train.rows)
                .map(|i| (sq_dist(row, self.x_train.row(i)), self.y_train[i]))
                .collect();
            dists.sort_by(|a, b| a.0.total_cmp(&b.0));

            let mut votes: HashMap<usize, usize> = HashMap::new();
            for &(_, label) in dists.iter().take(self.k) {
                *votes.entry(label).or_insert(0) += 1;
            }
            let best = votes
                .into_iter()
                .max_by(|a, b| a.1.cmp(&b.1).then_with(|| b.0.cmp(&a.0)))
                .map(|(label, _)| label)
                .unwrap_or(0);
            preds.push(best);
        }
        Ok(preds)
    }
}

/// Gaussian Naive Bayes classifier (`sklearn.naive_bayes.GaussianNB`).
#[derive(Debug, Clone, Copy)]
pub struct GaussianNB {
    pub var_smoothing: f64,
}

impl Default for GaussianNB {
    fn default() -> Self {
        Self {
            var_smoothing: 1e-9,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct FittedGaussianNB {
    pub classes: Vec<usize>,
    pub priors: Vec<f64>,
    pub means: Vec<Vec<f64>>,
    pub vars: Vec<Vec<f64>>,
}

impl Estimator<Matrix, Vec<usize>> for GaussianNB {
    type Fitted = FittedGaussianNB;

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
        let mut classes = y.clone();
        classes.sort_unstable();
        classes.dedup();

        let n = x.rows as f64;
        let mut priors = Vec::with_capacity(classes.len());
        let mut means = Vec::with_capacity(classes.len());
        let mut vars = Vec::with_capacity(classes.len());

        for &cls in &classes {
            let idxs: Vec<usize> = y
                .iter()
                .enumerate()
                .filter_map(|(i, &label)| (label == cls).then_some(i))
                .collect();
            let count = idxs.len() as f64;
            priors.push(count / n);

            let mut mean = vec![0.0; x.cols];
            for &i in &idxs {
                let row = x.row(i);
                for c in 0..x.cols {
                    mean[c] += row[c];
                }
            }
            for m in &mut mean {
                *m /= count;
            }

            let mut var = vec![0.0; x.cols];
            for &i in &idxs {
                let row = x.row(i);
                for c in 0..x.cols {
                    var[c] += (row[c] - mean[c]).powi(2);
                }
            }
            for v in &mut var {
                *v = *v / count + self.var_smoothing;
            }

            means.push(mean);
            vars.push(var);
        }

        Ok(FittedGaussianNB {
            classes,
            priors,
            means,
            vars,
        })
    }
}

impl Predictor<Matrix> for FittedGaussianNB {
    type Output = Vec<usize>;

    fn predict(&self, x: &Matrix) -> Result<Self::Output> {
        let n_features = self.means[0].len();
        if x.cols != n_features {
            return Err(KalmarError::LengthMismatch {
                expected: n_features,
                got: x.cols,
            });
        }
        let mut preds = Vec::with_capacity(x.rows);
        for r in 0..x.rows {
            let row = x.row(r);
            let mut best_cls = self.classes[0];
            let mut best_score = f64::NEG_INFINITY;
            for ci in 0..self.classes.len() {
                let mut log_prob = self.priors[ci].ln();
                for f in 0..x.cols {
                    let v = self.vars[ci][f];
                    let diff = row[f] - self.means[ci][f];
                    log_prob += -0.5 * ((2.0 * std::f64::consts::PI * v).ln() + diff * diff / v);
                }
                if log_prob > best_score {
                    best_score = log_prob;
                    best_cls = self.classes[ci];
                }
            }
            preds.push(best_cls);
        }
        Ok(preds)
    }
}

/// Ridge regression (`sklearn.linear_model.Ridge`) trained with L2-regularized gradient descent.
#[derive(Debug, Clone, Copy)]
pub struct Ridge {
    pub alpha: f64,
    pub lr: f64,
    pub epochs: usize,
}

impl Default for Ridge {
    fn default() -> Self {
        Self {
            alpha: 1.0,
            lr: 0.01,
            epochs: 1000,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct FittedRidge {
    pub weights: Vec<f64>,
    pub bias: f64,
}

impl Estimator<Matrix, Vec<f64>> for Ridge {
    type Fitted = FittedRidge;

    fn fit(self, x: &Matrix, y: &Vec<f64>) -> Result<Self::Fitted> {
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
        for _ in 0..self.epochs {
            let mut dw = vec![0.0; x.cols];
            let mut db = 0.0;
            for (r, &yr) in y.iter().enumerate().take(x.rows) {
                let row = x.row(r);
                let pred: f64 = row
                    .iter()
                    .zip(weights.iter())
                    .map(|(a, b)| a * b)
                    .sum::<f64>()
                    + bias;
                let err = pred - yr;
                for c in 0..x.cols {
                    dw[c] += err * row[c];
                }
                db += err;
            }
            for c in 0..x.cols {
                weights[c] -= self.lr * ((2.0 / n) * dw[c] + 2.0 * self.alpha * weights[c]);
            }
            bias -= self.lr * (2.0 / n) * db;
        }
        Ok(FittedRidge { weights, bias })
    }
}

impl Predictor<Matrix> for FittedRidge {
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ridge_fits_linear_trend() {
        let x = Matrix::new(4, 1, vec![1.0, 2.0, 3.0, 4.0]).unwrap();
        let y = vec![2.0, 4.0, 6.0, 8.0];
        let model = Ridge {
            alpha: 0.01,
            lr: 0.05,
            epochs: 2000,
        }
        .fit(&x, &y)
        .unwrap();
        let preds = model
            .predict(&Matrix::new(1, 1, vec![5.0]).unwrap())
            .unwrap();
        assert!((preds[0] - 10.0).abs() < 0.2);
    }

    #[test]
    fn knn_classifies_nearest_cluster() {
        let x = Matrix::new(4, 2, vec![0.0, 0.0, 0.2, 0.1, 10.0, 10.0, 9.8, 10.1]).unwrap();
        let y = vec![0, 0, 1, 1];
        let model = KnnClassifier { k: 3 }.fit(&x, &y).unwrap();
        let preds = model
            .predict(&Matrix::new(2, 2, vec![0.1, 0.0, 9.9, 9.9]).unwrap())
            .unwrap();
        assert_eq!(preds, vec![0, 1]);
    }

    #[test]
    fn gaussian_nb_classifies_separable_data() {
        let x = Matrix::new(4, 2, vec![0.0, 0.0, 0.5, 0.2, 5.0, 5.0, 5.5, 4.8]).unwrap();
        let y = vec![0, 0, 1, 1];
        let model = GaussianNB::default().fit(&x, &y).unwrap();
        let preds = model.predict(&x).unwrap();
        assert_eq!(preds, y);
    }
}
