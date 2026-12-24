//! Classical machine learning algorithms implementing `kalmar-core` traits.
#![allow(clippy::needless_range_loop)]

pub mod causal;
pub mod conformal;
pub mod ensemble;
pub mod linear;
pub mod online;
pub mod semi;
pub mod supervised;
pub mod trees;
pub mod unsupervised;

use kalmar_core::{Estimator, KalmarError, Matrix, Predictor, Result};

/// Ordinary least squares linear regression trained via batch gradient descent.
#[derive(Debug, Clone, Copy)]
pub struct LinearRegression {
    pub lr: f64,
    pub epochs: usize,
}

impl Default for LinearRegression {
    fn default() -> Self {
        Self {
            lr: 0.01,
            epochs: 1000,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct FittedLinearRegression {
    pub weights: Vec<f64>,
    pub bias: f64,
}

impl Estimator<Matrix, Vec<f64>> for LinearRegression {
    type Fitted = FittedLinearRegression;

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
                weights[c] -= self.lr * (2.0 / n) * dw[c];
            }
            bias -= self.lr * (2.0 / n) * db;
        }
        Ok(FittedLinearRegression { weights, bias })
    }
}

impl Predictor<Matrix> for FittedLinearRegression {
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

/// Binary logistic regression trained via batch gradient descent.
#[derive(Debug, Clone, Copy)]
pub struct LogisticRegression {
    pub lr: f64,
    pub epochs: usize,
}

impl Default for LogisticRegression {
    fn default() -> Self {
        Self {
            lr: 0.1,
            epochs: 1000,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct FittedLogisticRegression {
    pub weights: Vec<f64>,
    pub bias: f64,
}

fn sigmoid(z: f64) -> f64 {
    1.0 / (1.0 + (-z).exp())
}

impl Estimator<Matrix, Vec<bool>> for LogisticRegression {
    type Fitted = FittedLogisticRegression;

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
        let n = x.rows as f64;
        for _ in 0..self.epochs {
            let mut dw = vec![0.0; x.cols];
            let mut db = 0.0;
            for (r, &yr) in y.iter().enumerate().take(x.rows) {
                let row = x.row(r);
                let z: f64 = row
                    .iter()
                    .zip(weights.iter())
                    .map(|(a, b)| a * b)
                    .sum::<f64>()
                    + bias;
                let p = sigmoid(z);
                let target = if yr { 1.0 } else { 0.0 };
                let err = p - target;
                for c in 0..x.cols {
                    dw[c] += err * row[c];
                }
                db += err;
            }
            for c in 0..x.cols {
                weights[c] -= self.lr * dw[c] / n;
            }
            bias -= self.lr * db / n;
        }
        Ok(FittedLogisticRegression { weights, bias })
    }
}

impl Predictor<Matrix> for FittedLogisticRegression {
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
                let z: f64 = x
                    .row(r)
                    .iter()
                    .zip(self.weights.iter())
                    .map(|(a, b)| a * b)
                    .sum::<f64>()
                    + self.bias;
                sigmoid(z) >= 0.5
            })
            .collect())
    }
}

fn sq_dist(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(x, y)| (x - y).powi(2)).sum()
}

/// K-Means clustering with deterministic first-`k` centroid initialization.
#[derive(Debug, Clone, Copy)]
pub struct KMeans {
    pub k: usize,
    pub max_iters: usize,
}

#[derive(Debug, Clone, PartialEq)]
pub struct FittedKMeans {
    pub centroids: Matrix,
}

impl Estimator<Matrix, ()> for KMeans {
    type Fitted = FittedKMeans;

    fn fit(self, x: &Matrix, _y: &()) -> Result<Self::Fitted> {
        if self.k == 0 || self.k > x.rows {
            return Err(KalmarError::InvalidParameter {
                name: "k",
                reason: "must be in 1..=x.rows".into(),
            });
        }
        let mut centroids = x.data[..self.k * x.cols].to_vec();
        let mut labels = vec![0usize; x.rows];
        for _ in 0..self.max_iters {
            let mut changed = false;
            for (r, label) in labels.iter_mut().enumerate().take(x.rows) {
                let row = x.row(r);
                let mut best = 0;
                let mut best_d = f64::INFINITY;
                for c in 0..self.k {
                    let d = sq_dist(row, &centroids[c * x.cols..(c + 1) * x.cols]);
                    if d < best_d {
                        best_d = d;
                        best = c;
                    }
                }
                if *label != best {
                    *label = best;
                    changed = true;
                }
            }
            if !changed {
                break;
            }
            let mut sums = vec![0.0; self.k * x.cols];
            let mut counts = vec![0usize; self.k];
            for (r, &c) in labels.iter().enumerate().take(x.rows) {
                counts[c] += 1;
                let row = x.row(r);
                for j in 0..x.cols {
                    sums[c * x.cols + j] += row[j];
                }
            }
            for c in 0..self.k {
                if counts[c] > 0 {
                    for j in 0..x.cols {
                        centroids[c * x.cols + j] = sums[c * x.cols + j] / counts[c] as f64;
                    }
                }
            }
        }
        Ok(FittedKMeans {
            centroids: Matrix::new(self.k, x.cols, centroids)?,
        })
    }
}

impl Predictor<Matrix> for FittedKMeans {
    type Output = Vec<usize>;

    fn predict(&self, x: &Matrix) -> Result<Self::Output> {
        if x.cols != self.centroids.cols {
            return Err(KalmarError::LengthMismatch {
                expected: self.centroids.cols,
                got: x.cols,
            });
        }
        Ok((0..x.rows)
            .map(|r| {
                let row = x.row(r);
                let mut best = 0;
                let mut best_d = f64::INFINITY;
                for c in 0..self.centroids.rows {
                    let d = sq_dist(row, self.centroids.row(c));
                    if d < best_d {
                        best_d = d;
                        best = c;
                    }
                }
                best
            })
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn linear_regression_learns_line() {
        let x = Matrix::new(4, 1, vec![1.0, 2.0, 3.0, 4.0]).unwrap();
        let y = vec![3.0, 5.0, 7.0, 9.0]; // y = 2x + 1
        let model = LinearRegression {
            lr: 0.05,
            epochs: 2000,
        }
        .fit(&x, &y)
        .unwrap();
        let preds = model
            .predict(&Matrix::new(1, 1, vec![5.0]).unwrap())
            .unwrap();
        assert!((preds[0] - 11.0).abs() < 1e-2);
    }

    #[test]
    fn logistic_regression_separates_linearly() {
        let x = Matrix::new(4, 1, vec![-3.0, -1.0, 1.0, 3.0]).unwrap();
        let y = vec![false, false, true, true];
        let model = LogisticRegression::default().fit(&x, &y).unwrap();
        let preds = model.predict(&x).unwrap();
        assert_eq!(preds, y);
    }

    #[test]
    fn kmeans_separates_two_clusters() {
        let x = Matrix::new(4, 2, vec![0.0, 0.0, 0.1, 0.1, 10.0, 10.0, 10.1, 10.1]).unwrap();
        let model = KMeans {
            k: 2,
            max_iters: 20,
        }
        .fit(&x, &())
        .unwrap();
        let labels = model.predict(&x).unwrap();
        assert_eq!(labels[0], labels[1]);
        assert_eq!(labels[2], labels[3]);
        assert_ne!(labels[0], labels[2]);
    }
}
