//! Ensemble & anomaly detection models: `GradientBoostingRegressor` and `IsolationForest`.

use kalmar_core::{Estimator, KalmarError, Matrix, Predictor, Result};

use crate::check;
use crate::rng::Lcg;
use crate::trees::{grow_regression, Growth, SortedColumns, Tree};

/// Gradient boosting with squared error (`sklearn.ensemble.GradientBoostingRegressor`).
#[derive(Debug, Clone, Copy)]
pub struct GradientBoostingRegressor {
    pub n_estimators: usize,
    pub learning_rate: f64,
    pub max_depth: usize,
}

impl Default for GradientBoostingRegressor {
    fn default() -> Self {
        Self {
            n_estimators: 100,
            learning_rate: 0.1,
            max_depth: 3,
        }
    }
}

#[derive(Debug, Clone)]
pub struct FittedGradientBoostingRegressor {
    init_value: f64,
    learning_rate: f64,
    trees: Vec<Tree<f64>>,
    n_features: usize,
}

impl Estimator<Matrix, Vec<f64>> for GradientBoostingRegressor {
    type Fitted = FittedGradientBoostingRegressor;

    fn fit(self, x: &Matrix, y: &Vec<f64>) -> Result<Self::Fitted> {
        check::training_input(x, y.len())?;
        check::finite("y", y)?;
        if !(self.learning_rate > 0.0 && self.learning_rate.is_finite()) {
            return Err(KalmarError::InvalidParameter {
                name: "learning_rate",
                reason: "must be finite and > 0".into(),
            });
        }
        let growth = Growth {
            max_depth: self.max_depth,
            min_samples_split: 2,
            min_samples_leaf: 1,
        };
        let rows: Vec<usize> = (0..x.rows).collect();
        // The features never change, so all trees share one sort.
        let data = SortedColumns::new(x, &rows);
        let init_value = y.iter().sum::<f64>() / y.len() as f64;
        let mut residuals: Vec<f64> = y.iter().map(|t| t - init_value).collect();
        let mut trees = Vec::with_capacity(self.n_estimators);
        for _ in 0..self.n_estimators {
            let tree = grow_regression(&data, &residuals, growth);
            for (r, residual) in residuals.iter_mut().enumerate() {
                *residual -= self.learning_rate * tree.leaf(x.row(r));
            }
            trees.push(tree);
        }
        Ok(FittedGradientBoostingRegressor {
            init_value,
            learning_rate: self.learning_rate,
            trees,
            n_features: x.cols,
        })
    }
}

impl Predictor<Matrix> for FittedGradientBoostingRegressor {
    type Output = Vec<f64>;

    fn predict(&self, x: &Matrix) -> Result<Self::Output> {
        check::n_features(x, self.n_features)?;
        Ok((0..x.rows)
            .map(|r| {
                let sum: f64 = self.trees.iter().map(|t| t.leaf(x.row(r))).sum();
                self.init_value + self.learning_rate * sum
            })
            .collect())
    }
}

fn c_factor(n: usize) -> f64 {
    if n <= 1 {
        return 0.0;
    }
    let nf = n as f64;
    // Evcxr runs on Rust 1.88, before the standard constant was available.
    #[allow(clippy::approx_constant)]
    let h = (nf - 1.0).ln() + 0.577_215_664_901_532_9_f64;
    2.0 * h - (2.0 * (nf - 1.0) / nf)
}

#[derive(Debug, Clone)]
enum IsoNode {
    External(usize),
    Internal {
        feature: usize,
        split: f64,
        left: Box<IsoNode>,
        right: Box<IsoNode>,
    },
}

impl IsoNode {
    fn build(x: &Matrix, idxs: &[usize], depth: usize, max_depth: usize, rng: &mut Lcg) -> Self {
        if depth >= max_depth || idxs.len() <= 1 {
            return Self::External(idxs.len());
        }
        let f = rng.next_usize(x.cols);
        let mut min_v = f64::INFINITY;
        let mut max_v = f64::NEG_INFINITY;
        for &i in idxs {
            let v = x.row(i)[f];
            if v < min_v {
                min_v = v;
            }
            if v > max_v {
                max_v = v;
            }
        }
        if (max_v - min_v).abs() == 0.0 {
            return Self::External(idxs.len());
        }
        let split = min_v + rng.next_f64() * (max_v - min_v);
        let mut left = Vec::new();
        let mut right = Vec::new();
        for &i in idxs {
            if x.row(i)[f] < split {
                left.push(i);
            } else {
                right.push(i);
            }
        }
        Self::Internal {
            feature: f,
            split,
            left: Box::new(Self::build(x, &left, depth + 1, max_depth, rng)),
            right: Box::new(Self::build(x, &right, depth + 1, max_depth, rng)),
        }
    }

    fn path_length(&self, row: &[f64], depth: usize) -> f64 {
        match self {
            Self::External(size) => depth as f64 + c_factor(*size),
            Self::Internal {
                feature,
                split,
                left,
                right,
            } => {
                if row[*feature] < *split {
                    left.path_length(row, depth + 1)
                } else {
                    right.path_length(row, depth + 1)
                }
            }
        }
    }
}

/// Isolation Forest (`sklearn.ensemble.IsolationForest`) for unsupervised anomaly detection.
#[derive(Debug, Clone, Copy)]
pub struct IsolationForest {
    pub n_estimators: usize,
    pub seed: u64,
}

impl Default for IsolationForest {
    fn default() -> Self {
        Self {
            n_estimators: 50,
            seed: 42,
        }
    }
}

#[derive(Debug, Clone)]
pub struct FittedIsolationForest {
    trees: Vec<IsoNode>,
    n_samples: usize,
    n_features: usize,
}

impl FittedIsolationForest {
    /// Returns anomaly scores in `(0.0, 1.0]` where higher values indicate anomalies.
    pub fn anomaly_scores(&self, x: &Matrix) -> Result<Vec<f64>> {
        if x.cols != self.n_features {
            return Err(KalmarError::LengthMismatch {
                expected: self.n_features,
                got: x.cols,
            });
        }
        let denom = c_factor(self.n_samples).max(1e-12);
        Ok((0..x.rows)
            .map(|r| {
                let row = x.row(r);
                let avg_path: f64 = self
                    .trees
                    .iter()
                    .map(|t| t.path_length(row, 0))
                    .sum::<f64>()
                    / self.trees.len() as f64;
                2.0_f64.powf(-avg_path / denom)
            })
            .collect())
    }
}

impl Estimator<Matrix, ()> for IsolationForest {
    type Fitted = FittedIsolationForest;

    fn fit(self, x: &Matrix, _y: &()) -> Result<Self::Fitted> {
        if x.rows < 2 || x.cols == 0 {
            return Err(KalmarError::InvalidParameter {
                name: "x",
                reason: "requires at least 2 rows and 1 column".into(),
            });
        }
        let max_depth = (x.rows as f64).log2().ceil() as usize;
        let idxs: Vec<usize> = (0..x.rows).collect();
        let mut rng = Lcg(self.seed);
        let mut trees = Vec::with_capacity(self.n_estimators);
        for _ in 0..self.n_estimators {
            trees.push(IsoNode::build(x, &idxs, 0, max_depth, &mut rng));
        }
        Ok(FittedIsolationForest {
            trees,
            n_samples: x.rows,
            n_features: x.cols,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fixtures::{assert_close, queries, samples};

    #[test]
    fn gradient_boosting_matches_scikit_learn() {
        let (x, y) = samples();
        let model = GradientBoostingRegressor::default().fit(&x, &y).unwrap();
        assert_close(
            &model.predict(&queries()).unwrap(),
            &[-0.09326612154741139, 2.0985070145891718, -0.734293786238341],
        );
        let predicted = model.predict(&x).unwrap();
        let squared: f64 = predicted.iter().zip(&y).map(|(p, t)| (p - t).powi(2)).sum();
        assert_close(&[squared / 200.0], &[0.0015803529403366394]);
    }

    #[test]
    fn isolation_forest_flags_outlier_higher() {
        let x = Matrix::new(6, 1, vec![0.0, 0.1, -0.1, 0.2, 0.05, 100.0]).unwrap();
        let forest = IsolationForest::default().fit(&x, &()).unwrap();
        let scores = forest.anomaly_scores(&x).unwrap();
        assert!(scores[5] > scores[0]);
    }
}
