//! Ensemble & anomaly detection models: `GradientBoostingRegressor` and `IsolationForest`.

use kalmar_core::{Estimator, KalmarError, Matrix, Predictor, Result};

/// Depth-1 regression stump used as a weak learner for [`GradientBoostingRegressor`].
#[derive(Debug, Clone, Copy)]
struct RegressionStump {
    feature: usize,
    threshold: f64,
    left_value: f64,
    right_value: f64,
}

impl RegressionStump {
    fn fit(x: &Matrix, residuals: &[f64]) -> Self {
        let mut best_sse = f64::INFINITY;
        let mut best = Self {
            feature: 0,
            threshold: 0.0,
            left_value: 0.0,
            right_value: 0.0,
        };
        for f in 0..x.cols {
            let mut vals: Vec<f64> = (0..x.rows).map(|r| x.row(r)[f]).collect();
            vals.sort_by(|a, b| a.total_cmp(b));
            vals.dedup();
            if vals.len() < 2 {
                continue;
            }
            for w in vals.windows(2) {
                let thr = 0.5 * (w[0] + w[1]);
                let (mut ls, mut lc, mut rs, mut rc) = (0.0, 0usize, 0.0, 0usize);
                for r in 0..x.rows {
                    if x.row(r)[f] <= thr {
                        ls += residuals[r];
                        lc += 1;
                    } else {
                        rs += residuals[r];
                        rc += 1;
                    }
                }
                if lc == 0 || rc == 0 {
                    continue;
                }
                let lv = ls / lc as f64;
                let rv = rs / rc as f64;
                let sse: f64 = (0..x.rows)
                    .map(|r| {
                        let pred = if x.row(r)[f] <= thr { lv } else { rv };
                        (residuals[r] - pred).powi(2)
                    })
                    .sum();
                if sse < best_sse {
                    best_sse = sse;
                    best = Self {
                        feature: f,
                        threshold: thr,
                        left_value: lv,
                        right_value: rv,
                    };
                }
            }
        }
        best
    }

    fn predict_row(&self, row: &[f64]) -> f64 {
        if row[self.feature] <= self.threshold {
            self.left_value
        } else {
            self.right_value
        }
    }
}

/// Gradient Boosting Regressor (`sklearn.ensemble.GradientBoostingRegressor`) with stump learners.
#[derive(Debug, Clone, Copy)]
pub struct GradientBoostingRegressor {
    pub n_estimators: usize,
    pub learning_rate: f64,
}

impl Default for GradientBoostingRegressor {
    fn default() -> Self {
        Self {
            n_estimators: 50,
            learning_rate: 0.1,
        }
    }
}

#[derive(Debug, Clone)]
pub struct FittedGradientBoostingRegressor {
    init_value: f64,
    learning_rate: f64,
    stumps: Vec<RegressionStump>,
    n_features: usize,
}

impl Estimator<Matrix, Vec<f64>> for GradientBoostingRegressor {
    type Fitted = FittedGradientBoostingRegressor;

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
        let init_value = y.iter().sum::<f64>() / y.len() as f64;
        let mut preds = vec![init_value; x.rows];
        let mut stumps = Vec::with_capacity(self.n_estimators);

        for _ in 0..self.n_estimators {
            let residuals: Vec<f64> = y.iter().zip(preds.iter()).map(|(t, p)| t - p).collect();
            let stump = RegressionStump::fit(x, &residuals);
            for r in 0..x.rows {
                preds[r] += self.learning_rate * stump.predict_row(x.row(r));
            }
            stumps.push(stump);
        }

        Ok(FittedGradientBoostingRegressor {
            init_value,
            learning_rate: self.learning_rate,
            stumps,
            n_features: x.cols,
        })
    }
}

impl Predictor<Matrix> for FittedGradientBoostingRegressor {
    type Output = Vec<f64>;

    fn predict(&self, x: &Matrix) -> Result<Self::Output> {
        if x.cols != self.n_features {
            return Err(KalmarError::LengthMismatch {
                expected: self.n_features,
                got: x.cols,
            });
        }
        Ok((0..x.rows)
            .map(|r| {
                let row = x.row(r);
                self.init_value
                    + self.learning_rate
                        * self.stumps.iter().map(|s| s.predict_row(row)).sum::<f64>()
            })
            .collect())
    }
}

/// Deterministic LCG for zero-dependency Isolation Forest splits.
struct Lcg(u64);

impl Lcg {
    fn next_u64(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        self.0
    }

    fn next_usize(&mut self, upper: usize) -> usize {
        ((self.next_u64() >> 32) as usize) % upper
    }

    fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) / ((1u64 << 53) as f64)
    }
}

fn c_factor(n: usize) -> f64 {
    if n <= 1 {
        return 0.0;
    }
    let nf = n as f64;
    let h = (nf - 1.0).ln() + 0.5772156649; // Euler-Mascheroni constant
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
    fn build(
        x: &Matrix,
        idxs: &[usize],
        depth: usize,
        max_depth: usize,
        rng: &mut Lcg,
    ) -> Self {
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

    #[test]
    fn gradient_boosting_reduces_error() {
        let x = Matrix::new(4, 1, vec![1.0, 2.0, 3.0, 4.0]).unwrap();
        let y = vec![1.0, 2.0, 10.0, 11.0];
        let model = GradientBoostingRegressor {
            n_estimators: 40,
            learning_rate: 0.2,
        }
        .fit(&x, &y)
        .unwrap();
        let preds = model.predict(&x).unwrap();
        assert!((preds[0] - 1.0).abs() < 1.0);
        assert!((preds[3] - 11.0).abs() < 1.0);
    }

    #[test]
    fn isolation_forest_flags_outlier_higher() {
        let x = Matrix::new(
            6,
            1,
            vec![0.0, 0.1, -0.1, 0.2, 0.05, 100.0],
        )
        .unwrap();
        let forest = IsolationForest::default().fit(&x, &()).unwrap();
        let scores = forest.anomaly_scores(&x).unwrap();
        assert!(scores[5] > scores[0]);
    }
}
