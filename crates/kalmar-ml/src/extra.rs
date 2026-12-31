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

/// Hierarchical single-linkage clustering (`sklearn.cluster.AgglomerativeClustering`).
#[derive(Debug, Clone, Copy)]
pub struct AgglomerativeClustering {
    pub n_clusters: usize,
}

impl AgglomerativeClustering {
    pub fn fit_predict(&self, x: &Matrix) -> Result<Vec<usize>> {
        if x.rows == 0 || x.cols == 0 {
            return Err(KalmarError::EmptyInput("x"));
        }
        if self.n_clusters == 0 || self.n_clusters > x.rows {
            return Err(KalmarError::InvalidParameter {
                name: "n_clusters",
                reason: "must be in 1..=x.rows".into(),
            });
        }
        let mut labels: Vec<usize> = (0..x.rows).collect();
        let mut active_clusters = x.rows;
        while active_clusters > self.n_clusters {
            let mut best_pair = (0usize, 1usize);
            let mut best_d = f64::INFINITY;
            for i in 0..x.rows {
                for j in (i + 1)..x.rows {
                    if labels[i] == labels[j] {
                        continue;
                    }
                    let d: f64 = x
                        .row(i)
                        .iter()
                        .zip(x.row(j).iter())
                        .map(|(a, b)| (a - b).powi(2))
                        .sum();
                    if d < best_d {
                        best_d = d;
                        best_pair = (labels[i], labels[j]);
                    }
                }
            }
            let (keep, merge) = if best_pair.0 < best_pair.1 {
                (best_pair.0, best_pair.1)
            } else {
                (best_pair.1, best_pair.0)
            };
            for lbl in &mut labels {
                if *lbl == merge {
                    *lbl = keep;
                }
            }
            active_clusters -= 1;
        }
        // Normalize labels to 0..n_clusters.
        let mut uniq = labels.clone();
        uniq.sort_unstable();
        uniq.dedup();
        Ok(labels
            .into_iter()
            .map(|l| uniq.iter().position(|&u| u == l).unwrap_or(0))
            .collect())
    }
}

/// Diagonal-covariance Gaussian Mixture Model (`sklearn.mixture.GaussianMixture`) via EM.
#[derive(Debug, Clone, Copy)]
pub struct GaussianMixture {
    pub n_components: usize,
    pub max_iters: usize,
    pub var_reg: f64,
}

impl Default for GaussianMixture {
    fn default() -> Self {
        Self {
            n_components: 2,
            max_iters: 30,
            var_reg: 1e-4,
        }
    }
}

impl GaussianMixture {
    pub fn fit_predict(&self, x: &Matrix) -> Result<Vec<usize>> {
        if x.rows == 0 || x.cols == 0 {
            return Err(KalmarError::EmptyInput("x"));
        }
        if self.n_components == 0 || self.n_components > x.rows {
            return Err(KalmarError::InvalidParameter {
                name: "n_components",
                reason: "must be in 1..=x.rows".into(),
            });
        }
        let k = self.n_components;
        let d = x.cols;
        let n = x.rows;
        let mut weights = vec![1.0 / k as f64; k];
        let mut means: Vec<Vec<f64>> = crate::first_distinct_rows(x, k)
            .into_iter()
            .map(|r| x.row(r).to_vec())
            .collect();
        let mut vars = vec![vec![1.0_f64; d]; k];
        let mut resp = vec![vec![0.0; k]; n];

        for _ in 0..self.max_iters {
            // E-step.
            for i in 0..n {
                let row = x.row(i);
                let mut log_probs = vec![0.0; k];
                for c in 0..k {
                    let mut lp = weights[c].max(1e-12).ln();
                    for f in 0..d {
                        let v = vars[c][f].max(self.var_reg);
                        let diff = row[f] - means[c][f];
                        lp += -0.5 * ((2.0 * std::f64::consts::PI * v).ln() + diff * diff / v);
                    }
                    log_probs[c] = lp;
                }
                let max_lp = log_probs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let exps: Vec<f64> = log_probs.iter().map(|&lp| (lp - max_lp).exp()).collect();
                let sum: f64 = exps.iter().sum();
                for c in 0..k {
                    resp[i][c] = exps[c] / sum.max(1e-12);
                }
            }
            // M-step.
            for c in 0..k {
                let nk: f64 = (0..n).map(|i| resp[i][c]).sum();
                if nk < 1e-12 {
                    continue;
                }
                weights[c] = nk / n as f64;
                for f in 0..d {
                    means[c][f] = (0..n).map(|i| resp[i][c] * x.row(i)[f]).sum::<f64>() / nk;
                }
                for f in 0..d {
                    vars[c][f] = (0..n)
                        .map(|i| resp[i][c] * (x.row(i)[f] - means[c][f]).powi(2))
                        .sum::<f64>()
                        / nk
                        + self.var_reg;
                }
            }
        }
        Ok((0..n)
            .map(|i| {
                resp[i]
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(b.1))
                    .map(|(c, _)| c)
                    .unwrap_or(0)
            })
            .collect())
    }
}

#[derive(Debug, Clone, Copy)]
struct Stump {
    feature: usize,
    threshold: f64,
    polarity: f64,
    alpha: f64,
}

/// Binary AdaBoost classifier (`sklearn.ensemble.AdaBoostClassifier`) using weighted stumps.
#[derive(Debug, Clone, Copy)]
pub struct AdaBoostClassifier {
    pub n_estimators: usize,
}

impl Default for AdaBoostClassifier {
    fn default() -> Self {
        Self { n_estimators: 20 }
    }
}

#[derive(Debug, Clone)]
pub struct FittedAdaBoost {
    stumps: Vec<Stump>,
    n_features: usize,
}

impl Estimator<Matrix, Vec<bool>> for AdaBoostClassifier {
    type Fitted = FittedAdaBoost;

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
        let n = x.rows;
        let ys: Vec<f64> = y.iter().map(|&b| if b { 1.0 } else { -1.0 }).collect();
        let mut w = vec![1.0 / n as f64; n];
        let mut stumps = Vec::with_capacity(self.n_estimators);

        for _ in 0..self.n_estimators {
            let mut best_err = f64::INFINITY;
            let mut best = Stump {
                feature: 0,
                threshold: 0.0,
                polarity: 1.0,
                alpha: 0.0,
            };
            for f in 0..x.cols {
                for r in 0..n {
                    let thr = x.row(r)[f];
                    for &pol in &[1.0, -1.0] {
                        let err: f64 = (0..n)
                            .map(|i| {
                                let pred = if x.row(i)[f] < thr { -pol } else { pol };
                                if (pred - ys[i]).abs() > 0.0 {
                                    w[i]
                                } else {
                                    0.0
                                }
                            })
                            .sum();
                        if err < best_err {
                            best_err = err;
                            best.feature = f;
                            best.threshold = thr;
                            best.polarity = pol;
                        }
                    }
                }
            }
            let clamped = best_err.clamp(1e-12, 1.0 - 1e-12);
            best.alpha = 0.5 * ((1.0 - clamped) / clamped).ln();
            let mut w_sum = 0.0;
            for i in 0..n {
                let pred = if x.row(i)[best.feature] < best.threshold {
                    -best.polarity
                } else {
                    best.polarity
                };
                w[i] *= (-best.alpha * ys[i] * pred).exp();
                w_sum += w[i];
            }
            if w_sum > 0.0 {
                for wi in &mut w {
                    *wi /= w_sum;
                }
            }
            stumps.push(best);
        }
        Ok(FittedAdaBoost {
            stumps,
            n_features: x.cols,
        })
    }
}

impl Predictor<Matrix> for FittedAdaBoost {
    type Output = Vec<bool>;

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
                let score: f64 = self
                    .stumps
                    .iter()
                    .map(|s| {
                        let pred = if row[s.feature] < s.threshold {
                            -s.polarity
                        } else {
                            s.polarity
                        };
                        s.alpha * pred
                    })
                    .sum();
                score >= 0.0
            })
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn agglomerative_separates_two_clusters() {
        let x = Matrix::new(4, 1, vec![0.0, 0.2, 10.0, 10.2]).unwrap();
        let labels = AgglomerativeClustering { n_clusters: 2 }
            .fit_predict(&x)
            .unwrap();
        assert_eq!(labels[0], labels[1]);
        assert_eq!(labels[2], labels[3]);
        assert_ne!(labels[0], labels[2]);
    }

    #[test]
    fn gmm_separates_two_components() {
        let x = Matrix::new(4, 1, vec![0.0, 10.0, 0.2, 10.2]).unwrap();
        let labels = GaussianMixture::default().fit_predict(&x).unwrap();
        assert_eq!(labels[0], labels[2]);
        assert_eq!(labels[1], labels[3]);
        assert_ne!(labels[0], labels[1]);
    }

    #[test]
    fn adaboost_separates_binary_data() {
        let x = Matrix::new(4, 1, vec![-3.0, -1.0, 1.0, 3.0]).unwrap();
        let y = vec![false, false, true, true];
        let model = AdaBoostClassifier::default().fit(&x, &y).unwrap();
        assert_eq!(model.predict(&x).unwrap(), y);
    }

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

    #[test]
    fn gaussian_mixture_separates_data_that_starts_with_repeated_rows() {
        let x = Matrix::new(6, 1, vec![0.0, 0.0, 0.1, 10.0, 10.1, 9.9]).unwrap();
        let labels = GaussianMixture::default().fit_predict(&x).unwrap();
        assert!(labels[..3].iter().all(|&l| l == labels[0]), "{labels:?}");
        assert!(labels[3..].iter().all(|&l| l == labels[3]), "{labels:?}");
        assert_ne!(labels[0], labels[3]);
    }
}
