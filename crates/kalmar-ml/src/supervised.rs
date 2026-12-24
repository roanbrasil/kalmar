//! Supervised classical ML algorithms inspired by `scikit-learn`.

use kalmar_core::{Estimator, KalmarError, Matrix, Predictor, ProbabilisticPredictor, Result};

use crate::{check, labels, least_squares};

/// k-Nearest Neighbors classifier (`sklearn.neighbors.KNeighborsClassifier`).
#[derive(Debug, Clone, Copy)]
pub struct KnnClassifier {
    pub k: usize,
}

#[derive(Debug, Clone, PartialEq)]
pub struct FittedKnnClassifier {
    pub k: usize,
    /// Labels in the column order of `predict_proba`.
    pub classes: Vec<usize>,
    /// Class of each training row, as an index into `classes`.
    targets: Vec<usize>,
    /// Training rows in groups of [`LANES`]. Each group holds all values of the first feature,
    /// then of the second, and so on. The last group is padded with NaN.
    groups: Vec<f64>,
    n_features: usize,
}

/// Distances computed at once.
const LANES: usize = 8;
/// Values of training data compared with all queries before moving on, to stay in the CPU cache.
const BLOCK: usize = 16 * 1024;

impl Estimator<Matrix, Vec<usize>> for KnnClassifier {
    type Fitted = FittedKnnClassifier;

    fn fit(self, x: &Matrix, y: &Vec<usize>) -> Result<Self::Fitted> {
        check::training_input(x, y.len())?;
        if self.k == 0 || self.k > x.rows {
            return Err(KalmarError::InvalidParameter {
                name: "k",
                reason: "must be in 1..=x.rows".into(),
            });
        }
        let mut groups = vec![f64::NAN; x.rows.div_ceil(LANES) * LANES * x.cols];
        for r in 0..x.rows {
            let group = &mut groups[r / LANES * LANES * x.cols..];
            for (c, v) in x.row(r).iter().enumerate() {
                group[c * LANES + r % LANES] = *v;
            }
        }
        let (classes, targets) = labels::encode(y);
        Ok(FittedKnnClassifier {
            k: self.k,
            classes,
            targets,
            groups,
            n_features: x.cols,
        })
    }
}

impl FittedKnnClassifier {
    /// Squared distance and training row of the `k` nearest neighbors of each query, nearest
    /// first. Equal distances keep the training order.
    fn neighbors(&self, x: &Matrix) -> Vec<Vec<(f64, usize)>> {
        let group_len = LANES * self.n_features;
        let groups_per_block = (BLOCK / group_len).max(1);
        let mut nearest = vec![Vec::with_capacity(self.k + 1); x.rows];
        for (b, block) in self.groups.chunks(groups_per_block * group_len).enumerate() {
            for (r, found) in nearest.iter_mut().enumerate() {
                for (g, group) in block.chunks_exact(group_len).enumerate() {
                    let mut distances = [0.0; LANES];
                    for (values, q) in group.as_chunks::<LANES>().0.iter().zip(x.row(r)) {
                        for (d, v) in distances.iter_mut().zip(values) {
                            *d += (q - v) * (q - v);
                        }
                    }
                    let first = (b * groups_per_block + g) * LANES;
                    for (lane, &d) in distances.iter().enumerate() {
                        // The NaN of padding rows fails both comparisons.
                        let closer = match found.last() {
                            Some(&(worst, _)) if found.len() == self.k => d < worst,
                            _ => d <= f64::INFINITY,
                        };
                        if closer {
                            let place = found.partition_point(|&(other, _)| other <= d);
                            found.insert(place, (d, first + lane));
                            found.truncate(self.k);
                        }
                    }
                }
            }
        }
        nearest
    }
}

impl ProbabilisticPredictor<Matrix> for FittedKnnClassifier {
    /// Share of the `k` nearest neighbors in each class.
    fn predict_proba(&self, x: &Matrix) -> Result<Vec<Vec<f64>>> {
        check::n_features(x, self.n_features)?;
        check::finite("x", &x.data)?;
        Ok(self
            .neighbors(x)
            .iter()
            .map(|neighbors| {
                let mut votes = vec![0usize; self.classes.len()];
                for &(_, i) in neighbors {
                    votes[self.targets[i]] += 1;
                }
                votes.iter().map(|&v| v as f64 / self.k as f64).collect()
            })
            .collect())
    }
}

impl Predictor<Matrix> for FittedKnnClassifier {
    type Output = Vec<usize>;

    fn predict(&self, x: &Matrix) -> Result<Self::Output> {
        Ok(self
            .predict_proba(x)?
            .iter()
            .map(|p| labels::most_likely(&self.classes, p))
            .collect())
    }
}

/// Gaussian Naive Bayes classifier (`sklearn.naive_bayes.GaussianNB`).
#[derive(Debug, Clone, Copy)]
pub struct GaussianNB {
    /// Share of the largest feature variance that is added to every variance.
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
        check::training_input(x, y.len())?;
        let mut largest_variance = 0.0_f64;
        for c in 0..x.cols {
            let column = || (0..x.rows).map(|r| x.row(r)[c]);
            let mean = column().sum::<f64>() / x.rows as f64;
            let variance = column().map(|v| (v - mean).powi(2)).sum::<f64>() / x.rows as f64;
            largest_variance = largest_variance.max(variance);
        }
        let smoothing = self.var_smoothing * largest_variance;
        if !(smoothing > 0.0 && smoothing.is_finite()) {
            return Err(KalmarError::InvalidParameter {
                name: "var_smoothing",
                reason: "must be > 0, with at least one feature that varies".into(),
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
                *v = *v / count + smoothing;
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

impl ProbabilisticPredictor<Matrix> for FittedGaussianNB {
    /// Columns follow the order of `classes`.
    fn predict_proba(&self, x: &Matrix) -> Result<Vec<Vec<f64>>> {
        check::n_features(x, self.means[0].len())?;
        Ok((0..x.rows)
            .map(|r| {
                let mut p: Vec<f64> = (0..self.classes.len())
                    .map(|k| {
                        let mut log_likelihood = self.priors[k].ln();
                        for ((v, m), var) in x.row(r).iter().zip(&self.means[k]).zip(&self.vars[k])
                        {
                            log_likelihood -= 0.5
                                * ((2.0 * std::f64::consts::PI * var).ln() + (v - m).powi(2) / var);
                        }
                        log_likelihood
                    })
                    .collect();
                labels::softmax(&mut p);
                p
            })
            .collect())
    }
}

impl Predictor<Matrix> for FittedGaussianNB {
    type Output = Vec<usize>;

    fn predict(&self, x: &Matrix) -> Result<Self::Output> {
        Ok(self
            .predict_proba(x)?
            .iter()
            .map(|p| labels::most_likely(&self.classes, p))
            .collect())
    }
}

/// Ridge regression, solved directly (`sklearn.linear_model.Ridge`).
///
/// Minimizes `||y - Xw - b||^2 + alpha * ||w||^2`. The bias is not penalized.
#[derive(Debug, Clone, Copy)]
pub struct Ridge {
    pub alpha: f64,
}

impl Default for Ridge {
    fn default() -> Self {
        Self { alpha: 1.0 }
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
        if !(self.alpha >= 0.0 && self.alpha.is_finite()) {
            return Err(KalmarError::InvalidParameter {
                name: "alpha",
                reason: "must be finite and >= 0".into(),
            });
        }
        let (weights, bias) = least_squares::fit(x, y, self.alpha)?;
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
    use crate::fixtures::{assert_close, queries, samples, three_classes};

    #[test]
    fn ridge_matches_scikit_learn() {
        let (x, y) = samples();
        let model = Ridge { alpha: 2.0 }.fit(&x, &y).unwrap();
        assert_close(
            &model.weights,
            &[2.286555853936022, 1.338149437823558, -1.8930917403716996],
        );
        assert_close(&[model.bias], &[-0.6107339621909735]);
        assert!(Ridge { alpha: -1.0 }.fit(&x, &y).is_err());
    }

    #[test]
    fn knn_and_naive_bayes_probabilities_match_scikit_learn() {
        let (x, _) = samples();
        let y = three_classes(&x);
        let knn = KnnClassifier { k: 5 }.fit(&x, &y).unwrap();
        assert_eq!(
            knn.predict_proba(&queries()).unwrap(),
            [[0.4, 0.6, 0.0], [0.0, 1.0, 0.0], [0.0, 1.0, 0.0]]
        );
        let bayes = GaussianNB::default().fit(&x, &y).unwrap();
        assert_close(
            &bayes.predict_proba(&queries()).unwrap().concat(),
            &[
                0.3127989578041116,
                0.6872010418303824,
                3.655060025739631e-10,
                0.06230639353406122,
                0.9376936064657276,
                2.110644624443119e-13,
                0.08226739712504602,
                0.7671290197975572,
                0.15060358307739677,
            ],
        );
    }

    #[test]
    fn naive_bayes_does_not_depend_on_the_unit_of_the_features() {
        // The third feature is constant within class 0, so its variance comes from smoothing.
        let data = [0.1, 0.2, 5.0, 0.3, 0.1, 5.0, 0.9, 0.8, 5.1, 0.7, 0.9, 5.2];
        let y = vec![0, 0, 1, 1];
        let query = [0.5, 0.5, 5.00001];
        let proba = |unit: f64| {
            let x = Matrix::new(4, 3, data.iter().map(|v| v * unit).collect()).unwrap();
            let q = Matrix::new(1, 3, query.iter().map(|v| v * unit).collect()).unwrap();
            GaussianNB::default()
                .fit(&x, &y)
                .unwrap()
                .predict_proba(&q)
                .unwrap()[0][0]
        };
        assert!((proba(1.0) - proba(1e-4)).abs() < 1e-6);
    }

    #[test]
    fn knn_finds_the_same_neighbors_as_a_full_sort() {
        // Coarse values create many equal distances, and the sizes cross group and block limits.
        for (rows, cols) in [(1, 1), (7, 2), (8, 3), (1001, 5), (3000, 11)] {
            let value = |i: usize| (i * 7919 % 1009 % 6) as f64;
            let x = Matrix::new(rows, cols, (0..rows * cols).map(value).collect()).unwrap();
            let queries = Matrix::new(3, cols, (0..3 * cols).map(|i| value(i + 5)).collect());
            let queries = queries.unwrap();
            let k = rows.min(9);
            let model = KnnClassifier { k }.fit(&x, &vec![0; rows]).unwrap();
            for (r, found) in model.neighbors(&queries).iter().enumerate() {
                let mut all: Vec<(f64, usize)> = (0..rows)
                    .map(|i| {
                        let pairs = x.row(i).iter().zip(queries.row(r));
                        (pairs.map(|(a, b)| (a - b) * (a - b)).sum(), i)
                    })
                    .collect();
                all.sort_by(|a, b| a.0.total_cmp(&b.0));
                assert_eq!(found, &all[..k], "{rows} x {cols}");
            }
        }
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
