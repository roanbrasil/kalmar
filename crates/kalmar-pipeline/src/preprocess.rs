//! Preprocessing helpers: `SimpleImputer`, `OneHotEncoder`, and `StratifiedKFold`.

use std::collections::BTreeMap;

use kalmar_core::{KalmarError, Matrix, Result};

/// Replaces `NaN` values in each column with the column mean (`sklearn.impute.SimpleImputer`).
#[derive(Debug, Clone, PartialEq)]
pub struct SimpleImputer {
    pub fill_values: Vec<f64>,
}

impl SimpleImputer {
    pub fn fit(x: &Matrix) -> Result<Self> {
        if x.rows == 0 || x.cols == 0 {
            return Err(KalmarError::EmptyInput("x"));
        }
        let mut fill_values = vec![0.0; x.cols];
        for (c, fill) in fill_values.iter_mut().enumerate() {
            let mut sum = 0.0;
            let mut count = 0usize;
            for r in 0..x.rows {
                let v = x.row(r)[c];
                if !v.is_nan() {
                    sum += v;
                    count += 1;
                }
            }
            *fill = if count == 0 { 0.0 } else { sum / count as f64 };
        }
        Ok(Self { fill_values })
    }

    pub fn transform(&self, x: &Matrix) -> Result<Matrix> {
        if x.cols != self.fill_values.len() {
            return Err(KalmarError::LengthMismatch {
                expected: self.fill_values.len(),
                got: x.cols,
            });
        }
        let mut data = x.data.clone();
        for r in 0..x.rows {
            for (c, &fill) in self.fill_values.iter().enumerate() {
                let idx = r * x.cols + c;
                if data[idx].is_nan() {
                    data[idx] = fill;
                }
            }
        }
        Matrix::new(x.rows, x.cols, data)
    }
}

/// One-hot encoder for integer category labels (`sklearn.preprocessing.OneHotEncoder`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OneHotEncoder {
    pub categories: Vec<usize>,
}

impl OneHotEncoder {
    pub fn fit(labels: &[usize]) -> Result<Self> {
        if labels.is_empty() {
            return Err(KalmarError::EmptyInput("labels"));
        }
        let mut categories = labels.to_vec();
        categories.sort_unstable();
        categories.dedup();
        Ok(Self { categories })
    }

    pub fn transform(&self, labels: &[usize]) -> Result<Matrix> {
        let k = self.categories.len();
        let mut data = vec![0.0; labels.len() * k];
        for (r, &lbl) in labels.iter().enumerate() {
            if let Some(c) = self.categories.iter().position(|&cat| cat == lbl) {
                data[r * k + c] = 1.0;
            }
        }
        Matrix::new(labels.len(), k, data)
    }
}

/// Stratified K-Fold splitter preserving class proportions across folds.
#[derive(Debug, Clone, Copy)]
pub struct StratifiedKFold {
    pub n_splits: usize,
}

impl StratifiedKFold {
    pub fn new(n_splits: usize) -> Result<Self> {
        if n_splits < 2 {
            return Err(KalmarError::InvalidParameter {
                name: "n_splits",
                reason: "must be >= 2".into(),
            });
        }
        Ok(Self { n_splits })
    }

    pub fn split(&self, y: &[usize]) -> Result<Vec<(Vec<usize>, Vec<usize>)>> {
        if y.len() < self.n_splits {
            return Err(KalmarError::InvalidParameter {
                name: "y",
                reason: "must have at least n_splits samples".into(),
            });
        }
        let mut by_class: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for (i, &cls) in y.iter().enumerate() {
            by_class.entry(cls).or_default().push(i);
        }
        let mut test_folds: Vec<Vec<usize>> = vec![Vec::new(); self.n_splits];
        for indices in by_class.values() {
            for (pos, &idx) in indices.iter().enumerate() {
                test_folds[pos % self.n_splits].push(idx);
            }
        }
        let mut out = Vec::with_capacity(self.n_splits);
        for test in test_folds {
            let train: Vec<usize> = (0..y.len()).filter(|i| !test.contains(i)).collect();
            out.push((train, test));
        }
        Ok(out)
    }
}

fn percentile_sorted(sorted: &[f64], q: f64) -> f64 {
    let pos = q * (sorted.len() - 1) as f64;
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    let frac = pos - lo as f64;
    sorted[lo] + frac * (sorted[hi] - sorted[lo])
}

/// Scales features using the median and interquartile range (`sklearn.preprocessing.RobustScaler`).
#[derive(Debug, Clone, PartialEq)]
pub struct RobustScaler {
    pub medians: Vec<f64>,
    pub iqrs: Vec<f64>,
}

impl RobustScaler {
    pub fn fit(x: &Matrix) -> Result<Self> {
        if x.rows == 0 || x.cols == 0 {
            return Err(KalmarError::EmptyInput("x"));
        }
        let mut medians = Vec::with_capacity(x.cols);
        let mut iqrs = Vec::with_capacity(x.cols);
        for c in 0..x.cols {
            let mut col: Vec<f64> = (0..x.rows).map(|r| x.row(r)[c]).collect();
            col.sort_by(|a, b| a.total_cmp(b));
            let med = percentile_sorted(&col, 0.5);
            let q1 = percentile_sorted(&col, 0.25);
            let q3 = percentile_sorted(&col, 0.75);
            medians.push(med);
            iqrs.push(q3 - q1);
        }
        Ok(Self { medians, iqrs })
    }

    pub fn transform(&self, x: &Matrix) -> Result<Matrix> {
        if x.cols != self.medians.len() {
            return Err(KalmarError::LengthMismatch {
                expected: self.medians.len(),
                got: x.cols,
            });
        }
        let mut data = Vec::with_capacity(x.data.len());
        for r in 0..x.rows {
            let row = x.row(r);
            for c in 0..x.cols {
                let scale = self.iqrs[c];
                data.push(if scale == 0.0 {
                    0.0
                } else {
                    (row[c] - self.medians[c]) / scale
                });
            }
        }
        Matrix::new(x.rows, x.cols, data)
    }
}

/// Encodes integer categories as contiguous ordinal indices `0..n_categories`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OrdinalEncoder {
    pub categories: Vec<usize>,
}

impl OrdinalEncoder {
    pub fn fit(labels: &[usize]) -> Result<Self> {
        if labels.is_empty() {
            return Err(KalmarError::EmptyInput("labels"));
        }
        let mut categories = labels.to_vec();
        categories.sort_unstable();
        categories.dedup();
        Ok(Self { categories })
    }

    pub fn transform(&self, labels: &[usize]) -> Result<Vec<f64>> {
        labels
            .iter()
            .map(|&lbl| {
                self.categories
                    .iter()
                    .position(|&c| c == lbl)
                    .map(|idx| idx as f64)
                    .ok_or_else(|| KalmarError::InvalidParameter {
                        name: "labels",
                        reason: format!("unknown category {lbl}"),
                    })
            })
            .collect()
    }
}

/// Expanding-window time series cross-validation splitter (`sklearn.model_selection.TimeSeriesSplit`).
#[derive(Debug, Clone, Copy)]
pub struct TimeSeriesSplit {
    pub n_splits: usize,
}

impl TimeSeriesSplit {
    pub fn new(n_splits: usize) -> Result<Self> {
        if n_splits == 0 {
            return Err(KalmarError::InvalidParameter {
                name: "n_splits",
                reason: "must be >= 1".into(),
            });
        }
        Ok(Self { n_splits })
    }

    pub fn split(&self, n_samples: usize) -> Result<Vec<(Vec<usize>, Vec<usize>)>> {
        let test_size = n_samples / (self.n_splits + 1);
        if test_size == 0 {
            return Err(KalmarError::InvalidParameter {
                name: "n_samples",
                reason: "too few samples for requested n_splits".into(),
            });
        }
        let mut out = Vec::with_capacity(self.n_splits);
        for i in 0..self.n_splits {
            let train_end = (i + 1) * test_size + (n_samples % (self.n_splits + 1));
            let test_end = (train_end + test_size).min(n_samples);
            let train: Vec<usize> = (0..train_end).collect();
            let test: Vec<usize> = (train_end..test_end).collect();
            out.push((train, test));
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn simple_imputer_fills_nans_with_column_mean() {
        let m = Matrix::new(3, 1, vec![2.0, f64::NAN, 4.0]).unwrap();
        let imp = SimpleImputer::fit(&m).unwrap();
        let out = imp.transform(&m).unwrap();
        assert!((out.data[1] - 3.0).abs() < 1e-12);
    }

    #[test]
    fn one_hot_encoder_encodes_categories() {
        let enc = OneHotEncoder::fit(&[0, 2, 0]).unwrap();
        let out = enc.transform(&[0, 2]).unwrap();
        assert_eq!(out.rows, 2);
        assert_eq!(out.cols, 2);
        assert_eq!(out.data, vec![1.0, 0.0, 0.0, 1.0]);
    }

    #[test]
    fn stratified_kfold_balances_classes() {
        let y = vec![0, 0, 0, 0, 1, 1, 1, 1];
        let folds = StratifiedKFold::new(2).unwrap().split(&y).unwrap();
        assert_eq!(folds.len(), 2);
        for (_, test) in folds {
            let zeros = test.iter().filter(|&&i| y[i] == 0).count();
            let ones = test.iter().filter(|&&i| y[i] == 1).count();
            assert_eq!(zeros, 2);
            assert_eq!(ones, 2);
        }
    }

    #[test]
    fn robust_scaler_ordinal_encoder_and_timeseries_split() {
        let m = Matrix::new(5, 1, vec![1.0, 2.0, 3.0, 4.0, 5.0]).unwrap();
        let rs = RobustScaler::fit(&m).unwrap();
        let scaled = rs.transform(&m).unwrap();
        assert!((scaled.data[2] - 0.0).abs() < 1e-12);
        assert!((scaled.data[4] - 1.0).abs() < 1e-12);

        let enc = OrdinalEncoder::fit(&[10, 30, 10]).unwrap();
        assert_eq!(enc.transform(&[30, 10]).unwrap(), vec![1.0, 0.0]);

        let splits = TimeSeriesSplit::new(2).unwrap().split(6).unwrap();
        assert_eq!(splits.len(), 2);
        assert_eq!(splits[0], (vec![0, 1], vec![2, 3]));
        assert_eq!(splits[1], (vec![0, 1, 2, 3], vec![4, 5]));
    }
}
