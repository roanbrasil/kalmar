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

/// Stratified K-Fold splitter preserving class proportions across folds. The sizes of the test folds
/// differ by at most one row, and so do the rows of each class in them.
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
        if by_class.values().all(|rows| rows.len() < self.n_splits) {
            return Err(KalmarError::InvalidParameter {
                name: "y",
                reason: "at least one class must have n_splits samples".into(),
            });
        }
        // Each class goes on at the fold where the previous one stopped.
        let mut test_folds: Vec<Vec<usize>> = vec![Vec::new(); self.n_splits];
        for (pos, &idx) in by_class.values().flatten().enumerate() {
            test_folds[pos % self.n_splits].push(idx);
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
/// A column whose range is 0 is only centered.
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
                let scale = if scale == 0.0 { 1.0 } else { scale };
                data.push((row[c] - self.medians[c]) / scale);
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

/// Mean target encoder for integer categories (`category_encoders.TargetEncoder`) with smoothing.
#[derive(Debug, Clone, PartialEq)]
pub struct TargetEncoder {
    pub global_mean: f64,
    pub mapping: BTreeMap<usize, f64>,
}

impl TargetEncoder {
    /// Fits the encoder using additive smoothing `smoothing >= 0.0`.
    pub fn fit(categories: &[usize], targets: &[f64], smoothing: f64) -> Result<Self> {
        if categories.is_empty() {
            return Err(KalmarError::EmptyInput("categories"));
        }
        if categories.len() != targets.len() {
            return Err(KalmarError::LengthMismatch {
                expected: categories.len(),
                got: targets.len(),
            });
        }
        let global_mean = targets.iter().sum::<f64>() / targets.len() as f64;
        let mut sums: BTreeMap<usize, (f64, usize)> = BTreeMap::new();
        for (&cat, &t) in categories.iter().zip(targets) {
            let entry = sums.entry(cat).or_insert((0.0, 0));
            entry.0 += t;
            entry.1 += 1;
        }
        let mut mapping = BTreeMap::new();
        for (cat, (sum, count)) in sums {
            let n = count as f64;
            let val = (sum + smoothing * global_mean) / (n + smoothing);
            mapping.insert(cat, val);
        }
        Ok(Self {
            global_mean,
            mapping,
        })
    }

    /// Transforms categories, falling back to `global_mean` for unseen categories.
    pub fn transform(&self, categories: &[usize]) -> Vec<f64> {
        categories
            .iter()
            .map(|c| *self.mapping.get(c).unwrap_or(&self.global_mean))
            .collect()
    }
}

/// Deterministic train/test index split (`sklearn.model_selection.train_test_split`).
pub fn train_test_split(
    n_samples: usize,
    test_ratio: f64,
    seed: u64,
) -> Result<(Vec<usize>, Vec<usize>)> {
    if n_samples < 2 {
        return Err(KalmarError::InvalidParameter {
            name: "n_samples",
            reason: "must be >= 2".into(),
        });
    }
    if !(test_ratio > 0.0 && test_ratio < 1.0) {
        return Err(KalmarError::InvalidParameter {
            name: "test_ratio",
            reason: "must be strictly between 0 and 1".into(),
        });
    }
    let mut indices: Vec<usize> = (0..n_samples).collect();
    let mut state = if seed == 0 {
        0x9e37_79b9_7f4a_7c15
    } else {
        seed
    };
    for i in (1..indices.len()).rev() {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        let j = (state as usize) % (i + 1);
        indices.swap(i, j);
    }
    let n_test = ((n_samples as f64 * test_ratio).round() as usize)
        .max(1)
        .min(n_samples - 1);
    let test = indices[..n_test].to_vec();
    let train = indices[n_test..].to_vec();
    Ok((train, test))
}

/// Applies column-wise linear transforms to selected subsets of columns
/// (`sklearn.compose.ColumnTransformer` style).
///
/// # Examples
/// ```
/// use kalmar_core::Matrix;
/// use kalmar_pipeline::preprocess::ColumnTransformer;
/// let x = Matrix::new(2, 2, vec![2.0, 10.0, 4.0, 20.0]).unwrap();
/// let ct = ColumnTransformer::new()
///     .add_scale(&[0], 0.5)
///     .add_scale(&[1], 0.1);
/// let out = ct.transform(&x).unwrap();
/// assert_eq!(out.data, vec![1.0, 1.0, 2.0, 2.0]);
/// ```
#[derive(Debug, Clone, Default)]
pub struct ColumnTransformer {
    steps: Vec<(Vec<usize>, f64)>,
}

impl ColumnTransformer {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn add_scale(mut self, cols: &[usize], factor: f64) -> Self {
        self.steps.push((cols.to_vec(), factor));
        self
    }

    pub fn transform(&self, x: &Matrix) -> Result<Matrix> {
        let mut data = x.data.clone();
        for (cols, factor) in &self.steps {
            for &c in cols {
                if c >= x.cols {
                    return Err(KalmarError::InvalidParameter {
                        name: "cols",
                        reason: format!("column index {c} out of bounds for {} cols", x.cols),
                    });
                }
                for r in 0..x.rows {
                    data[r * x.cols + c] *= factor;
                }
            }
        }
        Matrix::new(x.rows, x.cols, data)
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

    #[test]
    fn target_encoder_and_train_test_split() {
        let enc = TargetEncoder::fit(&[0, 0, 1, 1], &[0.0, 2.0, 10.0, 10.0], 0.0).unwrap();
        let vals = enc.transform(&[0, 1, 99]);
        assert!((vals[0] - 1.0).abs() < 1e-12);
        assert!((vals[1] - 10.0).abs() < 1e-12);
        assert!((vals[2] - 5.5).abs() < 1e-12);

        let (train, test) = train_test_split(10, 0.2, 42).unwrap();
        assert_eq!(train.len(), 8);
        assert_eq!(test.len(), 2);
        assert_eq!(train.len() + test.len(), 10);
    }

    #[test]
    fn stratified_kfold_balances_folds_and_rejects_small_classes() {
        let labels = |classes: usize, rows: usize| -> Vec<usize> {
            (0..classes * rows).map(|i| i % classes).collect()
        };
        assert!(StratifiedKFold::new(2)
            .unwrap()
            .split(&labels(4, 1))
            .is_err());
        assert!(StratifiedKFold::new(5)
            .unwrap()
            .split(&labels(10, 3))
            .is_err());

        let y = labels(10, 6);
        for (train, test) in StratifiedKFold::new(5).unwrap().split(&y).unwrap() {
            assert_eq!((train.len(), test.len()), (48, 12));
            for class in 0..10 {
                let n = test.iter().filter(|&&i| y[i] == class).count();
                assert!((1..=2).contains(&n), "class {class}: {n}");
            }
        }
    }

    #[test]
    fn robust_scaler_keeps_a_column_with_one_dominant_value() {
        let data = vec![0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 5.0, 100.0];
        let x = Matrix::new(10, 1, data.clone()).unwrap();
        let scaled = RobustScaler::fit(&x).unwrap().transform(&x).unwrap();
        assert_eq!(scaled.data, data);
    }

    #[test]
    fn max_abs_scaler_frequency_encoder_and_group_kfold() {
        let m = Matrix::new(3, 2, vec![-2.0, 0.0, 1.0, 5.0, 2.0, -10.0]).unwrap();
        let scaler = MaxAbsScaler::fit(&m).unwrap();
        let s = scaler.transform(&m).unwrap();
        assert!((s.data[0] + 1.0).abs() < 1e-12);
        assert!((s.data[5] + 1.0).abs() < 1e-12);

        let fe = FrequencyEncoder::fit(&[1, 1, 1, 2]).unwrap();
        let fvals = fe.transform(&[1, 2, 99]);
        assert!((fvals[0] - 0.75).abs() < 1e-12);
        assert!((fvals[1] - 0.25).abs() < 1e-12);
        assert!((fvals[2] - 0.0).abs() < 1e-12);

        let groups = vec![0, 0, 1, 1, 2, 2];
        let folds = GroupKFold::new(3).unwrap().split(&groups).unwrap();
        assert_eq!(folds.len(), 3);
        for (train, test) in folds {
            assert_eq!(test.len(), 2);
            assert_eq!(train.len(), 4);
            assert!(test.iter().all(|t| !train.contains(t)));
        }

        let le = LabelEncoder::fit(&["cat", "dog", "bird", "cat"]).unwrap();
        let encoded = le.transform(&["dog", "bird", "cat"]).unwrap();
        assert_eq!(encoded, vec![2, 0, 1]);
        assert_eq!(
            le.inverse_transform(&encoded).unwrap(),
            vec!["dog", "bird", "cat"]
        );
    }
}

/// Scales each feature by its maximum absolute value (`sklearn.preprocessing.MaxAbsScaler`).
///
/// # Examples
/// ```
/// use kalmar_core::Matrix;
/// use kalmar_pipeline::preprocess::MaxAbsScaler;
/// let x = Matrix::new(2, 1, vec![-2.0, 4.0]).unwrap();
/// let s = MaxAbsScaler::fit(&x).unwrap().transform(&x).unwrap();
/// assert_eq!(s.data, vec![-0.5, 1.0]);
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct MaxAbsScaler {
    pub max_abs: Vec<f64>,
}

impl MaxAbsScaler {
    pub fn fit(x: &Matrix) -> Result<Self> {
        if x.rows == 0 || x.cols == 0 {
            return Err(KalmarError::EmptyInput("x"));
        }
        let mut max_abs = vec![0.0_f64; x.cols];
        for r in 0..x.rows {
            let row = x.row(r);
            for (c, &v) in row.iter().enumerate() {
                max_abs[c] = max_abs[c].max(v.abs());
            }
        }
        Ok(Self { max_abs })
    }

    pub fn transform(&self, x: &Matrix) -> Result<Matrix> {
        if x.cols != self.max_abs.len() {
            return Err(KalmarError::LengthMismatch {
                expected: self.max_abs.len(),
                got: x.cols,
            });
        }
        let mut data = x.data.clone();
        for r in 0..x.rows {
            for (c, &scale) in self.max_abs.iter().enumerate() {
                let idx = r * x.cols + c;
                if scale > 0.0 {
                    data[idx] /= scale;
                }
            }
        }
        Matrix::new(x.rows, x.cols, data)
    }
}

/// Encodes integer categories as their relative frequency in the training set.
#[derive(Debug, Clone, PartialEq)]
pub struct FrequencyEncoder {
    pub frequencies: BTreeMap<usize, f64>,
}

impl FrequencyEncoder {
    pub fn fit(labels: &[usize]) -> Result<Self> {
        if labels.is_empty() {
            return Err(KalmarError::EmptyInput("labels"));
        }
        let mut counts: BTreeMap<usize, usize> = BTreeMap::new();
        for &lbl in labels {
            *counts.entry(lbl).or_insert(0) += 1;
        }
        let n = labels.len() as f64;
        let frequencies = counts.into_iter().map(|(k, v)| (k, v as f64 / n)).collect();
        Ok(Self { frequencies })
    }

    pub fn transform(&self, labels: &[usize]) -> Vec<f64> {
        labels
            .iter()
            .map(|lbl| *self.frequencies.get(lbl).unwrap_or(&0.0))
            .collect()
    }
}

/// Encodes string class labels as contiguous integers `0..n_classes`
/// (`sklearn.preprocessing.LabelEncoder`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LabelEncoder {
    pub classes: Vec<String>,
}

impl LabelEncoder {
    pub fn fit(labels: &[&str]) -> Result<Self> {
        if labels.is_empty() {
            return Err(KalmarError::EmptyInput("labels"));
        }
        let mut classes: Vec<String> = labels.iter().map(|s| (*s).to_string()).collect();
        classes.sort();
        classes.dedup();
        Ok(Self { classes })
    }

    pub fn transform(&self, labels: &[&str]) -> Result<Vec<usize>> {
        labels
            .iter()
            .map(|lbl| {
                self.classes.iter().position(|c| c == lbl).ok_or_else(|| {
                    KalmarError::InvalidParameter {
                        name: "labels",
                        reason: format!("unseen label: {lbl}"),
                    }
                })
            })
            .collect()
    }

    pub fn inverse_transform(&self, indices: &[usize]) -> Result<Vec<String>> {
        indices
            .iter()
            .map(|&idx| {
                self.classes
                    .get(idx)
                    .cloned()
                    .ok_or_else(|| KalmarError::InvalidParameter {
                        name: "indices",
                        reason: format!("label index out of bounds: {idx}"),
                    })
            })
            .collect()
    }
}

/// K-Fold iterator with non-overlapping groups (`sklearn.model_selection.GroupKFold`).
#[derive(Debug, Clone, Copy)]
pub struct GroupKFold {
    pub n_splits: usize,
}

impl GroupKFold {
    pub fn new(n_splits: usize) -> Result<Self> {
        if n_splits < 2 {
            return Err(KalmarError::InvalidParameter {
                name: "n_splits",
                reason: "must be >= 2".into(),
            });
        }
        Ok(Self { n_splits })
    }

    pub fn split(&self, groups: &[usize]) -> Result<Vec<(Vec<usize>, Vec<usize>)>> {
        let mut by_group: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for (i, &g) in groups.iter().enumerate() {
            by_group.entry(g).or_default().push(i);
        }
        if by_group.len() < self.n_splits {
            return Err(KalmarError::InvalidParameter {
                name: "groups",
                reason: "number of unique groups must be >= n_splits".into(),
            });
        }
        let mut group_order: Vec<(usize, Vec<usize>)> = by_group.into_iter().collect();
        group_order.sort_by_key(|(_, idxs)| std::cmp::Reverse(idxs.len()));

        let mut test_folds: Vec<Vec<usize>> = vec![Vec::new(); self.n_splits];
        for (_, idxs) in group_order {
            let target = test_folds
                .iter()
                .enumerate()
                .min_by_key(|(_, f)| f.len())
                .map(|(i, _)| i)
                .unwrap_or(0);
            test_folds[target].extend(idxs);
        }
        let mut out = Vec::with_capacity(self.n_splits);
        for test in test_folds {
            let train: Vec<usize> = (0..groups.len()).filter(|i| !test.contains(i)).collect();
            out.push((train, test));
        }
        Ok(out)
    }
}
