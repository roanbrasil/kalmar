//! Pipelines, feature scalers, and cross-validation splitters.

pub mod preprocess;

use kalmar_core::{Estimator, KalmarError, Matrix, Result, Transformer};

/// Standardizes each feature column to zero mean and unit variance. A constant column is only
/// centered.
#[derive(Debug, Clone, Default)]
pub struct StandardScaler;

/// Fitted parameters for [`StandardScaler`].
#[derive(Debug, Clone, PartialEq)]
pub struct FittedStandardScaler {
    pub means: Vec<f64>,
    pub stds: Vec<f64>,
}

impl Estimator<Matrix, ()> for StandardScaler {
    type Fitted = FittedStandardScaler;

    fn fit(self, x: &Matrix, _y: &()) -> Result<Self::Fitted> {
        if x.rows == 0 || x.cols == 0 {
            return Err(KalmarError::EmptyInput("matrix"));
        }
        let mut means = vec![0.0; x.cols];
        for r in 0..x.rows {
            let row = x.row(r);
            for c in 0..x.cols {
                means[c] += row[c];
            }
        }
        for m in &mut means {
            *m /= x.rows as f64;
        }
        let mut stds = vec![0.0; x.cols];
        for r in 0..x.rows {
            let row = x.row(r);
            for c in 0..x.cols {
                let d = row[c] - means[c];
                stds[c] += d * d;
            }
        }
        let n = x.rows as f64;
        for (s, mean) in stds.iter_mut().zip(&means) {
            let var = *s / n;
            // The rounding error that a constant column can show, as in scikit-learn.
            let rounding = n * f64::EPSILON * var + (n * mean * f64::EPSILON).powi(2);
            *s = if var <= rounding { 0.0 } else { var.sqrt() };
        }
        Ok(FittedStandardScaler { means, stds })
    }
}

impl Transformer<Matrix> for FittedStandardScaler {
    type Output = Matrix;

    fn transform(&self, x: &Matrix) -> Result<Self::Output> {
        if x.cols != self.means.len() {
            return Err(KalmarError::LengthMismatch {
                expected: self.means.len(),
                got: x.cols,
            });
        }
        let mut out = Vec::with_capacity(x.data.len());
        for r in 0..x.rows {
            let row = x.row(r);
            for c in 0..x.cols {
                let s = if self.stds[c] == 0.0 {
                    1.0
                } else {
                    self.stds[c]
                };
                out.push((row[c] - self.means[c]) / s);
            }
        }
        Matrix::new(x.rows, x.cols, out)
    }
}

/// Scales each feature column into `[0.0, 1.0]`.
#[derive(Debug, Clone, Default)]
pub struct MinMaxScaler;

/// Fitted parameters for [`MinMaxScaler`].
#[derive(Debug, Clone, PartialEq)]
pub struct FittedMinMaxScaler {
    pub mins: Vec<f64>,
    pub maxs: Vec<f64>,
}

impl Estimator<Matrix, ()> for MinMaxScaler {
    type Fitted = FittedMinMaxScaler;

    fn fit(self, x: &Matrix, _y: &()) -> Result<Self::Fitted> {
        if x.rows == 0 || x.cols == 0 {
            return Err(KalmarError::EmptyInput("matrix"));
        }
        let mut mins = x.row(0).to_vec();
        let mut maxs = x.row(0).to_vec();
        for r in 1..x.rows {
            let row = x.row(r);
            for c in 0..x.cols {
                if row[c] < mins[c] {
                    mins[c] = row[c];
                }
                if row[c] > maxs[c] {
                    maxs[c] = row[c];
                }
            }
        }
        Ok(FittedMinMaxScaler { mins, maxs })
    }
}

impl Transformer<Matrix> for FittedMinMaxScaler {
    type Output = Matrix;

    fn transform(&self, x: &Matrix) -> Result<Self::Output> {
        if x.cols != self.mins.len() {
            return Err(KalmarError::LengthMismatch {
                expected: self.mins.len(),
                got: x.cols,
            });
        }
        let mut out = Vec::with_capacity(x.data.len());
        for r in 0..x.rows {
            let row = x.row(r);
            for c in 0..x.cols {
                let span = self.maxs[c] - self.mins[c];
                out.push(if span == 0.0 {
                    0.0
                } else {
                    (row[c] - self.mins[c]) / span
                });
            }
        }
        Matrix::new(x.rows, x.cols, out)
    }
}

/// Deterministic K-Fold cross-validation splitter returning `(train_indices, test_indices)`.
#[derive(Debug, Clone, Copy)]
pub struct KFold {
    pub n_splits: usize,
}

impl KFold {
    pub fn new(n_splits: usize) -> Result<Self> {
        if n_splits < 2 {
            return Err(KalmarError::InvalidParameter {
                name: "n_splits",
                reason: "must be at least 2".into(),
            });
        }
        Ok(Self { n_splits })
    }

    pub fn split(&self, n_samples: usize) -> Result<Vec<(Vec<usize>, Vec<usize>)>> {
        if n_samples < self.n_splits {
            return Err(KalmarError::InvalidParameter {
                name: "n_samples",
                reason: "must be >= n_splits".into(),
            });
        }
        let mut folds = Vec::with_capacity(self.n_splits);
        let base = n_samples / self.n_splits;
        let rem = n_samples % self.n_splits;
        let mut start = 0;
        for f in 0..self.n_splits {
            let len = base + usize::from(f < rem);
            let end = start + len;
            let test: Vec<usize> = (start..end).collect();
            let train: Vec<usize> = (0..start).chain(end..n_samples).collect();
            folds.push((train, test));
            start = end;
        }
        Ok(folds)
    }
}

/// Composable chain of fitted [`Transformer<Matrix, Output = Matrix>`] steps.
#[derive(Default)]
pub struct TransformPipeline {
    steps: Vec<Box<dyn Transformer<Matrix, Output = Matrix>>>,
}

impl TransformPipeline {
    pub fn new() -> Self {
        Self::default()
    }

    /// Appends a fitted transformer step to the pipeline.
    pub fn push<T>(mut self, step: T) -> Self
    where
        T: Transformer<Matrix, Output = Matrix> + 'static,
    {
        self.steps.push(Box::new(step));
        self
    }

    pub fn len(&self) -> usize {
        self.steps.len()
    }

    pub fn is_empty(&self) -> bool {
        self.steps.is_empty()
    }
}

impl Transformer<Matrix> for TransformPipeline {
    type Output = Matrix;

    fn transform(&self, x: &Matrix) -> Result<Self::Output> {
        let mut current = x.clone();
        for step in &self.steps {
            current = step.transform(&current)?;
        }
        Ok(current)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn standard_scaler_zero_mean() {
        let m = Matrix::new(4, 1, vec![1.0, 2.0, 3.0, 4.0]).unwrap();
        let fitted = StandardScaler.fit(&m, &()).unwrap();
        let scaled = fitted.transform(&m).unwrap();
        let mean = scaled.data.iter().sum::<f64>() / scaled.data.len() as f64;
        assert!(mean.abs() < 1e-12);
    }

    #[test]
    fn minmax_scaler_unit_range() {
        let m = Matrix::new(3, 1, vec![10.0, 20.0, 30.0]).unwrap();
        let fitted = MinMaxScaler.fit(&m, &()).unwrap();
        let scaled = fitted.transform(&m).unwrap();
        assert!((scaled.data[0] - 0.0).abs() < 1e-12);
        assert!((scaled.data[1] - 0.5).abs() < 1e-12);
        assert!((scaled.data[2] - 1.0).abs() < 1e-12);
    }

    #[test]
    fn kfold_partitions_all_indices() {
        let kf = KFold::new(3).unwrap();
        let folds = kf.split(10).unwrap();
        assert_eq!(folds.len(), 3);
        let mut seen = Vec::new();
        for (train, test) in folds {
            assert_eq!(train.len() + test.len(), 10);
            seen.extend(test);
        }
        seen.sort();
        assert_eq!(seen, (0..10).collect::<Vec<_>>());
    }

    #[test]
    fn transform_pipeline_chains_steps() {
        let m = Matrix::new(3, 1, vec![10.0, 20.0, 30.0]).unwrap();
        let mm = MinMaxScaler.fit(&m, &()).unwrap();
        let after_mm = mm.transform(&m).unwrap();
        let std = StandardScaler.fit(&after_mm, &()).unwrap();

        let pipe = TransformPipeline::new().push(mm).push(std);
        assert_eq!(pipe.len(), 2);
        let out = pipe.transform(&m).unwrap();
        let mean = out.data.iter().sum::<f64>() / out.data.len() as f64;
        assert!(mean.abs() < 1e-12);
    }

    #[test]
    fn standard_scaler_only_centers_constant_columns() {
        for rows in [10, 1000] {
            let x = Matrix::new(rows, 1, vec![0.1; rows]).unwrap();
            let fitted = StandardScaler.fit(&x, &()).unwrap();
            let new = Matrix::new(2, 1, vec![0.1, 0.2]).unwrap();
            let out = fitted.transform(&new).unwrap().data;
            assert!(out[0].abs() < 1e-12, "{rows}: {out:?}");
            assert!((out[1] - 0.1).abs() < 1e-12, "{rows}: {out:?}");
        }
        // A small spread that is real still counts.
        let x = Matrix::new(2, 1, vec![1.0, 1.0 + 1e-9]).unwrap();
        let out = StandardScaler.fit(&x, &()).unwrap().transform(&x).unwrap();
        assert!((out.data[1] - 1.0).abs() < 1e-6);
    }
}
