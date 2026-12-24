//! Core traits, errors, and lightweight data structures for Kalmar.

pub mod linalg;

use std::fmt;

/// Unified error type returned across Kalmar crates.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum KalmarError {
    /// Input slices had incompatible lengths.
    LengthMismatch { expected: usize, got: usize },
    /// Input slice or dataset was empty when at least one element was required.
    EmptyInput(&'static str),
    /// A parameter or value was outside its valid domain.
    InvalidParameter { name: &'static str, reason: String },
    /// An estimator was used before calling `fit`.
    NotFitted(&'static str),
}

impl fmt::Display for KalmarError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::LengthMismatch { expected, got } => {
                write!(f, "length mismatch: expected {expected}, got {got}")
            }
            Self::EmptyInput(ctx) => write!(f, "empty input: {ctx}"),
            Self::InvalidParameter { name, reason } => {
                write!(f, "invalid parameter `{name}`: {reason}")
            }
            Self::NotFitted(est) => write!(f, "estimator `{est}` must be fitted before use"),
        }
    }
}

impl std::error::Error for KalmarError {}

/// Convenience result alias for Kalmar operations.
pub type Result<T> = std::result::Result<T, KalmarError>;

/// Base trait for estimators that learn parameters from data.
pub trait Estimator<X, Y = ()> {
    type Fitted;

    fn fit(self, x: &X, y: &Y) -> Result<Self::Fitted>;
}

/// Trait for fitted transformers that map input data into a new representation.
pub trait Transformer<X> {
    type Output;

    fn transform(&self, x: &X) -> Result<Self::Output>;
}

/// Convenience trait combining `fit` and `transform` in a single call.
pub trait FitTransform<X, Y = ()>: Estimator<X, Y>
where
    Self::Fitted: Transformer<X>,
{
    fn fit_transform(self, x: &X, y: &Y) -> Result<<Self::Fitted as Transformer<X>>::Output>
    where
        Self: Sized,
    {
        let fitted = self.fit(x, y)?;
        fitted.transform(x)
    }
}

impl<E, X, Y> FitTransform<X, Y> for E
where
    E: Estimator<X, Y>,
    E::Fitted: Transformer<X>,
{
}

/// Trait for fitted models that produce point predictions.
pub trait Predictor<X> {
    type Output;

    fn predict(&self, x: &X) -> Result<Self::Output>;
}

/// Trait for fitted classifiers that output class probabilities.
pub trait ProbabilisticPredictor<X> {
    fn predict_proba(&self, x: &X) -> Result<Vec<Vec<f64>>>;
}

/// Lightweight row-major tabular matrix backed by a flat `Vec<f64>`.
#[derive(Debug, Clone, PartialEq)]
pub struct Matrix {
    pub rows: usize,
    pub cols: usize,
    pub data: Vec<f64>,
}

impl Matrix {
    /// Creates a row-major matrix, checking for dimension overflow and length mismatch.
    pub fn new(rows: usize, cols: usize, data: Vec<f64>) -> Result<Self> {
        let expected = rows
            .checked_mul(cols)
            .ok_or_else(|| KalmarError::InvalidParameter {
                name: "shape",
                reason: format!("dimensions overflow usize: {rows}x{cols}"),
            })?;
        if data.len() != expected {
            return Err(KalmarError::LengthMismatch {
                expected,
                got: data.len(),
            });
        }
        Ok(Self { rows, cols, data })
    }

    /// Builds a matrix from a slice of equal-length row slices.
    pub fn from_rows(rows: &[&[f64]]) -> Result<Self> {
        if rows.is_empty() {
            return Err(KalmarError::EmptyInput("rows"));
        }
        let cols = rows[0].len();
        let mut data = Vec::with_capacity(rows.len() * cols);
        for row in rows {
            if row.len() != cols {
                return Err(KalmarError::LengthMismatch {
                    expected: cols,
                    got: row.len(),
                });
            }
            data.extend_from_slice(row);
        }
        Self::new(rows.len(), cols, data)
    }

    pub fn shape(&self) -> (usize, usize) {
        (self.rows, self.cols)
    }

    pub fn row(&self, idx: usize) -> &[f64] {
        let start = idx * self.cols;
        &self.data[start..start + self.cols]
    }

    /// Returns a copy of column `idx`.
    pub fn col(&self, idx: usize) -> Result<Vec<f64>> {
        if idx >= self.cols {
            return Err(KalmarError::InvalidParameter {
                name: "idx",
                reason: format!("column index {idx} out of bounds for {} cols", self.cols),
            });
        }
        Ok((0..self.rows)
            .map(|r| self.data[r * self.cols + idx])
            .collect())
    }

    /// Returns the transposed matrix (`[rows, cols]` -> `[cols, rows]`).
    pub fn transpose(&self) -> Self {
        let mut data = vec![0.0; self.data.len()];
        for r in 0..self.rows {
            for c in 0..self.cols {
                data[c * self.rows + r] = self.data[r * self.cols + c];
            }
        }
        Self {
            rows: self.cols,
            cols: self.rows,
            data,
        }
    }
}

/// Tabular dataset pairing a feature [`Matrix`], target vector, and optional feature names.
#[derive(Debug, Clone, PartialEq)]
pub struct Dataset<Y> {
    pub x: Matrix,
    pub y: Vec<Y>,
    pub feature_names: Vec<String>,
}

impl<Y> Dataset<Y> {
    pub fn new(x: Matrix, y: Vec<Y>) -> Result<Self> {
        if x.rows != y.len() {
            return Err(KalmarError::LengthMismatch {
                expected: x.rows,
                got: y.len(),
            });
        }
        let feature_names = (0..x.cols).map(|i| format!("f{i}")).collect();
        Ok(Self {
            x,
            y,
            feature_names,
        })
    }

    pub fn with_feature_names(mut self, names: Vec<String>) -> Result<Self> {
        if names.len() != self.x.cols {
            return Err(KalmarError::LengthMismatch {
                expected: self.x.cols,
                got: names.len(),
            });
        }
        self.feature_names = names;
        Ok(self)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matrix_from_rows_col_and_transpose() {
        let m = Matrix::from_rows(&[&[1.0, 2.0, 3.0], &[4.0, 5.0, 6.0]]).unwrap();
        assert_eq!(m.shape(), (2, 3));
        assert_eq!(m.col(1).unwrap(), vec![2.0, 5.0]);
        let t = m.transpose();
        assert_eq!(t.shape(), (3, 2));
        assert_eq!(t.row(0), &[1.0, 4.0]);
    }

    #[test]
    fn matrix_new_rejects_overflow() {
        let err = Matrix::new(usize::MAX, 2, vec![]).unwrap_err();
        assert!(matches!(
            err,
            KalmarError::InvalidParameter { name: "shape", .. }
        ));
    }

    #[test]
    fn dataset_validates_lengths_and_feature_names() {
        let x = Matrix::new(2, 2, vec![1.0, 2.0, 3.0, 4.0]).unwrap();
        let ds = Dataset::new(x, vec![0, 1])
            .unwrap()
            .with_feature_names(vec!["age".into(), "income".into()])
            .unwrap();
        assert_eq!(ds.feature_names, vec!["age", "income"]);
    }
}
