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
    pub fn new(rows: usize, cols: usize, data: Vec<f64>) -> Result<Self> {
        let expected = rows * cols;
        if data.len() != expected {
            return Err(KalmarError::LengthMismatch {
                expected,
                got: data.len(),
            });
        }
        Ok(Self { rows, cols, data })
    }

    pub fn row(&self, idx: usize) -> &[f64] {
        let start = idx * self.cols;
        &self.data[start..start + self.cols]
    }
}
