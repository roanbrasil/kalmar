//! Input validation shared by the estimators.

use kalmar_core::linalg::all_finite;
use kalmar_core::{KalmarError, Matrix, Result};

/// Checks a training matrix against its number of targets.
pub(crate) fn training_input(x: &Matrix, n_targets: usize) -> Result<()> {
    if x.rows == 0 || x.cols == 0 {
        return Err(KalmarError::EmptyInput("x"));
    }
    if x.rows != n_targets {
        return Err(KalmarError::LengthMismatch {
            expected: x.rows,
            got: n_targets,
        });
    }
    finite("x", &x.data)
}

pub(crate) fn finite(name: &'static str, values: &[f64]) -> Result<()> {
    if !all_finite(values) {
        return Err(KalmarError::InvalidParameter {
            name,
            reason: "values must be finite".into(),
        });
    }
    Ok(())
}

pub(crate) fn n_features(x: &Matrix, expected: usize) -> Result<()> {
    if x.cols != expected {
        return Err(KalmarError::LengthMismatch {
            expected,
            got: x.cols,
        });
    }
    Ok(())
}
