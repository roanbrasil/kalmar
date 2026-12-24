//! ONNX model contract and runtime bridge for Kalmar.
//!
//! Defines [`OnnxMetadata`] and [`OnnxRunner`] so Python-trained `.onnx` models
//! can be integrated behind [`kalmar_core::Predictor`].

use kalmar_core::{KalmarError, Matrix, Predictor, Result};
#[cfg(feature = "tract")]
mod tract;
#[cfg(feature = "tract")]
pub use tract::{OnnxGraph, TractRunner};
#[cfg(feature = "tract")]
pub use tract_onnx::prelude::Tensor as OnnxTensor;

/// Lightweight metadata describing an ONNX model's input/output schema.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OnnxMetadata {
    pub path: String,
    pub input_name: String,
    pub output_name: String,
    pub n_features: usize,
}

/// Trait implemented by ONNX execution backends (e.g. `ort`, `tract`).
pub trait OnnxRunner {
    fn metadata(&self) -> &OnnxMetadata;
    fn run_batch(&self, input: &Matrix) -> Result<Vec<f64>>;
}

/// Adapter wrapping any [`OnnxRunner`] as a [`kalmar_core::Predictor`].
pub struct OnnxPredictor<R: OnnxRunner> {
    runner: R,
}

impl<R: OnnxRunner> OnnxPredictor<R> {
    pub fn new(runner: R) -> Self {
        Self { runner }
    }

    pub fn metadata(&self) -> &OnnxMetadata {
        self.runner.metadata()
    }
}

impl<R: OnnxRunner> Predictor<Matrix> for OnnxPredictor<R> {
    type Output = Vec<f64>;

    fn predict(&self, x: &Matrix) -> Result<Self::Output> {
        let expected = self.runner.metadata().n_features;
        if x.cols != expected {
            return Err(KalmarError::LengthMismatch {
                expected,
                got: x.cols,
            });
        }
        self.runner.run_batch(x)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct MockRunner {
        meta: OnnxMetadata,
    }

    impl OnnxRunner for MockRunner {
        fn metadata(&self) -> &OnnxMetadata {
            &self.meta
        }

        fn run_batch(&self, input: &Matrix) -> Result<Vec<f64>> {
            Ok((0..input.rows)
                .map(|r| input.row(r).iter().sum::<f64>())
                .collect())
        }
    }

    #[test]
    fn onnx_predictor_validates_schema_and_runs_batch() {
        let runner = MockRunner {
            meta: OnnxMetadata {
                path: "model.onnx".into(),
                input_name: "input".into(),
                output_name: "output".into(),
                n_features: 2,
            },
        };
        let pred = OnnxPredictor::new(runner);
        let x = Matrix::new(2, 2, vec![1.0, 2.0, 3.0, 4.0]).unwrap();
        assert_eq!(pred.predict(&x).unwrap(), vec![3.0, 7.0]);

        let bad = Matrix::new(1, 3, vec![1.0, 2.0, 3.0]).unwrap();
        assert!(pred.predict(&bad).is_err());
    }
}
