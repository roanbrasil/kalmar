//! Pure Rust inference for ONNX regressors with a single rank-two input.
use super::{KalmarError, Matrix, OnnxMetadata, OnnxRunner, Result};
use std::path::Path;
use tract_onnx::prelude::*;

fn invalid(reason: impl ToString) -> KalmarError {
    KalmarError::InvalidParameter {
        name: "onnx",
        reason: reason.to_string(),
    }
}

/// A reusable optimized ONNX plan. Accepts f32 or f64 data and returns one scalar per row.
pub struct TractRunner {
    meta: OnnxMetadata,
    plan: TypedRunnableModel<TypedModel>,
    batch: Option<usize>,
    dtype: DatumType,
}
impl TractRunner {
    /// Load a trusted ONNX file. A symbolic batch dimension is allowed.
    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let model = tract_onnx::onnx().model_for_path(path).map_err(invalid)?;
        let ([input], [output]) = (
            model.input_outlets().map_err(invalid)?,
            model.output_outlets().map_err(invalid)?,
        ) else {
            return Err(invalid("expected one input and one output"));
        };
        let label = |out: OutletId| {
            model
                .outlet_label(out)
                .unwrap_or(&model.node(out.node).name)
                .to_owned()
        };
        let (input_name, output_name) = (label(*input), label(*output));
        let model = model.into_optimized().map_err(invalid)?;
        let input = model.input_fact(0).map_err(invalid)?;
        let dtype = input.datum_type;
        let [batch, width] = input.shape.dims() else {
            return Err(invalid("expected [batch, features]"));
        };
        if !matches!(dtype, DatumType::F32 | DatumType::F64) {
            return Err(invalid("expected f32 or f64 input"));
        }
        let n_features = width
            .as_i64()
            .and_then(|n| usize::try_from(n).ok())
            .filter(|&n| n > 0)
            .ok_or_else(|| invalid("a fixed positive feature count is required"))?;
        let batch = batch
            .as_i64()
            .map(usize::try_from)
            .transpose()
            .map_err(invalid)?;
        let out = model.output_fact(0).map_err(invalid)?;
        if !matches!(out.datum_type, DatumType::F32 | DatumType::F64)
            || !(matches!(out.shape.dims(), [_])
                || matches!(out.shape.dims(),[_,d] if d.as_i64()==Some(1)))
        {
            return Err(invalid("expected f32 or f64 output [batch] or [batch, 1]"));
        }
        Ok(Self {
            meta: OnnxMetadata {
                path: path.to_string_lossy().into_owned(),
                input_name,
                output_name,
                n_features,
            },
            plan: model.into_runnable().map_err(invalid)?,
            batch,
            dtype,
        })
    }
}
impl OnnxRunner for TractRunner {
    fn metadata(&self) -> &OnnxMetadata {
        &self.meta
    }
    fn run_batch(&self, x: &Matrix) -> Result<Vec<f64>> {
        if x.cols != self.meta.n_features {
            return Err(KalmarError::LengthMismatch {
                expected: self.meta.n_features,
                got: x.cols,
            });
        }
        if x.rows.checked_mul(x.cols) != Some(x.data.len())
            || self.batch.is_some_and(|n| n != x.rows)
        {
            return Err(invalid("invalid batch or matrix length"));
        }
        if x.rows == 0 {
            return Ok(Vec::new());
        }
        let shape = [x.rows, x.cols];
        let tensor = if self.dtype == DatumType::F32 {
            let values: Vec<_> = x.data.iter().map(|&v| v as f32).collect();
            if values.iter().any(|v| !v.is_finite()) {
                return Err(invalid("input outside finite f32 range"));
            }
            Tensor::from_shape(&shape, &values)
        } else {
            if x.data.iter().any(|v| !v.is_finite()) {
                return Err(invalid("input outside finite f64 range"));
            }
            Tensor::from_shape(&shape, &x.data)
        }
        .map_err(invalid)?;
        let outputs = self.plan.run(tvec!(tensor.into())).map_err(invalid)?;
        let out = &outputs[0];
        if out.len() != x.rows {
            return Err(invalid("expected one prediction per row"));
        }
        if out.datum_type() == DatumType::F32 {
            Ok(out
                .as_slice::<f32>()
                .map_err(invalid)?
                .iter()
                .copied()
                .map(f64::from)
                .collect())
        } else {
            Ok(out.as_slice::<f64>().map_err(invalid)?.to_vec())
        }
    }
}

/// Reusable graph for trusted neural networks with named inputs and outputs.
/// Tensors retain their native shape and datum type (including token IDs).
pub struct OnnxGraph {
    inputs: Vec<String>,
    outputs: Vec<String>,
    plan: TypedRunnableModel<TypedModel>,
}
impl OnnxGraph {
    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        let model = tract_onnx::onnx().model_for_path(path).map_err(invalid)?;
        let names = |ports: &[OutletId]| -> Result<Vec<String>> {
            let mut names = vec![];
            for port in ports {
                let name = model
                    .outlet_label(*port)
                    .unwrap_or(&model.node(port.node).name)
                    .to_owned();
                if names.contains(&name) {
                    return Err(invalid("ambiguous graph port"));
                }
                names.push(name);
            }
            Ok(names)
        };
        let inputs = names(model.input_outlets().map_err(invalid)?)?;
        let outputs = names(model.output_outlets().map_err(invalid)?)?;
        let plan = model
            .into_optimized()
            .map_err(invalid)?
            .into_runnable()
            .map_err(invalid)?;
        Ok(Self {
            inputs,
            outputs,
            plan,
        })
    }
    pub fn inputs(&self) -> &[String] {
        &self.inputs
    }
    pub fn outputs(&self) -> &[String] {
        &self.outputs
    }
    pub fn run(
        &self,
        mut tensors: std::collections::BTreeMap<String, Tensor>,
    ) -> Result<std::collections::BTreeMap<String, Tensor>> {
        if tensors.len() != self.inputs.len() {
            return Err(invalid("incorrect input count"));
        }
        let mut args = tvec![];
        for name in &self.inputs {
            let tensor = tensors
                .remove(name)
                .ok_or_else(|| invalid(format!("missing input {name}")))?;
            args.push(tensor.into_tvalue());
        }
        let values = self.plan.run(args).map_err(invalid)?;
        Ok(self
            .outputs
            .iter()
            .cloned()
            .zip(values.into_iter().map(|v| v.into_tensor()))
            .collect())
    }
}
