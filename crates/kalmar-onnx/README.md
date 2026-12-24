# kalmar-onnx

ONNX model contract and runtime bridge for **Kalmar**, wrapping any ONNX backend (`ort`, `tract`) as a `kalmar_core::Predictor<Matrix>`.

## Example

```rust
use kalmar_core::{Matrix, Predictor};
use kalmar_onnx::{OnnxMetadata, OnnxPredictor, OnnxRunner};

// Implement `OnnxRunner` for your runtime backend (`ort`, `tract`, etc.)
// and wrap it with `OnnxPredictor::new(runner)`.
```

## Run a model with tract

Enable the optional `tract` feature. The runtime is Rust and the optimized graph is reused across predictions. Use trusted ONNX files with operators supported by tract, one f32 or f64 input shaped [batch, features] with a fixed feature count, and a floating output shaped [batch] or [batch, 1]. The predictor validates feature counts, fixed batch sizes and non-finite inputs.

```rust
use kalmar_core::{Matrix, Predictor};
use kalmar_onnx::{OnnxPredictor, TractRunner};

let model = OnnxPredictor::new(TractRunner::load("tests/data/linear.onnx")?);
let data = Matrix::new(2, 2, vec![1., 2., 3., -1.])?;
assert_eq!(model.predict(&data)?, vec![-3., 10.]);
# Ok::<(), kalmar_core::KalmarError>(())
```

Run `cargo test -p kalmar-onnx --features tract`. The fixtures use a scikit-learn linear regression exported with ONNX MatMul and Add. From this crate, `python3 tests/data/generate.py` regenerates the files using NumPy, scikit-learn and onnx. Tests use the checked-in files and do not require Python.
