# kalmar-onnx

ONNX model contract and runtime bridge for **Kalmar**, wrapping any ONNX backend (`ort`, `tract`) as a `kalmar_core::Predictor<Matrix>`.

## Example

```rust
use kalmar_core::{Matrix, Predictor};
use kalmar_onnx::{OnnxMetadata, OnnxPredictor, OnnxRunner};

// Implement `OnnxRunner` for your runtime backend (`ort`, `tract`, etc.)
// and wrap it with `OnnxPredictor::new(runner)`.
```
