# Changelog

All crates in this repository share one version number.

## 0.2.0 (2026-12-23)

### Breaking changes

- `kalmar-tensor`: the autograd tape records tensors instead of single numbers.
  - `Tape::var` takes a `Tensor`. Use `Tensor::scalar(2.0)` for a number.
  - Operations that can fail because of the shapes, such as `add` and `mul`, return a `Result`.
  - `Tape::backward` returns `Result<Gradients>`. Read a gradient with `Gradients::get`.
  - `Linear` holds handles into `Params` instead of its own weights.
  - `cross_entropy` no longer caps the loss for very unlikely targets.

### Added

- `kalmar-tensor` trains neural networks: `Params`, `Mlp`, `Optimizer::apply`, broadcasting, and matrix products in the tape. Results match PyTorch.
- `kalmar` includes every other Kalmar crate. Before, `ml`, `tensor`, `opt`, `xai` and `track` were missing.
- New crates `kalmar-io` (CSV), `kalmar-text` (tokens, text chunks, BM25 search), `kalmar-ts` (time series smoothing, forecasts and anomalies) and `kalmar-notebook` (reads Markdown notebooks, and helpers for Rust notebooks).
- `kalmar-tensor`: `batch_matmul`, `permute`, `broadcast_to`, `softmax_axis`, `slice_axis`, multi-head attention and `.npy` files.
- `kalmar_core::linalg`: matrix products and other kernels that use SIMD instructions.
- `benchmarks/compare.py` compares results and speed with scikit-learn and PyTorch.

### Changed

- Linear, ridge and logistic regression, k-NN, and neural network training are faster than scikit-learn and PyTorch in that benchmark.

### Fixed

- `LinearRegression` could give a constant column a weight other than 0 when the table was long.
- `LogisticRegression` loses no precision when the classes separate perfectly.
