# Changelog

All crates in this repository share one version number.

## Unreleased

- `KMeans` updates its centroids before it can stop, and `KMeans` and `GaussianMixture` start from the first distinct rows. Data that begins with repeated rows, or `k = 1`, gave wrong clusters.
- `PCA` uses a direct symmetric eigenvalue solver. Components are orthonormal and ordered by variance, and the largest entry of each one is positive, so signs can differ from earlier versions. `max_iters` now limits the sweeps of the solver.
- `Lasso` and `ElasticNet` return an error when the fit diverges instead of a model that predicts `NaN`.
- `from_npy_bytes` loads arrays in Fortran order correctly. The values were in the wrong places before.
- `StratifiedKFold` balances the sizes of the folds and returns an error when every class has fewer rows than folds. **Fold assignments change** for the same labels.
- `StandardScaler` and `RobustScaler` only center a column without spread. New values in such a column are no longer 0 or huge.
- `Tracker::best_run` ignores runs whose metric is `NaN`, and `Tracker::leaderboard` lists them last.

- Optional CUDA 13 support in kalmar-llm keeps FP32 projection weights on one GPU and runs linear layers with cuBLAS.

- Rustbook streams local dense Llama, Qwen2 and Qwen3 completions with a Rust CPU decoder, incremental SafeTensors reads and cancellation.

- The tensor-v2 worker distributes all six projection matrices and tied vocabulary weights. Rustbook exports portable Kalmar SafeTensors weights, imports F32, F16 and BF16, and previews headers locally.

- Tensor parallel inference splits the tied embedding and output projection across NCCL ranks for one generated sequence. Rustbook reports each rank’s row range and parameter count.

- Batch generation streams up to 16 prompts on CPU or across up to four SSH CUDA hosts, with per-row errors and cancellation.

- Rustbook keeps up to four SSH decoder connections and shows request sizes. Optional decoder-v4 workers reuse weights and accept one-byte repeat requests.

- CUDA decoding now splits attention over four warps. The worker protocol is unchanged. Rebuild the PTX to use the new reduction.

- Rustbook can train with 16-token windows and compare local CPU generation with two CUDA runs on a selected SSH host.
- The new `decoder-v3` worker runs four warps, caches prompt projections across requests and reports timing and CUDA memory. See the [installation guide](notebook/README.md#generate-on-a-remote-cuda-device).
- Four-token training and older checkpoints remain supported.

## 0.3.0 (2026-12-26)

### Training and inference

- Run dense AdamW training in GPU memory with cuBLAS mini-batches, FP32 accumulation and optional FP16 or BF16 operands.
- Control loss scaling, gradient accumulation, clipping, learning rates and early stopping. Save Adam state and resume on another device.
- Train a small causal decoder on one CUDA node or use NCCL across nodes. Select one, two or four attention heads, use byte-pair encoding for UTF-8 files and preview the next token with cached keys and values.
- Read Parquet and NPZ data and run ONNX models through optional features.

### Rustbook

- Edit Rust and Markdown cells, inspect tensors, save snapshots and switch between local CPU and CUDA kernels.
- Monitor remote GPU utilization and temperature. Select hosts explicitly before sending training windows.
- Try the [updated samples](samples/README.md) and the [Rustbook guide](notebook/README.md).

### Upgrade

- All 22 workspace packages use 0.3.0. Rebuild the server, kernel caches and CUDA workers together. The dense worker uses the `dense-v2` wire protocol.
- Install the distributed decoder under `decoder-v2`. Keep the previous helper for existing sessions. The new decoder checkpoint stores tokenized data and optimizer state on the coordinator.
- The native `.irstnb` document schema stays at version 1. Exported notebooks exclude session checkpoints.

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
