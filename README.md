<p align="center">
  <img src="assets/kalmar-logo.png" width="420" alt="Kalmar logo"/>
</p>

<p align="center">
  <strong>The missing middle of the Rust AI/ML stack</strong> — metrics, stats, classical ML, tensors, autograd, pipelines, XAI, HPO, experiment tracking & Vega-Lite charts in pure Rust.
</p>

<p align="center">
  <a href="https://crates.io/crates/kalmar"><img src="https://img.shields.io/crates/v/kalmar.svg" alt="crates.io"/></a>
  <a href="docs/tutorials/getting-started.md"><strong>Tutorial</strong></a> ·
  <a href="samples/README.md"><strong>Samples</strong></a> ·
  <a href="https://github.com/roanbrasil/kalmar/releases/tag/v0.1.0"><strong>Release v0.1.0</strong></a>
</p>

## Quick Start

```bash
cargo add kalmar
```

```rust
use kalmar_core::{Estimator, Matrix, Predictor};
use kalmar_ml::LinearRegression;

let x = Matrix::new(4, 1, vec![1.0, 2.0, 3.0, 4.0])?;
let y = vec![3.0, 5.0, 7.0, 9.0];
let model = LinearRegression { lr: 0.05, epochs: 2000 }.fit(&x, &y)?;
let preds = model.predict(&Matrix::new(1, 1, vec![5.0])?)?;
```

## Crates (11 crates · 51 tests passing · 0 clippy warnings)

| Crate | Purpose | crates.io |
| :--- | :--- | :--- |
| [`kalmar`](crates/kalmar) | Umbrella crate re-exporting modules behind feature flags | ✅ `v0.1.0` |
| [`kalmar-core`](crates/kalmar-core) | `Estimator`, `Transformer`, `Predictor`, `Matrix`, `KalmarError` | ✅ `v0.1.0` |
| [`kalmar-metrics`](crates/kalmar-metrics) | Classification, regression, `roc_auc`, `log_loss`, `brier_score`, `mrr`, `ndcg_at_k` | ✅ `v0.1.0` |
| [`kalmar-stats`](crates/kalmar-stats) | Stats, correlations, drift (`psi`, `js_divergence`), `math` (`cosine_similarity`, `quantile`, `iqr`, `welch_t_stat`) | ✅ `v0.1.0` |
| [`kalmar-pipeline`](crates/kalmar-pipeline) | `StandardScaler`, `MinMaxScaler`, `KFold`, `SimpleImputer`, `OneHotEncoder`, `StratifiedKFold` | ✅ `v0.1.0` |
| [`kalmar-viz`](crates/kalmar-viz) | Declarative Vega-Lite v5 JSON chart specs for HTML & AIDE Studio | ✅ `v0.1.0` |
| [`kalmar-xai`](crates/kalmar-xai) | Permutation importance & partial dependence | ✅ `v0.1.0` |
| [`kalmar-ml`](crates/kalmar-ml) | 22 algorithms: linear, trees, ensembles, clustering, PCA, semi-supervised, online, bandits, causal & conformal | ⏳ queued |
| [`kalmar-tensor`](crates/kalmar-tensor) | Dense `Tensor`, `matmul`, `autograd::Tape`, `nn::{softmax, cross_entropy, Linear, Adam, Optimizer}` | ⏳ queued |
| [`kalmar-opt`](crates/kalmar-opt) | `GridSearch` & `RandomSearch` HPO | ⏳ queued |
| [`kalmar-track`](crates/kalmar-track) | Local-first experiment tracking & model registry | ⏳ queued |

## Verify locally

```bash
cargo test --workspace
cargo clippy --workspace --all-targets -- -D warnings
```

## Before you push

CI runs `cargo fmt --check`, `clippy -D warnings` and the tests. To run the first two before each push:

```bash
git config core.hooksPath .githooks
```

## License

Licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or [MIT license](LICENSE-MIT), at your option.
