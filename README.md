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
let model = LinearRegression.fit(&x, &y)?;
let preds = model.predict(&Matrix::new(1, 1, vec![5.0])?)?;
```

## Crates

| Crate | Purpose | crates.io |
| :--- | :--- | :--- |
| [`kalmar`](crates/kalmar) | Umbrella crate re-exporting modules behind feature flags | ✅ `v0.1.0` |
| [`kalmar-core`](crates/kalmar-core) | `Estimator`, `Transformer`, `Predictor`, `Matrix`, `KalmarError` | ✅ `v0.1.0` |
| [`kalmar-metrics`](crates/kalmar-metrics) | Classification, regression, `roc_auc`, `average_precision`, `log_loss`, `brier_score`, `expected_calibration_error`, ranking (`mrr`, `ndcg_at_k`, `precision_at_k`, `recall_at_k`), clustering (`silhouette_score`, `davies_bouldin_score`) | ✅ `v0.1.0` |
| [`kalmar-stats`](crates/kalmar-stats) | Correlations, hypothesis tests (`t_test_ind`, `t_test_paired`, `anova`, `chi2_independence`, `mann_whitney_u`, `ks_2samp`), drift (`psi`, `js_divergence`, `wasserstein_1d`), time series (`exponential_smoothing`, `seasonal_decompose`), `math` (`cosine_similarity`, `quantile`, `iqr`, `welch_t_stat`) | ✅ `v0.1.0` |
| [`kalmar-pipeline`](crates/kalmar-pipeline) | `StandardScaler`, `MinMaxScaler`, `KFold`, `SimpleImputer`, `OneHotEncoder`, `StratifiedKFold` | ✅ `v0.1.0` |
| [`kalmar-viz`](crates/kalmar-viz) | Declarative Vega-Lite v5 JSON chart specs for HTML & AIDE Studio | ✅ `v0.1.0` |
| [`kalmar-xai`](crates/kalmar-xai) | Permutation importance & partial dependence | ✅ `v0.1.0` |
| [`kalmar-ml`](crates/kalmar-ml) | 23 algorithms: linear, logistic, trees, ensembles, clustering, PCA, semi-supervised, online, bandits, causal & conformal | ✅ `v0.1.0` |
| [`kalmar-tensor`](crates/kalmar-tensor) | Dense `Tensor` with broadcasting, tensor autograd (`autograd::Tape`), and `nn::{Linear, Mlp, Params, Adam, Optimizer}` to train networks | ✅ `v0.1.0` |
| [`kalmar-opt`](crates/kalmar-opt) | `GridSearch` & `RandomSearch` HPO | ✅ `v0.1.0` |
| [`kalmar-track`](crates/kalmar-track) | Local-first experiment tracking & model registry | ✅ `v0.1.0` |

## Benchmarks

`python benchmarks/compare.py` runs Kalmar, scikit-learn and PyTorch on the same data, checks that the results agree, and compares the time to fit. Both sides use one thread and 64-bit floats.

| Model | Kalmar | Reference | Speed | Largest difference | Same result |
| :--- | ---: | ---: | ---: | ---: | :---: |
| LinearRegression | 3.32 ms | 2.42 ms | 0.7x | 9e-16 | yes |
| Ridge | 3.68 ms | 1.32 ms | 0.4x | 6e-15 | yes |
| LogisticRegression | 769.12 ms | 44.81 ms | 0.1x | 1e-10 | yes |
| GaussianNB | 1.16 ms | 3.32 ms | 2.9x | 4e-16 | yes |
| KNeighborsClassifier | 317.78 ms | 104.47 ms | 0.3x | 0e+00 | yes |
| DecisionTreeClassifier | 29.37 ms | 163.34 ms | 5.6x | 0e+00 | yes |
| DecisionTreeRegressor | 17.72 ms | 201.60 ms | 11.4x | 2e-16 | yes |
| GradientBoostingRegressor | 95.31 ms | 1259.73 ms | 13.2x | 1e-16 | yes |
| RandomForestClassifier | 435.10 ms | 1450.76 ms | 3.3x | 5e-03 | yes |
| MLP training (PyTorch) | 16.93 ms | 66.87 ms | 3.9x | 2e-15 | yes |

Measured on an Intel i9-11900K with other programs running, so read the speed as approximate. The random generators of the forests differ, so that row compares accuracy.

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
