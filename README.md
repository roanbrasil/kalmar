<p align="center">
  <img src="assets/kalmar-logo.png" width="420" alt="Kalmar logo"/>
</p>

<p align="center">
  <strong>The missing middle of the Rust AI/ML stack</strong> — metrics, stats, classical ML, tensors, autograd, pipelines, XAI, HPO, experiment tracking & Vega-Lite charts in pure Rust.
</p>

<p align="center">
  <a href="https://crates.io/crates/kalmar"><img src="https://img.shields.io/crates/v/kalmar.svg" alt="crates.io"/></a>
  <a href="docs/tutorials/getting-started.md"><strong>Tutorial</strong></a> ·
  <a href="notebook/README.md"><strong>Kalmar Saturn Rustbook</strong></a> ·
  <a href="samples/README.md"><strong>Samples</strong></a> ·
  <a href="CHANGELOG.md"><strong>Kalmar 0.3.0</strong></a>
</p>

## Kalmar 0.3.0

Run the [CPU examples](samples/README.md) from the workspace root.

```bash
cargo run --locked -p kalmar --example end_to_end
cargo run --locked -p kalmar --example training_controls
```

[Saturn Rustbook](notebook/README.md) runs Rust and Markdown cells and saves `.irstnb` notebooks. Explore [encoder and decoder attention](notebook/samples/transformer.irstnb), compare mixed precision, or use the optional SSH panel for a small multi-head decoder trained with AdamW. See the [release notes](CHANGELOG.md) for hardware requirements and checkpoint compatibility.

## Quick Start

```bash
# From an application next to a local Kalmar checkout
cargo add kalmar --path ../kalmar/crates/kalmar
```

```rust
use kalmar::core::{Estimator, Matrix, Predictor, Result};
use kalmar::ml::LinearRegression;

fn main() -> Result<()> {
    let x = Matrix::new(4, 1, vec![1.0, 2.0, 3.0, 4.0])?;
    let y = vec![3.0, 5.0, 7.0, 9.0];
    let model = LinearRegression.fit(&x, &y)?;
    let predicted = model.predict(&Matrix::new(1, 1, vec![5.0])?)?;
    assert!((predicted[0] - 11.0).abs() < 1e-9);
    Ok(())
}
```

## Crates

| Crate | Purpose | Workspace version |
| :--- | :--- | :--- |
| [`kalmar`](crates/kalmar) | Umbrella crate re-exporting modules behind feature flags | `0.3.0` |
| [`kalmar-core`](crates/kalmar-core) | `Estimator`, `Transformer`, `Predictor`, `Matrix`, `KalmarError` | `0.3.0` |
| [`kalmar-metrics`](crates/kalmar-metrics) | Classification, regression, `roc_auc`, `average_precision`, `log_loss`, `brier_score`, `expected_calibration_error`, ranking (`mrr`, `ndcg_at_k`, `precision_at_k`, `recall_at_k`), clustering (`silhouette_score`, `davies_bouldin_score`) | `0.3.0` |
| [`kalmar-stats`](crates/kalmar-stats) | Correlations, hypothesis tests (`t_test_ind`, `t_test_paired`, `anova`, `chi2_independence`, `mann_whitney_u`, `ks_2samp`), drift (`psi`, `js_divergence`, `wasserstein_1d`), time series (`exponential_smoothing`, `seasonal_decompose`), `math` (`cosine_similarity`, `quantile`, `iqr`, `welch_t_stat`) | `0.3.0` |
| [`kalmar-pipeline`](crates/kalmar-pipeline) | `StandardScaler`, `MinMaxScaler`, `KFold`, `SimpleImputer`, `OneHotEncoder`, `StratifiedKFold` | `0.3.0` |
| [`kalmar-viz`](crates/kalmar-viz) | Declarative Vega-Lite v5 JSON chart specs for HTML & AIDE Studio | `0.3.0` |
| [`kalmar-xai`](crates/kalmar-xai) | Permutation importance & partial dependence | `0.3.0` |
| [`kalmar-ml`](crates/kalmar-ml) | 23 algorithms: linear, logistic, trees, ensembles, clustering, PCA, semi-supervised, online, bandits, causal & conformal | `0.3.0` |
| [`kalmar-tensor`](crates/kalmar-tensor) | Dense `Tensor` with broadcasting, tensor autograd (`autograd::Tape`), and `nn::{Linear, Mlp, Params, Adam, Optimizer}` to train networks | `0.3.0` |
| [`kalmar-opt`](crates/kalmar-opt) | `GridSearch` & `RandomSearch` HPO | `0.3.0` |
| [`kalmar-track`](crates/kalmar-track) | Local-first experiment tracking & model registry | `0.3.0` |
| [`kalmar-io`](crates/kalmar-io) | CSV plus optional Polars, Parquet and NPZ adapters in this checkout | `0.3.0` |
| [`kalmar-onnx`](crates/kalmar-onnx) | ONNX predictor contract plus optional tract inference in this checkout | `0.3.0` |
| [`kalmar-text`](crates/kalmar-text) | Tokens, text chunks and BM25 search | `0.3.0` |
| [`kalmar-ts`](crates/kalmar-ts) | Smoothing, Holt forecasts and z-score anomalies | `0.3.0` |
| [`kalmar-notebook`](crates/kalmar-notebook) | Reads Markdown notebooks, and helpers for Rust notebooks | `0.3.0` |

## Benchmarks

`python benchmarks/compare.py` runs Kalmar, scikit-learn and PyTorch on the same data, checks that the results agree, and compares the CPU time to fit and predict. Both sides use one thread and 64-bit floats. Where scikit-learn offers several algorithms, it uses the fastest one for this data.

| Model | Kalmar | Reference | Speed | Largest difference | Same result |
| :--- | ---: | ---: | ---: | ---: | :---: |
| LinearRegression | 0.86 ms | 2.26 ms | 2.6x | 5e-15 | yes |
| Ridge | 0.85 ms | 1.21 ms | 1.4x | 5e-15 | yes |
| LogisticRegression | 28.29 ms | 41.30 ms | 1.5x | 7e-11 | yes |
| GaussianNB | 1.12 ms | 2.83 ms | 2.5x | 4e-16 | yes |
| KNeighborsClassifier | 21.51 ms | 45.85 ms | 2.1x | 0e+00 | yes |
| DecisionTreeClassifier | 12.13 ms | 90.79 ms | 7.5x | 0e+00 | yes |
| DecisionTreeRegressor | 15.44 ms | 116.05 ms | 7.5x | 2e-16 | yes |
| GradientBoostingRegressor | 83.63 ms | 1099.52 ms | 13.1x | 1e-16 | yes |
| RandomForestClassifier | 308.07 ms | 741.70 ms | 2.4x | 5e-03 | yes |
| MLP training (PyTorch) | 15.11 ms | 27.03 ms | 1.8x | 2e-15 | yes |

Measured on an Intel i9-11900K with scikit-learn 1.7.2 and PyTorch 2.11: 20,000 rows and 10 features, or 20 training steps of a 784-128-10 network. Other sizes and machines give other ratios. The random generators of the forests differ, so that row compares accuracy.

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

## Python interoperability in the workspace

The optional `polars` feature adds DataFrame conversion, Parquet and NumPy archive reading. Use `npz` alone for NumPy. The `tract` feature enables [ONNX regression inference](crates/kalmar-onnx) in Rust. From the workspace root run

```sh
cargo run --locked -p kalmar --no-default-features --features polars,tract --example python_interop
```

The example compares a PyArrow Parquet file with a NumPy archive, checks the DataFrame conversion and predicts three scores with a model trained by scikit-learn. The files and their Python generators are under `crates/kalmar-io/tests/data` and `crates/kalmar-onnx/tests/data`. These opt-in features require this checkout until a new crate release is published.
