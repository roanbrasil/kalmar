<p align="center">
  <img src="assets/kalmar-logo.png" width="420" alt="Kalmar logo"/>
</p>

<p align="center">
  <strong>Swiss Army knife for AI and ML in Rust</strong> — filling the medium, low, and missing layers of the Python ML stack.
</p>

## Crates

| Crate | Purpose | Status |
| :--- | :--- | :--- |
| `kalmar-core` | Base traits (`Estimator`, `Transformer`, `Predictor`, `ProbabilisticPredictor`), `Matrix`, `KalmarError` | Implemented |
| `kalmar-tensor` | Dense `Tensor`: `add`, `sub`, `mul`, `scale`, `matmul`, `transpose`, `reshape`, `relu`, `sigmoid`, `sum`, `mean` | Implemented (basic) |
| `kalmar-metrics` | `accuracy`, `precision`, `recall`, `f1_score`, `log_loss`, `brier_score`, `roc_auc`, `mse`, `rmse`, `mae`, `r2_score`, `mrr`, `ndcg_at_k` | Implemented; PR-AUC, ECE and clustering metrics are open (#3) |
| `kalmar-stats` | `mean`, `variance`, `std_dev`, `pearson`, `spearman`, `psi`, `js_divergence`, `moving_average` | Implemented; hypothesis tests, GLM and time series are open (#2) |
| `kalmar-pipeline` | `StandardScaler`, `MinMaxScaler`, `KFold` | Started; `Pipeline`, `ColumnTransformer` and encoders are open (#1) |
| `kalmar-viz` | Vega-Lite v5 spec generators: `histogram`, `scatter`, `bar_chart`, `confusion_matrix_spec` | Started (#4) |
| `kalmar-xai` | `permutation_importance`, `partial_dependence` | Started; KernelSHAP and ICE are open (#5) |
| `kalmar-opt` | `grid_search`, `random_search` over a `ParamSpace` | Started; TPE/Bayesian search is open (#6) |
| `kalmar-track` | Local-first `Tracker` with runs (`log_param`, `log_metric`, `log_tag`, `best_run`) and a model registry | Started (#7) |
| `kalmar` | Umbrella crate: re-exports `core` and, behind feature flags, `metrics`, `stats`, `pipeline` and `viz` | `xai`, `opt`, `track` and `tensor` are not re-exported yet |

## Quick check

```bash
cargo test --workspace
```

## Before you push

CI runs `cargo fmt --check`, `clippy -D warnings` and the tests. To run the first two before each push:

```bash
git config core.hooksPath .githooks
```

## Note on naming

On `crates.io`, `kalmar` and `kalmar-core` are already taken. Candidate crate names that are currently available on `crates.io`: `kalmar-ml`, `tako-ml`, `octoml`.

## License

Licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or [MIT license](LICENSE-MIT), at your option.
