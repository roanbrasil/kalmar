<p align="center">
  <img src="assets/kalmar-logo.png" width="128" alt="Kalmar logo"/>
</p>

<h1 align="center">Kalmar</h1>

<p align="center">
  <strong>Swiss Army knife for AI and ML in Rust</strong> — filling the medium, low, and missing layers of the Python ML stack.
</p>

## Crates

| Crate | Purpose | Status |
| :--- | :--- | :--- |
| `kalmar-core` | Base traits (`Estimator`, `Transformer`, `Predictor`, `ProbabilisticPredictor`), `Matrix`, `KalmarError` | ✅ Fase 1 |
| `kalmar-metrics` | Classification, regression, ranking & RAG metrics (`accuracy`, `f1_score`, `mse`, `r2_score`, `mrr`) | ✅ Fase 1 |
| `kalmar-stats` | Descriptive stats, correlations, and drift detection (`mean`, `std_dev`, `pearson`, `psi`) | ✅ Fase 1 |
| `kalmar` | Umbrella crate re-exporting all tentacle crates behind feature flags | ✅ Fase 1 |
| `kalmar-pipeline` | `Pipeline`, `ColumnTransformer`, scalers, encoders, cross-validation | 📋 Planned |
| `kalmar-viz` | Declarative Vega-Lite JSON specs for HTML & AIDE Studio | 📋 Planned |
| `kalmar-xai` | Permutation importance, SHAP-like explanations, PDP/ICE | 📋 Planned |
| `kalmar-opt` | Grid, Random, and TPE/Bayesian HPO | 📋 Planned |
| `kalmar-track` | Local-first experiment tracking & model registry (`.kalmar/`) | 📋 Planned |

## Quick check

```bash
cargo test --workspace
```

## Note on naming

On `crates.io`, `kalmar` and `kalmar-core` are already taken. Candidate crate names that are currently available on `crates.io`: `kalmar-ml`, `tako-ml`, `octoml`.
