<p align="center">
  <img src="assets/logo.svg" width="128" alt="Octopus logo"/>
</p>

<h1 align="center">Octopus</h1>

<p align="center">
  <strong>Swiss Army knife for AI and ML in Rust</strong> — filling the medium, low, and missing layers of the Python ML stack.
</p>

## Crates

| Crate | Purpose | Status |
| :--- | :--- | :--- |
| `octopus-core` | Base traits (`Estimator`, `Transformer`, `Predictor`, `ProbabilisticPredictor`), `Matrix`, `OctopusError` | ✅ Fase 1 |
| `octopus-metrics` | Classification, regression, ranking & RAG metrics (`accuracy`, `f1_score`, `mse`, `r2_score`, `mrr`) | ✅ Fase 1 |
| `octopus-stats` | Descriptive stats, correlations, and drift detection (`mean`, `std_dev`, `pearson`, `psi`) | ✅ Fase 1 |
| `octopus` | Umbrella crate re-exporting all tentacle crates behind feature flags | ✅ Fase 1 |
| `octopus-pipeline` | `Pipeline`, `ColumnTransformer`, scalers, encoders, cross-validation | 📋 Planned |
| `octopus-viz` | Declarative Vega-Lite JSON specs for HTML & AIDE Studio | 📋 Planned |
| `octopus-xai` | Permutation importance, SHAP-like explanations, PDP/ICE | 📋 Planned |
| `octopus-opt` | Grid, Random, and TPE/Bayesian HPO | 📋 Planned |
| `octopus-track` | Local-first experiment tracking & model registry (`.octopus/`) | 📋 Planned |

## Quick check

```bash
cargo test --workspace
```

## Note on naming

On `crates.io`, `octopus` and `octopus-core` are already taken. Candidate crate names that are currently available on `crates.io`: `octopus-ml`, `tako-ml`, `octoml`.
