# Kalmar — Getting Started

**Kalmar** is a modular Rust AI/ML workspace covering classical ML, statistics, tensors, autograd, evaluation metrics, pipelines, explainability, HPO, experiment tracking, and Vega-Lite visualization.

## Add to your project

```bash
cargo add kalmar
```

## Quick mental model

| Crate | Purpose |
| :--- | :--- |
| `kalmar-core` | `Estimator`, `Transformer`, `Predictor`, `Matrix`, `KalmarError` |
| `kalmar-ml` | Supervised, unsupervised, trees, ensembles, semi-supervised, online, bandits, causal, conformal |
| `kalmar-tensor` | Dense `Tensor` with broadcasting, tensor autograd (`autograd::Tape`), `nn::{Linear, Mlp, Params, Adam, Optimizer}` |
| `kalmar-stats` | Descriptive stats, correlations, drift (`psi`, `js_divergence`), `math` (`cosine_similarity`, `quantile`, `iqr`, `welch_t_stat`) |
| `kalmar-metrics` | Classification, regression, probabilistic (`roc_auc`, `log_loss`, `brier_score`), ranking/RAG (`mrr`, `ndcg_at_k`) |
| `kalmar-pipeline` | `StandardScaler`, `MinMaxScaler`, `KFold`, `SimpleImputer`, `OneHotEncoder`, `StratifiedKFold` |
| `kalmar-viz` | Declarative Vega-Lite v5 JSON chart specs for HTML & AIDE Studio |
| `kalmar-xai` | Permutation importance & partial dependence |
| `kalmar-opt` | `GridSearch` & `RandomSearch` |
| `kalmar-track` | Local-first experiment tracking & model registry |
