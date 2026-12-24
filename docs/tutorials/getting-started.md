# Kalmar — Complete Getting Started Guide

**Kalmar** (`v0.2.0`) is a modular Rust AI/ML workspace covering **15 published crates** on `crates.io`: classical ML, deep learning primitives, reverse-mode autograd, statistics, drift detection, data loading, text/RAG, time series, pipelines, explainability, hyperparameter optimization, experiment tracking, Markdown notebooks, and Vega-Lite visualization.

---

## 1. Installation

Add the umbrella crate:

```bash
cargo add kalmar
```

Or pick only the crates you need:

```bash
cargo add kalmar-core kalmar-io kalmar-pipeline kalmar-ml kalmar-metrics kalmar-stats kalmar-viz kalmar-track
```

---

## 2. Crate Map (All 15 Crates)

| Crate | Equivalent in Python | Highlights |
| :--- | :--- | :--- |
| `kalmar` | — | Umbrella crate re-exporting modules behind feature flags |
| `kalmar-core` | `sklearn.base` | `Estimator`, `Transformer`, `FitTransform`, `Predictor`, `Matrix`, `Dataset`, `KalmarError` |
| `kalmar-io` | `pandas.read_csv` | Pure-Rust CSV reader/writer to `Matrix` |
| `kalmar-pipeline` | `sklearn.preprocessing` | `StandardScaler`, `MinMaxScaler`, `SimpleImputer`, `OneHotEncoder`, `KFold`, `StratifiedKFold` |
| `kalmar-ml` | `scikit-learn` / `imblearn` | Linear/QR, Ridge, Lasso, ElasticNet, SVM, Logistic, Softmax, PlattScaling, KNN, GaussianNB, DecisionTree, RandomForest, GradientBoosting, AdaBoost, KMeans, DBSCAN, Agglomerative, GMM, PCA, IsolationForest, LabelPropagation, OnlineSGD, UCB1, ATE, TLearner, Conformal, SMOTE |
| `kalmar-tensor` | `numpy` / `pytorch` | `Tensor`, 2D broadcasting, `matmul`, `autograd::Tape`, `LayerNorm`, `RMSNorm`, `GELU`, `SiLU`, `scaled_dot_product_attention`, `multi_head_attention`, `Linear`, `SGD`, `Adam`/`AdamW`, `.npy` v1.0 serialization, `Device` descriptors |
| `kalmar-metrics` | `sklearn.metrics` | `accuracy`, `precision`, `recall`, `f1_score`, `roc_auc`, `log_loss`, `brier_score`, `mse`, `rmse`, `mae`, `r2_score`, `mrr`, `ndcg_at_k` |
| `kalmar-stats` | `scipy.stats` | `mean`, `variance`, `std_dev`, `pearson`, `spearman`, `psi`, `js_divergence`, `moving_average`, `math::{dot, l2_norm, cosine_similarity, euclidean_distance, log_sum_exp, quantile, median, iqr, z_scores, welch_t_stat}` |
| `kalmar-text` | `rank_bm25` | `tokenize`, `chunk_text`, `Bm25Index` |
| `kalmar-ts` | `statsmodels` | `simple_exponential_smoothing`, `holt_linear_forecast`, `z_score_anomalies` |
| `kalmar-xai` | `shap` / `sklearn.inspection` | `permutation_importance`, partial dependence |
| `kalmar-opt` | `optuna` (basics) | `GridSearch`, `RandomSearch` |
| `kalmar-track` | `mlflow` (local-first) | `Tracker`, `start_run`, `log_param`, `log_metric`, `register_model`, `to_jsonl`, `write_jsonl` |
| `kalmar-viz` | `matplotlib` / `altair` | Declarative Vega-Lite v5 JSON specs (`histogram`, `scatter`, `bar_chart`, `confusion_matrix_spec`) |
| `kalmar-notebook` | `jupyter` / `jupytext` | Git-friendly Markdown executable notebook parser (`parse_notebook`) |

---

## 3. End-to-End Classical ML Workflow

See the full runnable snippet in [`samples/end_to_end.rs`](../../samples/end_to_end.rs):

1. **Load data** with `kalmar_io::read_csv_str`
2. **Preprocess** with `kalmar_pipeline::{SimpleImputer, StandardScaler}`
3. **Train** with `kalmar_ml::LinearRegression` (or any `Estimator`)
4. **Evaluate** with `kalmar_metrics::{rmse, r2_score, roc_auc}`
5. **Track** with `kalmar_track::Tracker::to_jsonl` (`.kalmar/runs.jsonl` for **AIDE Studio**)
6. **Visualize** with `kalmar_viz::scatter` (Vega-Lite v5 JSON)

---

## 4. Deep Learning & Autograd (`kalmar-tensor`)

```rust
use kalmar_tensor::autograd::Tape;
use kalmar_tensor::nn::{Adam, Optimizer};

let mut tape = Tape::new();
let x = tape.var(2.0);
let y = tape.var(3.0);
let out = tape.relu(tape.add(tape.mul(x, y), x));
let grads = tape.backward(out); // df/dx = 4.0, df/dy = 2.0

let mut params = vec![0.0];
let mut opt = Optimizer::Adam(Adam::new(1, 0.1));
opt.step(&mut params, &[grads[x.0]]).unwrap();
```

---

## 5. Verification

```bash
cargo test --workspace
cargo clippy --workspace --all-targets -- -D warnings
```
