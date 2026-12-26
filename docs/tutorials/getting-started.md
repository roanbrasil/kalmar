# Kalmar — Complete Getting Started Guide

**Kalmar 0.3.0** includes 16 library crates and six workspace tools. Start with a local checkout so the examples and dependencies use the same version.

## 1. Installation

From the root of a separate Rust application next to the checkout, add the umbrella crate.

```bash
cargo add kalmar --path ../kalmar/crates/kalmar
```

To use just the tensor library, run `cargo add kalmar-tensor --path ../kalmar/crates/kalmar-tensor`. In the Kalmar checkout, use `cargo run --locked -p kalmar --example end_to_end`.

## 2. Library map

| Crate | Equivalent in Python | Highlights |
| :--- | :--- | :--- |
| `kalmar` | — | Umbrella crate re-exporting modules behind feature flags |
| `kalmar-core` | `sklearn.base` | `Estimator`, `Transformer`, `FitTransform`, `Predictor`, `Matrix`, `Dataset`, `KalmarError` |
| `kalmar-io` | `pandas.read_csv` | CSV, optional Polars conversions, Parquet and NPZ |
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
| `kalmar-onnx` | ONNX Runtime | Predictor interface and optional tract inference |
| `kalmar-notebook` | `jupyter` / `jupytext` | Git-friendly Markdown executable notebook parser (`parse_notebook`) |

---

## 3. End-to-End Classical ML Workflow

Follow [the regression example](../../samples/end_to_end.rs) from CSV data to a chart.

1. **Load data** with `kalmar_io::read_csv_str`
2. **Preprocess** with `kalmar_pipeline::StandardScaler`
3. **Train** with `kalmar_ml::LinearRegression` (or any `Estimator`)
4. **Evaluate** with `kalmar_metrics::rmse`
5. **Track** with `kalmar_track::Tracker::to_jsonl` (printed to standard output)
6. **Visualize** with `kalmar_viz::scatter` (Vega-Lite v5 JSON)

---

## 4. Deep Learning & Autograd (`kalmar-tensor`)

```rust
use kalmar_tensor::{autograd::Tape, Tensor};

fn main() {
    let mut tape = Tape::new();
    let x = tape.var(Tensor::scalar(2.0));
    let y = tape.var(Tensor::scalar(3.0));
    let xy = tape.mul(x, y).unwrap();
    let sum = tape.add(xy, x).unwrap();
    let out = tape.relu(sum);
    let gradients = tape.backward(out).unwrap();
    assert_eq!(gradients.get(x).unwrap().data(), &[4.0]);
    assert_eq!(gradients.get(y).unwrap().data(), &[2.0]);
}
```

## 5. Training and notebooks

Run `cargo run --locked -p kalmar --example training_controls` to train a CPU network with gradient accumulation, clipping and a cosine learning rate. The [sample index](../../samples/README.md) includes the corresponding Rustbook file. See [the notebook guide](../../notebook/README.md) for CUDA, checkpointing, distributed training and inference.

## 6. Verification

```bash
cargo test --locked --workspace
cargo clippy --locked -p kalmar-server -- -D warnings
```
