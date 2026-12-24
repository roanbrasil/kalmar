# kalmar-metrics

Evaluation metrics for classification, regression, probabilistic calibration, and ranking / RAG.

## Example

```rust
use kalmar_metrics::{accuracy, ndcg_at_k, roc_auc};

let acc = accuracy(&[true, false], &[true, true]).unwrap();
let auc = roc_auc(&[true, false, true, false], &[0.9, 0.1, 0.8, 0.2]).unwrap();
let ndcg = ndcg_at_k(&[3.0, 2.0, 1.0], 3).unwrap();
```
