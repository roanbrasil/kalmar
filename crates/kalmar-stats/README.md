# kalmar-stats

Descriptive statistics, correlations, drift detection (`psi`, `js_divergence`), moving average, and `math` helpers (`dot`, `cosine_similarity`, `quantile`, `iqr`, `z_scores`, `welch_t_stat`).

## Example

```rust
use kalmar_stats::math::{cosine_similarity, median};
use kalmar_stats::psi;

let sim = cosine_similarity(&[1.0, 2.0], &[2.0, 4.0]).unwrap();
let med = median(&[1.0, 3.0, 5.0]).unwrap();
let drift = psi(&[0.5, 0.5], &[0.2, 0.8]).unwrap();
```
