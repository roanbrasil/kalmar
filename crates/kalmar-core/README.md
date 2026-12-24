# kalmar-core

Base traits (`Estimator`, `Transformer`, `FitTransform`, `Predictor`, `ProbabilisticPredictor`), `Matrix`, `Dataset`, and `KalmarError`.

## Example

```rust
use kalmar_core::{Dataset, Matrix};

let x = Matrix::from_rows(&[&[1.0, 2.0], &[3.0, 4.0]]).unwrap();
let ds = Dataset::new(x, vec![0, 1])
    .unwrap()
    .with_feature_names(vec!["f0".into(), "f1".into()])
    .unwrap();
assert_eq!(ds.x.shape(), (2, 2));
```
