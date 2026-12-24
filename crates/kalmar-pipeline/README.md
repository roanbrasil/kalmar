# kalmar-pipeline

Preprocessing and cross-validation: `StandardScaler`, `MinMaxScaler`, `SimpleImputer`, `OneHotEncoder`, `KFold`, and `StratifiedKFold`.

## Example

```rust
use kalmar_core::{Estimator, Matrix, Transformer};
use kalmar_pipeline::StandardScaler;

let m = Matrix::new(3, 1, vec![1.0, 2.0, 3.0]).unwrap();
let scaled = StandardScaler.fit(&m, &()).unwrap().transform(&m).unwrap();
```
