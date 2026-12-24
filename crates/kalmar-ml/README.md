# kalmar-ml

Classical, ensemble, semi-supervised, online, causal, and conformal ML algorithms implementing `kalmar-core` traits.

## Included

- **Linear & SVM:** `LinearRegression` (QR), `LogisticRegression`, `SoftmaxRegression`, `Ridge`, `Lasso`, `ElasticNet`, `LinearSVM`, `PlattScaling`
- **Neighbors & Bayes:** `KnnClassifier`, `GaussianNB`
- **Trees & Ensembles:** `DecisionTreeClassifier`, `DecisionTreeRegressor`, `RandomForestClassifier`, `GradientBoostingRegressor`, `AdaBoostClassifier`, `IsolationForest`
- **Unsupervised:** `KMeans`, `DBSCAN`, `AgglomerativeClustering`, `GaussianMixture`, `PCA`
- **Semi-supervised, Online & Bandits:** `LabelPropagation`, `OnlineSGDRegressor`, `UCB1`
- **Causal, Imbalanced & Conformal:** `average_treatment_effect`, `TLearner`, `smote`, `ConformalRegressor`, `ConformalClassifier`

## Example

```rust
use kalmar_core::{Estimator, Matrix, Predictor};
use kalmar_ml::LinearRegression;

let x = Matrix::new(4, 1, vec![1.0, 2.0, 3.0, 4.0]).unwrap();
let y = vec![3.0, 5.0, 7.0, 9.0];
let model = LinearRegression::default().fit(&x, &y).unwrap();
let preds = model.predict(&Matrix::new(1, 1, vec![5.0]).unwrap()).unwrap();
```
