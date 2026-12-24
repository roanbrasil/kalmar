# kalmar-ts

Time series smoothing, forecasting, and anomaly detection: `simple_exponential_smoothing`, `holt_linear_forecast`, and `z_score_anomalies`.

## Example

```rust
use kalmar_ts::{holt_linear_forecast, z_score_anomalies};

let forecast = holt_linear_forecast(&[1.0, 2.0, 3.0, 4.0], 0.8, 0.8, 2).unwrap();
let spikes = z_score_anomalies(&[1.0, 1.0, 1.0, 100.0], 1.5).unwrap();
```
