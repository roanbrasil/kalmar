//! End-to-end Kalmar workflow:
//! CSV -> Imputer/Scaler -> Train -> Evaluate -> Track (JSONL) -> Vega-Lite JSON.

use kalmar_core::{Estimator, Matrix, Predictor, Transformer};
use kalmar_io::read_csv_str;
use kalmar_metrics::rmse;
use kalmar_ml::LinearRegression;
use kalmar_pipeline::StandardScaler;
use kalmar_track::Tracker;
use kalmar_viz::scatter;

fn main() {
    // 1. Load numeric CSV into a Matrix.
    let raw = "x,y\n1.0,3.0\n2.0,5.0\n3.0,7.0\n4.0,9.0\n";
    let (_headers, data) = read_csv_str(raw, true).expect("valid csv");
    let x_col = data.col(0).expect("x column");
    let y = data.col(1).expect("y column");
    let x = Matrix::new(data.rows, 1, x_col).expect("x matrix");

    // 2. Scale features.
    let scaler = StandardScaler.fit(&x, &()).expect("fit scaler");
    let x_scaled = scaler.transform(&x).expect("transform x");

    // 3. Train model and predict.
    let model = LinearRegression::default()
        .fit(&x_scaled, &y)
        .expect("fit linear regression");
    let preds = model.predict(&x_scaled).expect("predict");

    // 4. Evaluate.
    let error = rmse(&y, &preds).expect("rmse");

    // 5. Track run as JSON Lines for AIDE Studio.
    let mut tracker = Tracker::new();
    let run_id = tracker.start_run("e2e-regression");
    tracker.log_param(&run_id, "model", "LinearRegression");
    tracker.log_metric(&run_id, "rmse", error);
    let jsonl = tracker.to_jsonl();

    // 6. Generate Vega-Lite v5 JSON chart spec.
    let spec = scatter("True vs Predicted", &y, &preds, "y_true", "y_pred")
        .expect("vega-lite scatter spec");

    println!("Run JSONL:\n{jsonl}");
    println!("Vega-Lite Spec:\n{spec}");
}
