//! From the workspace root, run with --features polars,tract --example python_interop.
use kalmar::{
    core::Predictor,
    io::{dataframe_to_matrix, matrix_to_dataframe, read_npz, read_parquet},
    onnx::{OnnxPredictor, TractRunner},
};
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let (names, x) = read_parquet("crates/kalmar-io/tests/data/samples.parquet")?;
    let frame = matrix_to_dataframe(&x, &["left", "right"])?;
    let features = dataframe_to_matrix(&frame)?;
    let array = read_npz("crates/kalmar-io/tests/data/samples.npz", "x")?;
    if features != array {
        return Err("Feature order differs between NumPy and Parquet".into());
    }
    let runner = TractRunner::load("crates/kalmar-onnx/tests/data/linear.onnx")?;
    let model = OnnxPredictor::new(runner);
    let predictions = model.predict(&features)?;
    println!(
        "{names:?} -> {} {predictions:?}",
        model.metadata().output_name
    );
    Ok(())
}
