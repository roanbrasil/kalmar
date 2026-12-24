#![cfg(feature = "tract")]
use kalmar_core::{Matrix, Predictor};
use kalmar_onnx::{OnnxPredictor, OnnxRunner, TractRunner};
use std::path::Path;
#[test]
fn python_regressor_batches() {
    for file in ["linear.onnx", "double.onnx"] {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/data")
            .join(file);
        let runner = TractRunner::load(path).unwrap();
        assert_eq!(runner.metadata().input_name, "features");
        assert_eq!(runner.metadata().output_name, "scores");
        assert_eq!(runner.metadata().n_features, 2);
        assert!(runner
            .run_batch(&Matrix::new(1, 1, vec![1.]).unwrap())
            .is_err());
        assert!(runner
            .run_batch(&Matrix::new(1, 2, vec![f64::NAN, 0.]).unwrap())
            .is_err());
        let pred = OnnxPredictor::new(runner);
        for n in [1, 2] {
            let x = Matrix::new(n, 2, vec![1., 2., 3., -1.][..2 * n].to_owned()).unwrap();
            let out = pred.predict(&x).unwrap();
            assert_eq!(out.len(), n);
            for (v, want) in out.iter().zip([-3., 10.]) {
                assert!((v - want).abs() < 1e-5, "{v} != {want}");
            }
        }
    }
    assert!(TractRunner::load("missing-file.onnx").is_err());
}

#[test]
fn masked_attention_named_ports() {
    use kalmar_onnx::{OnnxGraph, OnnxTensor};
    let graph = OnnxGraph::load("tests/data/attention.onnx").unwrap();
    let t = |a: [f32; 4]| OnnxTensor::from_shape(&[1, 2, 2], &a).unwrap();
    assert!(graph.run(Default::default()).is_err());
    let result = graph
        .run(
            [
                ("mask".into(), t([0., -10000., 0., 0.])),
                ("v".into(), t([2., 4., 6., 8.])),
                ("k".into(), t([1., 0., 0., 1.])),
                ("q".into(), t([1., 0., 1., 1.])),
            ]
            .into(),
        )
        .unwrap();
    assert_eq!(
        result["context"].as_slice::<f32>().unwrap(),
        &[2., 4., 4., 6.]
    );
    assert_eq!(
        result["weights"].as_slice::<f32>().unwrap(),
        &[1., 0., 0.5, 0.5]
    );
}
