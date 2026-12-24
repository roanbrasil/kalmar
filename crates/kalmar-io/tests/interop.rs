#![cfg(feature = "npz")]
use kalmar_core::Matrix;
use kalmar_io::{npz_names, read_npz};
use std::path::Path;
fn file(name: &str) -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data")
        .join(name)
}
fn expected() -> Matrix {
    Matrix::new(3, 2, vec![1.25, 2., 3.5, -4., 0., 6.]).unwrap()
}
#[test]
fn numpy_files() {
    let path = file("samples.npz");
    assert_eq!(npz_names(&path).unwrap(), ["x", "y", "z", "invalid"]);
    for key in ["x", "z.npy"] {
        assert_eq!(read_npz(&path, key).unwrap(), expected());
    }
    assert_eq!(read_npz(file("plain.npz"), "arr_0").unwrap(), expected());
    assert_eq!(
        read_npz(&path, "y").unwrap(),
        Matrix::new(3, 1, vec![0., 1., 2.]).unwrap()
    );
    for bad in ["invalid", "unknown"] {
        assert!(read_npz(&path, bad).is_err());
    }
}
#[cfg(feature = "polars")]
#[test]
fn pyarrow_and_polars() {
    use kalmar_io::{dataframe_to_matrix, matrix_to_dataframe, read_parquet, read_parquet_frame};
    use polars_core::prelude::*;
    let (names, data) = read_parquet(file("samples.parquet")).unwrap();
    assert_eq!(names, ["left", "right"]);
    assert_eq!(data, expected());
    let df = matrix_to_dataframe(&data, &["a", "b"]).unwrap();
    assert_eq!(df.get_column_names_str(), ["a", "b"]);
    assert_eq!(dataframe_to_matrix(&df).unwrap(), data);
    let mut multi = read_parquet_frame(file("samples.parquet")).unwrap();
    multi.vstack_mut(&multi.clone()).unwrap();
    assert_eq!(
        dataframe_to_matrix(&multi).unwrap().data,
        data.data.repeat(2)
    );
    assert!(matrix_to_dataframe(&data, &["x", "x"]).is_err());
    assert!(matrix_to_dataframe(&data, &["x"]).is_err());
    assert!(dataframe_to_matrix(&df!("a"=>[Some(2.),None]).unwrap()).is_err());
    assert!(dataframe_to_matrix(&df!("b"=>["two"]).unwrap()).is_err());
}
