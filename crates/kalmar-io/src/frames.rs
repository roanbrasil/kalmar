use kalmar_core::{KalmarError, Matrix, Result};
use polars_core::prelude::{Column, DataFrame, DataType};
use polars_io::prelude::{ParquetReader, SerReader};
use std::{fs::File, path::Path};

fn invalid(reason: impl ToString) -> KalmarError {
    KalmarError::InvalidParameter {
        name: "dataframe",
        reason: reason.to_string(),
    }
}

/// Convert numeric, non-null columns in their original order. Values are cast to f64.
pub fn dataframe_to_matrix(frame: &DataFrame) -> Result<Matrix> {
    let (rows, cols) = frame.shape();
    if cols == 0 {
        return Err(KalmarError::EmptyInput("dataframe columns"));
    }
    let mut data = vec![
        0.;
        rows.checked_mul(cols)
            .ok_or_else(|| invalid("shape overflow"))?
    ];
    for (j, col) in frame.get_columns().iter().enumerate() {
        if !col.dtype().is_primitive_numeric() || col.null_count() != 0 {
            return Err(invalid(format!(
                "column {} must be numeric and have no nulls",
                col.name()
            )));
        }
        let values = col.cast(&DataType::Float64).map_err(invalid)?;
        for (i, v) in values
            .f64()
            .map_err(invalid)?
            .into_no_null_iter()
            .enumerate()
        {
            data[i * cols + j] = v;
        }
    }
    Matrix::new(rows, cols, data)
}

/// Create Float64 columns. An empty name list produces c0, c1, ...
pub fn matrix_to_dataframe(matrix: &Matrix, names: &[&str]) -> Result<DataFrame> {
    if matrix.cols == 0 || matrix.rows.checked_mul(matrix.cols) != Some(matrix.data.len()) {
        return Err(invalid("invalid matrix dimensions"));
    }
    if !names.is_empty() && names.len() != matrix.cols {
        return Err(KalmarError::LengthMismatch {
            expected: matrix.cols,
            got: names.len(),
        });
    }
    let columns = (0..matrix.cols)
        .map(|j| {
            let name = names
                .get(j)
                .map_or_else(|| format!("c{j}"), |s| s.to_string());
            let values: Vec<_> = matrix
                .data
                .chunks_exact(matrix.cols)
                .map(|row| row[j])
                .collect();
            Column::new(name.into(), values)
        })
        .collect();
    DataFrame::new(columns).map_err(invalid)
}

/// Read a parquet file into a DataFrame, preserving non-numeric columns and nulls.
pub fn read_parquet_frame(path: impl AsRef<Path>) -> Result<DataFrame> {
    ParquetReader::new(File::open(path).map_err(invalid)?)
        .finish()
        .map_err(invalid)
}

/// Read a numeric parquet file into column names and a row-major matrix.
pub fn read_parquet(path: impl AsRef<Path>) -> Result<(Vec<String>, Matrix)> {
    let df = read_parquet_frame(path)?;
    Ok((
        df.get_column_names()
            .iter()
            .map(ToString::to_string)
            .collect(),
        dataframe_to_matrix(&df)?,
    ))
}
