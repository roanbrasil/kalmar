//! CSV, optional NPZ and Polars/Parquet adapters producing [`kalmar_core::Matrix`].

use kalmar_core::{KalmarError, Matrix, Result};

/// Parses a numeric CSV string into `(headers, Matrix)`.
///
/// If `has_header` is `true`, the first line is returned as column names.
pub fn read_csv_str(input: &str, has_header: bool) -> Result<(Vec<String>, Matrix)> {
    let mut lines = input.lines().filter(|l| !l.trim().is_empty());
    let headers = if has_header {
        let first = lines.next().ok_or(KalmarError::EmptyInput("csv"))?;
        first.split(',').map(|s| s.trim().to_string()).collect()
    } else {
        Vec::new()
    };

    let mut rows: Vec<Vec<f64>> = Vec::new();
    let mut cols: Option<usize> = None;

    for line in lines {
        let vals: std::result::Result<Vec<f64>, _> =
            line.split(',').map(|s| s.trim().parse::<f64>()).collect();
        let row = vals.map_err(|e| KalmarError::InvalidParameter {
            name: "csv",
            reason: format!("failed to parse float: {e}"),
        })?;
        match cols {
            None => cols = Some(row.len()),
            Some(c) if row.len() != c => {
                return Err(KalmarError::LengthMismatch {
                    expected: c,
                    got: row.len(),
                });
            }
            _ => {}
        }
        rows.push(row);
    }

    let n_rows = rows.len();
    let n_cols = cols.ok_or(KalmarError::EmptyInput("csv rows"))?;
    let data: Vec<f64> = rows.into_iter().flatten().collect();
    let matrix = Matrix::new(n_rows, n_cols, data)?;
    let final_headers = if headers.is_empty() {
        (0..n_cols).map(|i| format!("c{i}")).collect()
    } else {
        headers
    };
    Ok((final_headers, matrix))
}

/// Serializes optional headers and a [`Matrix`] into CSV format.
pub fn write_csv_str(headers: &[String], matrix: &Matrix) -> Result<String> {
    if !headers.is_empty() && headers.len() != matrix.cols {
        return Err(KalmarError::LengthMismatch {
            expected: matrix.cols,
            got: headers.len(),
        });
    }
    let mut out = String::new();
    if !headers.is_empty() {
        out.push_str(&headers.join(","));
        out.push('\n');
    }
    for r in 0..matrix.rows {
        let line: Vec<String> = matrix.row(r).iter().map(|v| v.to_string()).collect();
        out.push_str(&line.join(","));
        out.push('\n');
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn csv_roundtrip_preserves_headers_and_values() {
        let raw = "x,y\n1.0,2.5\n3.0,4.5\n";
        let (headers, m) = read_csv_str(raw, true).unwrap();
        assert_eq!(headers, vec!["x", "y"]);
        assert_eq!(m.shape(), (2, 2));
        let back = write_csv_str(&headers, &m).unwrap();
        let (h2, m2) = read_csv_str(&back, true).unwrap();
        assert_eq!(h2, headers);
        assert_eq!(m2, m);
    }
}

#[cfg(feature = "polars")]
mod frames;
#[cfg(feature = "polars")]
pub use frames::{dataframe_to_matrix, matrix_to_dataframe, read_parquet, read_parquet_frame};
#[cfg(feature = "polars")]
pub use polars_core::prelude::DataFrame;
#[cfg(feature = "npz")]
mod npz;
#[cfg(feature = "npz")]
pub use npz::{npz_names, read_npz};
