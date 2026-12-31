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

/// Parses a numeric delimited string (e.g. TSV with `'\t'`) into `(headers, Matrix)`.
pub fn read_delimited_str(
    input: &str,
    delimiter: char,
    has_header: bool,
) -> Result<(Vec<String>, Matrix)> {
    let mut lines = input.lines().filter(|l| !l.trim().is_empty());
    let headers = if has_header {
        let first = lines.next().ok_or(KalmarError::EmptyInput("delimited"))?;
        first
            .split(delimiter)
            .map(|s| s.trim().to_string())
            .collect()
    } else {
        Vec::new()
    };

    let mut rows: Vec<Vec<f64>> = Vec::new();
    let mut cols: Option<usize> = None;

    for line in lines {
        let vals: std::result::Result<Vec<f64>, _> = line
            .split(delimiter)
            .map(|s| s.trim().parse::<f64>())
            .collect();
        let row = vals.map_err(|e| KalmarError::InvalidParameter {
            name: "delimited",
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
    let n_cols = cols.ok_or(KalmarError::EmptyInput("delimited rows"))?;
    let data: Vec<f64> = rows.into_iter().flatten().collect();
    let matrix = Matrix::new(n_rows, n_cols, data)?;
    let final_headers = if headers.is_empty() {
        (0..n_cols).map(|i| format!("c{i}")).collect()
    } else {
        headers
    };
    Ok((final_headers, matrix))
}

/// Summary statistics for a single column (`pandas.DataFrame.describe` equivalent).
#[derive(Debug, Clone, PartialEq)]
pub struct ColumnSummary {
    pub count: usize,
    pub mean: f64,
    pub min: f64,
    pub max: f64,
}

/// Computes per-column summary statistics (`count`, `mean`, `min`, `max`) ignoring `NaN`s.
pub fn describe_columns(matrix: &Matrix) -> Vec<ColumnSummary> {
    (0..matrix.cols)
        .map(|c| {
            let mut count = 0usize;
            let mut sum = 0.0;
            let mut min = f64::INFINITY;
            let mut max = f64::NEG_INFINITY;
            for r in 0..matrix.rows {
                let v = matrix.row(r)[c];
                if !v.is_nan() {
                    count += 1;
                    sum += v;
                    if v < min {
                        min = v;
                    }
                    if v > max {
                        max = v;
                    }
                }
            }
            if count == 0 {
                ColumnSummary {
                    count: 0,
                    mean: f64::NAN,
                    min: f64::NAN,
                    max: f64::NAN,
                }
            } else {
                ColumnSummary {
                    count,
                    mean: sum / count as f64,
                    min,
                    max,
                }
            }
        })
        .collect()
}

/// Drops any row containing a `NaN` value (`pandas.DataFrame.dropna` equivalent).
pub fn dropna_rows(matrix: &Matrix) -> Result<Matrix> {
    let mut data = Vec::with_capacity(matrix.data.len());
    let mut kept = 0usize;
    for r in 0..matrix.rows {
        let row = matrix.row(r);
        if row.iter().all(|v| !v.is_nan()) {
            data.extend_from_slice(row);
            kept += 1;
        }
    }
    Matrix::new(kept, matrix.cols, data)
}

/// Serializes optional headers and a [`Matrix`] using a custom delimiter (e.g. `'\t'` for TSV).
pub fn write_delimited_str(headers: &[String], matrix: &Matrix, delimiter: char) -> Result<String> {
    if !headers.is_empty() && headers.len() != matrix.cols {
        return Err(KalmarError::LengthMismatch {
            expected: matrix.cols,
            got: headers.len(),
        });
    }
    let sep = delimiter.to_string();
    let mut out = String::new();
    if !headers.is_empty() {
        out.push_str(&headers.join(&sep));
        out.push('\n');
    }
    for r in 0..matrix.rows {
        let line: Vec<String> = matrix.row(r).iter().map(|v| v.to_string()).collect();
        out.push_str(&line.join(&sep));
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

    #[test]
    fn tsv_and_describe_columns() {
        let (headers, m) = read_delimited_str("a\tb\n1.0\t10.0\n3.0\t20.0\n", '\t', true).unwrap();
        assert_eq!(headers, vec!["a", "b"]);
        let summary = describe_columns(&m);
        assert_eq!(summary.len(), 2);
        assert_eq!(summary[0].count, 2);
        assert!((summary[0].mean - 2.0).abs() < 1e-12);
        assert!((summary[1].min - 10.0).abs() < 1e-12);
        assert!((summary[1].max - 20.0).abs() < 1e-12);
    }

    #[test]
    fn dropna_and_write_delimited() {
        let m = Matrix::new(3, 2, vec![1.0, 2.0, f64::NAN, 4.0, 5.0, 6.0]).unwrap();
        let clean = dropna_rows(&m).unwrap();
        assert_eq!(clean.shape(), (2, 2));
        let tsv = write_delimited_str(&["a".into(), "b".into()], &clean, '\t').unwrap();
        assert!(tsv.starts_with("a\tb\n1\t2\n5\t6\n"));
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
