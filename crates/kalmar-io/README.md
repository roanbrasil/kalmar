# kalmar-io

Pure-Rust CSV reader/writer producing `kalmar_core::Matrix`.

## Example

```rust
use kalmar_io::{read_csv_str, write_csv_str};

let (headers, matrix) = read_csv_str("x,y\n1.0,2.5\n3.0,4.5\n", true).unwrap();
let csv = write_csv_str(&headers, &matrix).unwrap();
```

## Polars, Parquet and NumPy

Enable the optional `polars` feature on the workspace path dependency. The feature enables Polars 0.51, Parquet and NPZ. For just NumPy archives, use `npz`. The default build only depends on kalmar-core.

```rust
use kalmar_io::{dataframe_to_matrix, matrix_to_dataframe, read_npz, read_parquet};

let (_names, x) = read_parquet("tests/data/samples.parquet")?;
let frame = matrix_to_dataframe(&x, &["left", "right"])?;
assert_eq!(dataframe_to_matrix(&frame)?, x);
let _labels = read_npz("tests/data/samples.npz", "y")?;
# Ok::<(), kalmar_core::KalmarError>(())
```

Matrix conversion keeps row and column order and converts primitive numeric columns to f64. Integers outside the exact f64 range may lose precision. Use `read_parquet_frame` to select columns or handle nulls before converting. Pass an empty name slice for generated column names. NPZ input accepts compressed or uncompressed files, vectors as single columns and matrices in C or Fortran order. Use `npz_names` to discover keys. Read only trusted files that fit in memory.

Run `cargo test -p kalmar-io --features polars`. Rebuild the small checked-in fixtures with `python3 tests/data/generate.py` from the crate directory using NumPy and PyArrow.
