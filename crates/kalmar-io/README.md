# kalmar-io

Pure-Rust CSV reader/writer producing `kalmar_core::Matrix`.

## Example

```rust
use kalmar_io::{read_csv_str, write_csv_str};

let (headers, matrix) = read_csv_str("x,y\n1.0,2.5\n3.0,4.5\n", true).unwrap();
let csv = write_csv_str(&headers, &matrix).unwrap();
```
