# kalmar-viz

Declarative Vega-Lite v5 JSON chart specifications for standalone HTML and AIDE Studio.

## Example

```rust
use kalmar_viz::{bar_chart, confusion_matrix_spec};

let spec = bar_chart("Importance", &["age", "income"], &[0.4, 0.6], "score").unwrap();
let cm = confusion_matrix_spec(10, 2, 15, 3);
```
