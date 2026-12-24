# kalmar-notebook

Git-friendly Markdown executable notebook parser for **Kalmar** and **AIDE Studio**.

## Example

```rust
use kalmar_notebook::parse_notebook;

let nb = parse_notebook("# Title\n\n```rust\nlet x = 1;\n```\n");
assert_eq!(nb.cells.len(), 2);
```
