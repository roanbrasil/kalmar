# kalmar-text

Lightweight text processing for RAG and NLP: tokenization, overlapping chunking, and Okapi BM25 ranking.

## Example

```rust
use kalmar_text::{chunk_text, Bm25Index};

let docs = ["rust ml toolkit", "python notebooks"];
let idx = Bm25Index::build(&docs).unwrap();
let top = idx.top_k("rust ml", 1);
let chunks = chunk_text("abcdefghij", 4, 2).unwrap();
```
