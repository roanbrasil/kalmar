# kalmar

Umbrella crate for **Kalmar** — the missing middle of the Rust AI/ML stack.

```bash
cargo add kalmar --path ../kalmar/crates/kalmar
```

In the 0.3.0 checkout, run `cargo run --locked -p kalmar --example training_controls` for a CPU training example or `cargo run --locked -p kalmar --example end_to_end` for a regression pipeline.

## Example

```rust
use kalmar::metrics::f1_score;
use kalmar::stats::psi;

let f1 = f1_score(&[true, false, true], &[true, false, false]).unwrap();
let drift = psi(&[0.5, 0.3, 0.2], &[0.4, 0.4, 0.2]).unwrap();
```
