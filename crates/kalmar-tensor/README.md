# kalmar-tensor

Lightweight dense `Tensor`, reverse-mode `autograd::Tape`, and neural network primitives (`softmax`, `cross_entropy`, `Linear`, `sgd_step`, `Adam`, `Optimizer`).

## Example

```rust
use kalmar_tensor::autograd::Tape;
use kalmar_tensor::nn::{Adam, Optimizer};

let mut tape = Tape::new();
let x = tape.var(2.0);
let y = tape.var(3.0);
let out = tape.relu(tape.add(tape.mul(x, y), x));
let grads = tape.backward(out);

let mut params = vec![0.0];
let mut opt = Optimizer::Adam(Adam::new(1, 0.1));
opt.step(&mut params, &[grads[x.0]]).unwrap();
```
