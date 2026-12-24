# Kalmar Samples

Short copy-pasteable recipes demonstrating each Kalmar module.

## Classical ML (`kalmar-ml`)

```rust
use kalmar_core::{Estimator, Matrix, Predictor};
use kalmar_ml::LinearRegression;

let x = Matrix::new(4, 1, vec![1.0, 2.0, 3.0, 4.0])?;
let y = vec![3.0, 5.0, 7.0, 9.0];
let model = LinearRegression { lr: 0.05, epochs: 2000 }.fit(&x, &y)?;
let preds = model.predict(&Matrix::new(1, 1, vec![5.0])?)?;
```

## Autograd + Adam (`kalmar-tensor`)

```rust
use kalmar_tensor::autograd::Tape;
use kalmar_tensor::nn::{Adam, Optimizer};

let mut tape = Tape::new();
let x = tape.var(2.0);
let y = tape.var(3.0);
let xy = tape.mul(x, y);
let out = tape.relu(tape.add(xy, x));
let grads = tape.backward(out); // df/dx = 4.0, df/dy = 2.0

let mut params = vec![0.0];
let mut opt = Optimizer::Adam(Adam::new(1, 0.1));
opt.step(&mut params, &[grads[x.0]])?;
```
