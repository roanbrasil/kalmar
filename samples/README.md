# Kalmar Samples

Short copy-pasteable recipes demonstrating each Kalmar module.

## Classical ML (`kalmar-ml`)

```rust
use kalmar_core::{Estimator, Matrix, Predictor};
use kalmar_ml::LinearRegression;

let x = Matrix::new(4, 1, vec![1.0, 2.0, 3.0, 4.0])?;
let y = vec![3.0, 5.0, 7.0, 9.0];
let model = LinearRegression.fit(&x, &y)?;
let preds = model.predict(&Matrix::new(1, 1, vec![5.0])?)?;
```

## Train a neural network (`kalmar-tensor`)

```rust
use kalmar_tensor::Tensor;
use kalmar_tensor::autograd::Tape;
use kalmar_tensor::nn::{Adam, Mlp, Optimizer, Params};

// XOR with one hidden layer.
let x = Tensor::from_vec(vec![4, 2], vec![0., 0., 0., 1., 1., 0., 1., 1.])?;
let y = [0, 1, 1, 0];
let mut params = Params::new(42);
let model = Mlp::new(&mut params, &[2, 16, 2])?;
let mut optimizer = Optimizer::Adam(Adam::new(params.numel(), 0.05));

for _ in 0..300 {
    let mut tape = Tape::with_params(&params);
    let input = tape.constant(x.clone());
    let logits = model.forward(&mut tape, input)?;
    let loss = tape.cross_entropy(logits, &y)?;
    let gradients = tape.backward(loss)?;
    optimizer.apply(&mut params, &gradients)?;
}
```
