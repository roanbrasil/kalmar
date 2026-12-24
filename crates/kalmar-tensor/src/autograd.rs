//! Minimal reverse-mode autograd tape (educational / PyTorch-style dynamic graph).

/// Node index inside a [`Tape`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Var(pub usize);

#[derive(Debug, Clone, Copy)]
enum Op {
    Leaf,
    Add(usize, usize),
    Mul(usize, usize),
    Relu(usize),
}

/// Dynamic computation graph supporting reverse-mode differentiation (`backward`).
#[derive(Debug, Default)]
pub struct Tape {
    values: Vec<f64>,
    ops: Vec<Op>,
}

impl Tape {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn var(&mut self, value: f64) -> Var {
        let id = self.values.len();
        self.values.push(value);
        self.ops.push(Op::Leaf);
        Var(id)
    }

    pub fn value(&self, v: Var) -> f64 {
        self.values[v.0]
    }

    pub fn add(&mut self, a: Var, b: Var) -> Var {
        let id = self.values.len();
        self.values.push(self.values[a.0] + self.values[b.0]);
        self.ops.push(Op::Add(a.0, b.0));
        Var(id)
    }

    pub fn mul(&mut self, a: Var, b: Var) -> Var {
        let id = self.values.len();
        self.values.push(self.values[a.0] * self.values[b.0]);
        self.ops.push(Op::Mul(a.0, b.0));
        Var(id)
    }

    pub fn relu(&mut self, a: Var) -> Var {
        let id = self.values.len();
        self.values.push(self.values[a.0].max(0.0));
        self.ops.push(Op::Relu(a.0));
        Var(id)
    }

    /// Computes gradients of `target` with respect to every variable in the tape.
    pub fn backward(&self, target: Var) -> Vec<f64> {
        let mut grads = vec![0.0; self.values.len()];
        grads[target.0] = 1.0;
        for id in (0..self.ops.len()).rev() {
            let g = grads[id];
            if g == 0.0 {
                continue;
            }
            match self.ops[id] {
                Op::Leaf => {}
                Op::Add(a, b) => {
                    grads[a] += g;
                    grads[b] += g;
                }
                Op::Mul(a, b) => {
                    grads[a] += g * self.values[b];
                    grads[b] += g * self.values[a];
                }
                Op::Relu(a) => {
                    if self.values[a] > 0.0 {
                        grads[a] += g;
                    }
                }
            }
        }
        grads
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn autograd_computes_exact_gradients() {
        // f(x, y) = relu(x * y + x) at x=2, y=3 -> f=8, df/dx = y+1 = 4, df/dy = x = 2
        let mut tape = Tape::new();
        let x = tape.var(2.0);
        let y = tape.var(3.0);
        let xy = tape.mul(x, y);
        let sum = tape.add(xy, x);
        let out = tape.relu(sum);
        let grads = tape.backward(out);
        assert!((tape.value(out) - 8.0).abs() < 1e-12);
        assert!((grads[x.0] - 4.0).abs() < 1e-12);
        assert!((grads[y.0] - 2.0).abs() < 1e-12);
    }
}
