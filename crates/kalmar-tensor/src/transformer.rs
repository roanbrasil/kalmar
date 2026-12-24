//! Causal decoder. Recompute probabilities in backward, retaining no T by T matrix.
use super::{
    autograd::{Tape, Var},
    execution::error,
    nn::{ParamId, Params},
    *,
};
pub(crate) fn dimensions(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    h: usize,
) -> Result<(usize, usize, usize)> {
    let [t, d] = *q.shape() else {
        return Err(error("expected [time, width]"));
    };
    if k.shape() != q.shape()
        || v.shape() != q.shape()
        || h == 0
        || d == 0
        || t == 0
        || !d.is_multiple_of(h)
    {
        return Err(error("invalid attention dimensions"));
    }
    Ok((t, d, d / h))
}
fn score(q: &[f64], k: &[f64]) -> f64 {
    q.iter().zip(k).map(|(x, y)| x * y).sum::<f64>() / (q.len() as f64).sqrt()
}
pub fn flash(q: &Tensor, k: &Tensor, v: &Tensor, h: usize) -> Result<Tensor> {
    dimensions(q, k, v, h)?;
    attention(q, k, v, h, true)
}
pub(crate) fn attention(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    h: usize,
    causal: bool,
) -> Result<Tensor> {
    let (t, d, w) = dimensions(q, q, q, h)?;
    let (keys, width, _) = dimensions(k, k, v, h)?;
    if width != d || (causal && t != keys) {
        return Err(error("incompatible key dimensions"));
    }
    let mut out = Tensor::zeros(q.shape.clone());
    for i in 0..t {
        for head in 0..h {
            let off = head * w;
            let row = i * d + off;
            let dst = &mut out.data[row..row + w];
            let mut max = f64::NEG_INFINITY;
            let mut sum = 0.;
            let end = if causal { i + 1 } else { keys };
            for tile in (0..end).step_by(32) {
                let mut scores = [0.; 32];
                let mut next = max;
                let active = &mut scores[..(end - tile).min(32)];
                for (j, s) in active.iter_mut().enumerate() {
                    let pos = (tile + j) * d + off;
                    *s = score(&q.data[row..row + w], &k.data[pos..pos + w]);
                    next = next.max(*s);
                }
                let correction = (max - next).exp();
                sum *= correction;
                for x in dst.iter_mut() {
                    *x *= correction
                }
                for (j, s) in active.iter().enumerate() {
                    let p = (s - next).exp();
                    sum += p;
                    for (l, x) in dst.iter_mut().enumerate() {
                        *x += p * v.data[(tile + j) * d + off + l];
                    }
                }
                max = next;
            }
            for x in dst {
                *x /= sum
            }
        }
    }
    Ok(out)
}
pub(crate) fn backward(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    h: usize,
    out: &Tensor,
    g: &Tensor,
    causal: bool,
) -> Result<[Tensor; 3]> {
    let (t, d, w) = dimensions(q, q, q, h)?;
    let [mut dq, mut dk, mut dv] = [q, k, v].map(|x| Tensor::zeros(x.shape.clone()));
    for i in 0..t {
        for head in 0..h {
            let row = i * d + head * w;
            let count = if causal { i + 1 } else { k.shape()[0] };
            let logits: Vec<_> = (0..count)
                .map(|j| {
                    let b = j * d + head * w;
                    score(&q.data[row..row + w], &k.data[b..b + w])
                })
                .collect();
            for (j, p) in nn::softmax(&logits)?.into_iter().enumerate() {
                let b = j * d + head * w;
                let ds = p
                    * (0..w)
                        .map(|l| g.data[row + l] * (v.data[b + l] - out.data[row + l]))
                        .sum::<f64>()
                    / (w as f64).sqrt();
                for l in 0..w {
                    dq.data[row + l] += ds * k.data[b + l];
                    dk.data[b + l] += ds * q.data[row + l];
                    dv.data[b + l] += p * g.data[row + l];
                }
            }
        }
    }
    Ok([dq, dk, dv])
}

/// Single pre-norm transformer block, learned positions and tied token embeddings.
pub struct Decoder {
    vocab: usize,
    context: usize,
    heads: usize,
    weights: [ParamId; 8],
}
impl Decoder {
    pub fn new(
        params: &mut Params,
        vocab: usize,
        context: usize,
        width: usize,
        heads: usize,
    ) -> Result<Self> {
        if !(2..=65536).contains(&vocab)
            || !(1..=4096).contains(&context)
            || !(1..=1024).contains(&width)
            || heads == 0
            || !width.is_multiple_of(heads)
        {
            return Err(error("invalid decoder configuration"));
        }
        let mut init = |a, b| params.add_uniform(vec![a, b], 1. / (a as f64).sqrt());
        let d = width;
        Ok(Self {
            vocab,
            context,
            heads,
            weights: [
                init(vocab, d),
                init(context, d),
                init(d, d),
                init(d, d),
                init(d, d),
                init(d, d),
                init(d, d * 2),
                init(d * 2, d),
            ],
        })
    }
    pub fn logits(&self, tape: &mut Tape, tokens: &[usize]) -> Result<Var> {
        let n = tokens.len();
        if n == 0 || n > self.context || tokens.iter().any(|&x| x >= self.vocab) {
            return Err(error("invalid token or context"));
        }
        let [emb, pos, q, k, v, proj, up, down] = self.weights.map(|id| tape.param(id));
        let a = tape.embedding(emb, tokens)?;
        let b = tape.embedding(pos, &(0..n).collect::<Vec<_>>())?;
        let x = tape.add(a, b)?;
        let z = norm(tape, x)?;
        let q = tape.matmul(z, q)?;
        let k = tape.matmul(z, k)?;
        let v = tape.matmul(z, v)?;
        let y = tape.flash(q, k, v, self.heads)?;
        let y = tape.matmul(y, proj)?;
        let x = tape.add(x, y)?;
        let z = norm(tape, x)?;
        let y = tape.matmul(z, up)?;
        let gate = tape.sigmoid(y);
        let y = tape.mul(y, gate)?;
        let y = tape.matmul(y, down)?;
        let x = tape.add(x, y)?;
        let x = norm(tape, x)?;
        tape.matmul_transposed(x, emb)
    }
    pub fn train(
        &self,
        params: &mut Params,
        opt: &mut nn::Optimizer,
        tokens: &[usize],
    ) -> Result<f64> {
        if tokens.len() < 2 {
            return Err(error("two tokens required"));
        }
        let mut tape = Tape::with_params(params);
        let logits = self.logits(&mut tape, &tokens[..tokens.len() - 1])?;
        let loss = tape.cross_entropy(logits, &tokens[1..])?;
        let value = tape.value(loss).data()[0];
        let grad = tape.backward(loss)?;
        opt.apply(params, &grad)?;
        Ok(value)
    }
    pub fn next(&self, params: &Params, tokens: &[usize]) -> Result<usize> {
        let mut tape = Tape::with_params(params);
        let y = self.logits(&mut tape, tokens)?;
        let row = tape
            .value(y)
            .data()
            .rchunks_exact(self.vocab)
            .next()
            .unwrap();
        Ok((0..self.vocab)
            .max_by(|&a, &b| row[a].total_cmp(&row[b]))
            .unwrap())
    }
}
pub(super) fn norm(t: &mut Tape, x: Var) -> Result<Var> {
    let width = t.value(x).shape()[1];
    let sq = t.mul(x, x)?;
    let sum = t.sum_axis(sq, 1)?;
    let mean = t.scale(sum, 1. / width as f64);
    let eps = t.constant(Tensor::scalar(1e-6));
    let m = t.add(mean, eps)?;
    let log = t.ln(m);
    let half = t.scale(log, -0.5);
    let inv = t.exp(half);
    t.mul(x, inv)
}
