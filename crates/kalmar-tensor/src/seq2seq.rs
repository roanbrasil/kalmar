//! A small trainable encoder-decoder with inspectable intermediate tensors.
use crate::{
    autograd::{Tape, Var},
    execution::error,
    nn::{softmax, Optimizer, ParamId, Params},
    transformer::norm,
    Tensor,
};
use kalmar_core::Result;

struct Attention([ParamId; 4]);
struct FeedForward(ParamId, ParamId);
pub struct Model {
    source: ParamId,
    target: ParamId,
    positions: ParamId,
    encoder: Attention,
    decoder: Attention,
    cross: Attention,
    enc_ff: FeedForward,
    dec_ff: FeedForward,
    heads: usize,
    limit: usize,
}
pub struct Projections {
    pub q: Tensor,
    pub k: Tensor,
    pub v: Tensor,
    heads: usize,
    masked: bool,
}
impl Projections {
    /// Scaled dot products before softmax, including the causal mask.
    pub fn scores(&self, head: usize) -> Result<Tensor> {
        if head >= self.heads {
            return Err(error("invalid head"));
        }
        let width = self.q.shape()[1] / self.heads;
        let cols = head * width..(head + 1) * width;
        let q = self.q.slice_axis(1, cols.clone())?;
        let k = self.k.slice_axis(1, cols)?;
        let mut s = q.matmul(&k.transpose()?)?.scale(1. / (width as f64).sqrt());
        if self.masked {
            let n = s.shape()[1];
            for (i, row) in s.data.chunks_mut(n).enumerate() {
                row[i + 1..].fill(f64::NEG_INFINITY);
            }
        }
        Ok(s)
    }
    pub fn weights(&self, head: usize) -> Result<Tensor> {
        let mut s = self.scores(head)?;
        let n = s.shape()[1];
        for row in s.data.chunks_mut(n) {
            row.copy_from_slice(&softmax(row)?);
        }
        Ok(s)
    }
}
pub struct Trace {
    pub embedding: Tensor,
    pub positioned: Tensor,
    pub encoder: Projections,
    pub memory: Tensor,
    pub decoder: Projections,
    pub cross: Projections,
    pub hidden: Tensor,
    pub logits: Tensor,
}
impl Attention {
    fn apply(
        &self,
        t: &mut Tape,
        x: Var,
        memory: Option<Var>,
        heads: usize,
        masked: bool,
    ) -> Result<(Var, Projections)> {
        let [wq, wk, wv, wo] = self.0.map(|id| t.param(id));
        let z = norm(t, x)?;
        let src = memory.unwrap_or(z);
        let q = t.matmul(z, wq)?;
        let k = t.matmul(src, wk)?;
        let v = t.matmul(src, wv)?;
        let y = if masked {
            t.flash(q, k, v, heads)?
        } else {
            t.attend(q, k, v, heads)?
        };
        let y = t.matmul(y, wo)?;
        let result = t.add(x, y)?;
        Ok((
            result,
            Projections {
                q: t.value(q).clone(),
                k: t.value(k).clone(),
                v: t.value(v).clone(),
                heads,
                masked,
            },
        ))
    }
}
impl FeedForward {
    fn apply(&self, t: &mut Tape, x: Var) -> Result<Var> {
        let z = norm(t, x)?;
        let a = t.param(self.0);
        let b = t.param(self.1);
        let y = t.matmul(z, a)?;
        let y = t.relu(y);
        let y = t.matmul(y, b)?;
        t.add(x, y)
    }
}
impl Model {
    pub fn new(p: &mut Params, vocab: usize, limit: usize, d: usize, heads: usize) -> Result<Self> {
        if !(2..=4096).contains(&vocab)
            || !(1..=512).contains(&limit)
            || !(1..=512).contains(&d)
            || heads == 0
            || !d.is_multiple_of(heads)
        {
            return Err(error("invalid encoder-decoder dimensions"));
        }
        let mut init = |n, m| p.add_uniform(vec![n, m], 1. / (d as f64).sqrt());
        let [encoder, decoder, cross] =
            std::array::from_fn(|_| Attention(std::array::from_fn(|_| init(d, d))));
        let [enc_ff, dec_ff] = std::array::from_fn(|_| FeedForward(init(d, d * 2), init(d * 2, d)));
        Ok(Self {
            source: init(vocab, d),
            target: init(vocab, d),
            positions: init(limit, d),
            encoder,
            decoder,
            cross,
            enc_ff,
            dec_ff,
            heads,
            limit,
        })
    }
    fn forward(&self, t: &mut Tape, source: &[usize], prefix: &[usize]) -> Result<(Var, Trace)> {
        if [source, prefix]
            .iter()
            .any(|x| x.is_empty() || x.len() > self.limit)
        {
            return Err(error("invalid sequence length"));
        }
        let s = t.param(self.source);
        let d = t.param(self.target);
        let p = t.param(self.positions);
        let embed = t.embedding(s, source)?;
        let pos = t.embedding(p, &(0..source.len()).collect::<Vec<_>>())?;
        let x = t.add(embed, pos)?;
        let (z, encoder) = self.encoder.apply(t, x, None, self.heads, false)?;
        let z = self.enc_ff.apply(t, z)?;
        let memory = norm(t, z)?;
        let tokens = t.embedding(d, prefix)?;
        let pos = t.embedding(p, &(0..prefix.len()).collect::<Vec<_>>())?;
        let y = t.add(tokens, pos)?;
        let (y, decoder) = self.decoder.apply(t, y, None, self.heads, true)?;
        let (y, cross) = self.cross.apply(t, y, Some(memory), self.heads, false)?;
        let y = self.dec_ff.apply(t, y)?;
        let hidden = norm(t, y)?;
        let logits = t.matmul_transposed(hidden, d)?;
        Ok((
            logits,
            Trace {
                embedding: t.value(embed).clone(),
                positioned: t.value(x).clone(),
                encoder,
                memory: t.value(memory).clone(),
                decoder,
                cross,
                hidden: t.value(hidden).clone(),
                logits: t.value(logits).clone(),
            },
        ))
    }
    pub fn inspect(&self, p: &Params, source: &[usize], prefix: &[usize]) -> Result<Trace> {
        Ok(self.forward(&mut Tape::with_params(p), source, prefix)?.1)
    }
    pub fn train(
        &self,
        p: &mut Params,
        opt: &mut Optimizer,
        source: &[usize],
        target: &[usize],
    ) -> Result<f64> {
        if target.len() < 2 {
            return Err(error("target requires start and end tokens"));
        }
        let mut t = Tape::with_params(p);
        let (y, _) = self.forward(&mut t, source, &target[..target.len() - 1])?;
        let loss = t.cross_entropy(y, &target[1..])?;
        let value = t.value(loss).data()[0];
        let gradients = t.backward(loss)?;
        opt.apply(p, &gradients)?;
        Ok(value)
    }
    pub fn generate(
        &self,
        p: &Params,
        source: &[usize],
        bos: usize,
        eos: usize,
    ) -> Result<Vec<usize>> {
        let mut ids = vec![bos];
        for _ in 0..self.limit {
            let trace = self.inspect(p, source, &ids)?;
            let next = distribution(&trace.logits, 1., 1, 1.)?[0].0;
            ids.push(next);
            if next == eos {
                break;
            }
        }
        Ok(ids)
    }
}
/// Last-token probabilities after temperature, top-k and nucleus filtering.
pub fn distribution(
    logits: &Tensor,
    temperature: f64,
    k: usize,
    p: f64,
) -> Result<Vec<(usize, f64)>> {
    let [n, v] = *logits.shape() else {
        return Err(error("expected matrix"));
    };
    if n == 0
        || v == 0
        || k == 0
        || !temperature.is_finite()
        || temperature <= 0.
        || !(p > 0. && p <= 1.)
    {
        return Err(error("invalid sampling parameters"));
    }
    let row = &logits.data()[(n - 1) * v..];
    if row.iter().any(|x| !x.is_finite()) {
        return Err(error("invalid logits"));
    }
    let mut ids: Vec<_> = (0..v).collect();
    ids.sort_by(|&a, &b| row[b].total_cmp(&row[a]));
    ids.truncate(k);
    let weights = softmax(
        &ids.iter()
            .map(|&i| (row[i] - row[ids[0]]) / temperature)
            .collect::<Vec<_>>(),
    )?;
    let mut total = 0.;
    let mut keep = vec![];
    for (i, x) in ids.into_iter().zip(weights) {
        keep.push((i, x));
        total += x;
        if total >= p {
            break;
        }
    }
    for (_, x) in &mut keep {
        *x /= total
    }
    Ok(keep)
}
