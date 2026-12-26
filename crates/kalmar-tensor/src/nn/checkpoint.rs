//! Bounded, data-only snapshots for round trips through a text REPL.
//! Each word is 16 hex digits. The version and type precede the payload.
use super::{KalmarError, Params, Result, Tensor};
use std::fmt::Write;

const LIMIT: usize = 1024 * 1024;
const MAX_RANK: usize = 32;
const MAX_PARAMS: usize = 4096;

fn invalid() -> KalmarError {
    KalmarError::InvalidParameter {
        name: "checkpoint",
        reason: "invalid type, size, shape or payload (maximum 1 MiB encoded)".into(),
    }
}

fn word(s: &mut &str) -> Result<u64> {
    let (head, tail) = s.split_at_checked(16).ok_or_else(invalid)?;
    if !head.bytes().all(|x| x.is_ascii_hexdigit()) {
        return Err(invalid());
    }
    *s = tail;
    u64::from_str_radix(head, 16).map_err(|_| invalid())
}

fn count(s: &mut &str, max: usize) -> Result<usize> {
    let n = usize::try_from(word(s)?).map_err(|_| invalid())?;
    if n > max {
        return Err(invalid());
    }
    Ok(n)
}

fn payload<'a>(s: &'a str, tag: &str) -> Result<&'a str> {
    if s.len() > LIMIT {
        return Err(invalid());
    }
    s.strip_prefix(tag).ok_or_else(invalid)
}

fn encode(t: &Tensor, out: &mut String) -> Result<()> {
    if t.shape.len() > MAX_RANK
        || t.data.len() > LIMIT / 16
        || out.len() + 16 * (1 + t.shape.len() + t.data.len()) > LIMIT
    {
        return Err(invalid());
    }
    write!(out, "{:016x}", t.shape.len()).unwrap();
    for d in &t.shape {
        write!(out, "{d:016x}").unwrap();
    }
    for x in &t.data {
        write!(out, "{:016x}", x.to_bits()).unwrap();
    }
    Ok(())
}

fn decode(s: &mut &str) -> Result<Tensor> {
    let rank = count(s, MAX_RANK)?;
    let shape = (0..rank)
        .map(|_| count(s, usize::MAX))
        .collect::<Result<Vec<_>>>()?;
    let len = crate::axes::size(&shape)?;
    if len > s.len() / 16 {
        return Err(invalid());
    }
    let values = (0..len)
        .map(|_| word(s).map(f64::from_bits))
        .collect::<Result<Vec<_>>>()?;
    Tensor::from_vec(shape, values)
}

impl Tensor {
    /// Save shape and exact f64 bits, including NaN payloads and signed zeros.
    pub fn checkpoint_hex(&self) -> Result<String> {
        let mut out = String::from("0101");
        encode(self, &mut out)?;
        Ok(out)
    }
    /// Restore a dense f64 tensor. Reject incompatible versions and trailing data.
    pub fn from_checkpoint_hex(s: &str) -> Result<Self> {
        let mut rest = payload(s, "0101")?;
        let tensor = decode(&mut rest)?;
        if !rest.is_empty() {
            return Err(invalid());
        }
        Ok(tensor)
    }
}

impl Params {
    /// Save weights in ParamId order and the initialization generator state.
    /// Optimizer state and model architecture are separate.
    pub fn checkpoint_hex(&self) -> Result<String> {
        if self.len() > MAX_PARAMS {
            return Err(invalid());
        }
        let mut out = format!("0102{:016x}{:016x}", self.random_state, self.len());
        for t in &self.tensors {
            encode(t, &mut out)?;
        }
        Ok(out)
    }
    /// Restore all weights into a new parameter set.
    pub fn from_checkpoint_hex(s: &str) -> Result<Self> {
        let mut rest = payload(s, "0102")?;
        let mut result = Self::new(word(&mut rest)?);
        let n = count(&mut rest, MAX_PARAMS)?;
        for _ in 0..n {
            result.add(decode(&mut rest)?);
        }
        if !rest.is_empty() {
            return Err(invalid());
        }
        Ok(result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn exact_bits_and_empty_axes() {
        for x in [0.0, -0.0, f64::INFINITY, f64::from_bits(0x7ff8000000001234)] {
            let saved = Tensor::scalar(x).checkpoint_hex().unwrap();
            let restored = Tensor::from_checkpoint_hex(&saved).unwrap();
            assert_eq!(restored.data()[0].to_bits(), x.to_bits());
            assert!(restored.shape().is_empty());
        }
        let empty = Tensor::zeros(vec![2, 0, 3]);
        assert_eq!(
            Tensor::from_checkpoint_hex(&empty.checkpoint_hex().unwrap()).unwrap(),
            empty
        );
    }
    #[test]
    fn next_parameter_is_reproducible() {
        let mut p = Params::new(35);
        p.add_uniform(vec![3, 4], 1.);
        p.add(Tensor::scalar(-42.));
        let saved = p.checkpoint_hex().unwrap();
        let mut q = Params::from_checkpoint_hex(&saved).unwrap();
        p.add_uniform(vec![4, 2], 0.5);
        q.add_uniform(vec![4, 2], 0.5);
        assert_eq!(p, q);
        assert!(Tensor::from_checkpoint_hex(&saved).is_err());
    }
    #[test]
    fn reject_malformed() {
        let s = Tensor::ones(vec![2, 3]).checkpoint_hex().unwrap();
        for len in 0..s.len() {
            assert!(Tensor::from_checkpoint_hex(&s[..len]).is_err());
        }
        for bad in [
            s + "00",
            "0101ffffffffffffffff".into(),
            "01010000000000000002ffffffffffffffff0000000000000002".into(),
            "0101é".into(),
        ] {
            assert!(Tensor::from_checkpoint_hex(&bad).is_err());
        }
        assert!(Tensor::ones(vec![65536]).checkpoint_hex().is_err());
    }
}

use super::{Adam, Optimizer};

/// Adam/AdamW training at an epoch boundary. Rebuild the model in ParamId order.
#[derive(Debug, Clone)]
pub struct TrainingState {
    pub params: Params,
    pub optimizer: Optimizer,
    losses: Vec<f64>,
}

impl TrainingState {
    pub fn resume(saved: Option<Self>, params: Params, lr: f64) -> Result<Self> {
        if let Some(state) = saved {
            if !state
                .params
                .tensors
                .iter()
                .map(Tensor::shape)
                .eq(params.tensors.iter().map(Tensor::shape))
            {
                return Err(invalid());
            }
            return Ok(state);
        }
        if !lr.is_finite() || lr <= 0.0 {
            return Err(invalid());
        }
        Ok(Self {
            optimizer: Optimizer::Adam(Adam::new(params.numel(), lr)),
            params,
            losses: vec![],
        })
    }
    pub fn finish_epoch(&mut self, loss: f64) -> Result<()> {
        if !loss.is_finite() || self.losses.len() as u64 >= self.steps() {
            return Err(invalid());
        }
        self.losses.push(loss);
        Ok(())
    }
    pub fn losses(&self) -> &[f64] {
        &self.losses
    }
    pub fn epochs(&self) -> usize {
        self.losses.len()
    }
    pub fn steps(&self) -> u64 {
        match &self.optimizer {
            Optimizer::Adam(a) => a.t,
            _ => 0,
        }
    }
    fn validate(&self) -> Result<&Adam> {
        let Optimizer::Adam(a) = &self.optimizer else {
            return Err(invalid());
        };
        if a.t > i64::MAX as u64
            || a.t < self.epochs() as u64
            || a.m.len() != self.params.numel()
            || a.v.len() != a.m.len()
            || !(0.0..1.0).contains(&a.beta1)
            || !(0.0..1.0).contains(&a.beta2)
            || a.lr <= 0.
            || a.eps <= 0.
            || a.weight_decay < 0.
            || ![a.lr, a.eps, a.weight_decay].iter().all(|x| x.is_finite())
            || a.v.iter().any(|x| *x < 0.)
            || !a
                .m
                .iter()
                .chain(&a.v)
                .chain(&self.losses)
                .chain(self.params.tensors.iter().flat_map(|t| t.data()))
                .all(|x| x.is_finite())
        {
            return Err(invalid());
        }
        Ok(a)
    }
    pub fn checkpoint_hex(&self) -> Result<String> {
        let a = self.validate()?;
        let weights = self.params.checkpoint_hex()?;
        if 4 + weights.len() + 16 * (8 + 2 * a.m.len() + self.epochs()) > LIMIT {
            return Err(invalid());
        }
        let mut out = format!("0103{:016x}{:016x}{:016x}", a.t, self.epochs(), a.m.len());
        for x in [a.lr, a.beta1, a.beta2, a.eps, a.weight_decay]
            .iter()
            .chain(&self.losses)
            .chain(&a.m)
            .chain(&a.v)
        {
            write!(out, "{:016x}", x.to_bits()).unwrap();
        }
        out.push_str(&weights);
        Ok(out)
    }
    pub fn from_checkpoint_hex(s: &str) -> Result<Self> {
        let mut rest = payload(s, "0103")?;
        let t = word(&mut rest)?;
        let epochs = count(&mut rest, LIMIT / 16)?;
        let n = count(&mut rest, LIMIT / 32)?;
        let mut number = || word(&mut rest).map(f64::from_bits);
        let (lr, beta1, beta2, eps, weight_decay) =
            (number()?, number()?, number()?, number()?, number()?);
        let losses = (0..epochs).map(|_| number()).collect::<Result<Vec<_>>>()?;
        let mut moments = Vec::new();
        for _ in 0..2 * n {
            moments.push(f64::from_bits(word(&mut rest)?));
        }
        let params = Params::from_checkpoint_hex(rest)?;
        if moments.len() != 2 * params.numel() {
            return Err(invalid());
        }
        let v = moments.split_off(params.numel());
        let state = Self {
            params,
            losses,
            optimizer: Optimizer::Adam(Adam {
                lr,
                beta1,
                beta2,
                eps,
                weight_decay,
                m: moments,
                v,
                t,
            }),
        };
        state.validate()?;
        Ok(state)
    }
}

mod binary;
mod dense;
pub mod fit;

impl TrainingState {
    /// One full-batch MSE update for a single bias-free linear layer.
    /// Both GEMMs use the chosen engine. Adam and the loss reduction run on CPU.
    pub fn linear_epoch(
        &mut self,
        engine: crate::execution::Engine,
        x: &Tensor,
        y: &Tensor,
    ) -> Result<f64> {
        use crate::execution::Precision;
        if self.params.len() != 1
            || x.shape.len() != 2
            || y.shape.len() != 2
            || y.numel() == 0
            || self.params.tensors[0].shape != [x.shape[1], y.shape[1]]
            || x.shape[0] != y.shape[0]
        {
            return Err(crate::execution::error(
                "expected X[batch,in], W[in,out], Y[batch,out]",
            ));
        }
        self.validate()?;
        let pred = engine.matmul(x, &self.params.tensors[0], Precision::F32)?;
        let diff = pred.sub(y)?;
        let loss = diff.data.iter().map(|x| x * x).sum::<f64>() / y.numel() as f64;
        let grad = engine
            .matmul(&x.transpose()?, &diff, Precision::F32)?
            .scale(2. / y.numel() as f64);
        if !loss.is_finite() || !grad.data.iter().all(|v| v.is_finite()) {
            return Err(crate::execution::error("nonfinite linear update"));
        }
        self.optimizer
            .step(&mut self.params.tensors[0].data, &grad.data)?;
        self.finish_epoch(loss)?;
        Ok(loss)
    }
}
