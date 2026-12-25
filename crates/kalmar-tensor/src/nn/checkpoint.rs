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
