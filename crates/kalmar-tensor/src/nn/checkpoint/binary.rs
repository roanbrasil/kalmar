//! Little-endian, versioned Adam checkpoints. No text or intermediate model buffer.
use super::{Adam, Optimizer, Params, Tensor, TrainingState, MAX_PARAMS, MAX_RANK};
use std::{
    fs::{self, File},
    io::{self, BufReader, BufWriter, Read, Write},
    path::Path,
};
const MAGIC: &[u8; 8] = b"KLMADAM1";
fn bad() -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, "invalid Kalmar Adam checkpoint")
}
fn word(r: &mut impl Read) -> io::Result<u64> {
    let mut bytes = [0; 8];
    r.read_exact(&mut bytes)?;
    Ok(u64::from_le_bytes(bytes))
}
fn count(r: &mut impl Read, limit: usize) -> io::Result<usize> {
    usize::try_from(word(r)?)
        .ok()
        .filter(|n| *n <= limit)
        .ok_or_else(bad)
}
fn values(r: &mut impl Read, n: usize) -> io::Result<Vec<f64>> {
    let mut v = Vec::new();
    for _ in 0..n {
        let x = f64::from_bits(word(r)?);
        v.try_reserve(1).map_err(io::Error::other)?;
        v.push(x);
    }
    Ok(v)
}

impl TrainingState {
    /// Replace path only after the complete checkpoint has reached disk.
    pub fn save_binary(&self, path: impl AsRef<Path>) -> io::Result<()> {
        let a = self.validate().map_err(|_| bad())?;
        if self.params.len() > MAX_PARAMS
            || self.params.tensors.iter().any(|t| t.shape.len() > MAX_RANK)
        {
            return Err(bad());
        }
        let path = path.as_ref();
        let mut tmp = path.as_os_str().to_owned();
        tmp.push(format!(".{}.tmp", std::process::id()));
        let mut w = BufWriter::new(File::create_new(&tmp)?);
        let result = (|| {
            w.write_all(MAGIC)?;
            for n in [
                a.t,
                self.epochs() as u64,
                self.params.random_state,
                self.params.len() as u64,
            ] {
                w.write_all(&n.to_le_bytes())?;
            }
            for x in [a.lr, a.beta1, a.beta2, a.eps, a.weight_decay]
                .iter()
                .chain(&self.losses)
            {
                w.write_all(&x.to_le_bytes())?;
            }
            for t in &self.params.tensors {
                for d in std::iter::once(t.shape.len()).chain(t.shape.iter().copied()) {
                    w.write_all(&(d as u64).to_le_bytes())?;
                }
                for x in &t.data {
                    w.write_all(&x.to_le_bytes())?;
                }
            }
            for x in a.m.iter().chain(&a.v) {
                w.write_all(&x.to_le_bytes())?;
            }
            w.flush()?;
            w.get_ref().sync_all()?;
            drop(w);
            fs::rename(&tmp, path)
        })();
        if result.is_err() {
            let _ = fs::remove_file(tmp);
        }
        result
    }

    /// Bound disk reads by the caller's byte budget, including all state and dimensions.
    pub fn load_binary(path: impl AsRef<Path>, max_bytes: u64) -> io::Result<Self> {
        let f = File::open(path)?;
        let len = f.metadata()?.len();
        if len > max_bytes {
            return Err(bad());
        }
        let mut r = BufReader::new(f.take(len));
        let mut magic = [0; 8];
        r.read_exact(&mut magic)?;
        if &magic != MAGIC {
            return Err(bad());
        }
        let t = word(&mut r)?;
        let epochs = count(&mut r, usize::MAX)?;
        let mut params = Params::new(word(&mut r)?);
        let n = count(&mut r, MAX_PARAMS)?;
        let h = values(&mut r, 5)?;
        let losses = values(&mut r, epochs)?;
        for _ in 0..n {
            let rank = count(&mut r, MAX_RANK)?;
            let shape = (0..rank)
                .map(|_| count(&mut r, usize::MAX))
                .collect::<io::Result<Vec<_>>>()?;
            let size = crate::axes::size(&shape).map_err(|_| bad())?;
            let data = values(&mut r, size)?;
            params.add(Tensor::from_vec(shape, data).map_err(|_| bad())?);
        }
        let m = values(&mut r, params.numel())?;
        let v = values(&mut r, params.numel())?;
        if r.read(&mut [0])? != 0 {
            return Err(bad());
        }
        let state = Self {
            params,
            losses,
            optimizer: Optimizer::Adam(Adam {
                lr: h[0],
                beta1: h[1],
                beta2: h[2],
                eps: h[3],
                weight_decay: h[4],
                m,
                v,
                t,
            }),
        };
        state.validate().map_err(|_| bad())?;
        Ok(state)
    }
}
