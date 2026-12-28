//! Read SafeTensors in bounded row blocks. Only the index and file handles
//! live for the whole generation; weights never need a full-model allocation.
use crate::Result;
use safetensors::tensor::{Dtype, Metadata};
use serde::Deserialize;
use std::{
    collections::{BTreeMap, HashMap},
    fs::File,
    io::{Read, Seek, SeekFrom},
    path::Path,
};

const HEADER_LIMIT: usize = 16 << 20;
pub fn read_json<T: serde::de::DeserializeOwned>(path: &Path) -> Result<T> {
    let mut raw = Vec::new();
    File::open(path)?
        .take((HEADER_LIMIT + 1) as u64)
        .read_to_end(&mut raw)?;
    if raw.len() > HEADER_LIMIT {
        return Err("JSON exceeds 16 MiB".into());
    }
    Ok(serde_json::from_slice(&raw)?)
}

#[derive(Deserialize)]
struct Index {
    weight_map: BTreeMap<String, String>,
}
struct Weight {
    file: usize,
    offset: u64,
    shape: Vec<usize>,
    dtype: Dtype,
}
pub struct Store {
    #[cfg(feature = "cuda")]
    pub gpu: Option<crate::cuda::Gpu>,
    files: Vec<File>,
    weights: HashMap<String, Weight>,
    buffer: Vec<u8>,
    pub bytes_read: u64,
}

impl Store {
    pub fn open(dir: &Path) -> Result<Self> {
        let index = dir.join("model.safetensors.index.json");
        let map = if index.exists() {
            Some(read_json::<Index>(&index)?.weight_map)
        } else {
            None
        };
        let mut parts = std::collections::BTreeSet::new();
        if let Some(m) = &map {
            parts.extend(m.values().map(String::as_str));
        } else {
            parts.insert("model.safetensors");
        }
        if parts.is_empty() || parts.len() > 256 {
            return Err("Expected 1–256 weight files".into());
        }
        let mut files = vec![];
        let mut weights = HashMap::new();
        for name in parts {
            if !name.ends_with(".safetensors")
                || Path::new(name).file_name().and_then(|s| s.to_str()) != Some(name)
            {
                return Err("Invalid shard filename".into());
            }
            let mut file = File::open(dir.join(name))?;
            let mut prefix = [0; 8];
            file.read_exact(&mut prefix)?;
            let size = usize::try_from(u64::from_le_bytes(prefix))?;
            if size > HEADER_LIMIT {
                return Err("SafeTensors header exceeds 16 MiB".into());
            }
            let mut header = vec![0; size];
            file.read_exact(&mut header)?;
            let meta: Metadata = serde_json::from_slice(&header)?;
            let start = (8 + size) as u64;
            if start.checked_add(meta.data_len() as u64) != Some(file.metadata()?.len()) {
                return Err("Invalid SafeTensors file length".into());
            }
            for (key, t) in meta.tensors() {
                if map
                    .as_ref()
                    .is_some_and(|m| m.get(&key).map(String::as_str) != Some(name))
                {
                    return Err(format!("Shard index mismatch for {key}").into());
                }
                let w = Weight {
                    file: files.len(),
                    offset: start + t.data_offsets.0 as u64,
                    shape: t.shape.clone(),
                    dtype: t.dtype,
                };
                if weights.insert(key, w).is_some() {
                    return Err("Duplicate tensor".into());
                }
            }
            files.push(file);
        }
        if map.is_some_and(|m| m.len() != weights.len()) {
            return Err("Incomplete shard index".into());
        }
        Ok(Self {
            files,
            weights,
            #[cfg(feature = "cuda")]
            gpu: None,
            bytes_read: 0,
            buffer: vec![0; 1 << 20],
        })
    }
    pub fn check(&self, key: &str, shape: &[usize]) -> Result<()> {
        let w = self
            .weights
            .get(key)
            .ok_or_else(|| format!("Missing {key}"))?;
        if w.shape != shape || !matches!(w.dtype, Dtype::F32 | Dtype::BF16 | Dtype::F16) {
            return Err(format!("Unsupported shape or type for {key}").into());
        }
        Ok(())
    }
    fn rows(
        &mut self,
        key: &str,
        first: usize,
        count: usize,
        cols: usize,
        mut visit: impl FnMut(usize, &[f32]),
    ) -> Result<()> {
        let w = &self.weights[key];
        let width = if w.dtype == Dtype::F32 { 4 } else { 2 };
        let stride = cols * width;
        let file = &mut self.files[w.file];
        file.seek(SeekFrom::Start(w.offset + (first * stride) as u64))?;
        let mut row = vec![0.; cols];
        let block = self.buffer.len() / stride;
        for base in (0..count).step_by(block) {
            let data = &mut self.buffer[..(count - base).min(block) * stride];
            file.read_exact(data)?;
            self.bytes_read += data.len() as u64;
            for (i, b) in data.chunks_exact(stride).enumerate() {
                match w.dtype {
                    Dtype::BF16 => {
                        for (x, bytes) in row.iter_mut().zip(b.as_chunks::<2>().0) {
                            *x = f32::from_bits((u16::from_le_bytes(*bytes) as u32) << 16);
                        }
                    }
                    Dtype::F16 => {
                        for (x, bytes) in row.iter_mut().zip(b.as_chunks::<2>().0) {
                            *x = half::f16::from_le_bytes(*bytes).to_f32();
                        }
                    }
                    _ => {
                        for (x, bytes) in row.iter_mut().zip(b.as_chunks::<4>().0) {
                            *x = f32::from_le_bytes(*bytes);
                        }
                    }
                }
                visit(base + i, &row);
            }
        }
        Ok(())
    }
    pub fn vector(&mut self, key: &str, n: usize) -> Result<Vec<f32>> {
        self.check(key, &[n])?;
        let mut values = vec![];
        self.rows(key, 0, 1, n, |_, row| values.extend_from_slice(row))?;
        Ok(values)
    }
    pub fn embedding(&mut self, ids: &[usize], vocab: usize, n: usize) -> Result<Vec<f32>> {
        let key = "model.embed_tokens.weight";
        self.check(key, &[vocab, n])?;
        let mut out = Vec::with_capacity(ids.len() * n);
        for &id in ids {
            if id >= vocab {
                return Err("Token outside vocabulary".into());
            }
            self.rows(key, id, 1, n, |_, row| out.extend_from_slice(row))?;
        }
        Ok(out)
    }
    pub fn linear(&mut self, key: &str, x: &[f32], cols: usize, rows: usize) -> Result<Vec<f32>> {
        self.check(key, &[rows, cols])?;
        #[cfg(feature = "cuda")]
        if let Some(gpu) = &self.gpu {
            if !gpu.weights.contains_key(key) {
                let mut data = Vec::new();
                data.try_reserve_exact(rows * cols)?;
                self.rows(key, 0, rows, cols, |_, row| data.extend_from_slice(row))?;
                self.gpu.as_mut().unwrap().upload(key, &data)?;
            }
            return self.gpu.as_ref().unwrap().linear(key, x, cols, rows);
        }
        let mut out = vec![0.; x.len() / cols * rows];
        self.rows(key, 0, rows, cols, |i, w| {
            for (input, output) in x.chunks_exact(cols).zip(out.chunks_exact_mut(rows)) {
                let mut sums = [0f32; 8];
                let (a, ar) = input.as_chunks::<8>();
                let (b, br) = w.as_chunks::<8>();
                for (a, b) in a.iter().zip(b) {
                    for j in 0..8 {
                        sums[j] += a[j] * b[j];
                    }
                }
                output[i] =
                    sums.iter().sum::<f32>() + ar.iter().zip(br).map(|(a, b)| a * b).sum::<f32>();
            }
        })?;
        Ok(out)
    }
}
