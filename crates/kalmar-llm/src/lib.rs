//! Bounded CPU inference for dense Llama, Qwen2 and Qwen3 SafeTensors.
#[cfg(feature = "cuda")]
mod cuda;
mod store;
use serde::{Deserialize, Serialize};
use std::path::Path;
use store::Store;

pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;
const LIMIT: usize = 512;
#[derive(Deserialize)]
struct Config {
    model_type: String,
    hidden_size: usize,
    intermediate_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    num_key_value_heads: usize,
    head_dim: Option<usize>,
    vocab_size: usize,
    max_position_embeddings: usize,
    rms_norm_eps: f32,
    hidden_act: String,
    rope_theta: Option<f32>,
    rope_parameters: Option<serde_json::Value>,
    rope_scaling: Option<serde_json::Value>,
    #[serde(default)]
    tie_word_embeddings: bool,
    #[serde(default)]
    use_sliding_window: bool,
    #[serde(default)]
    attention_bias: bool,
    #[serde(default)]
    mlp_bias: bool,
    #[serde(default)]
    eos_token_id: serde_json::Value,
}
impl Config {
    fn validate(&self) -> Result<(usize, f32)> {
        let heads = self.num_attention_heads;
        let kv = self.num_key_value_heads;
        if !matches!(self.model_type.as_str(), "llama" | "qwen2" | "qwen3")
            || self.hidden_act != "silu"
            || self.use_sliding_window
            || self.mlp_bias
            || !(1..=256).contains(&heads)
            || kv == 0
            || !heads.is_multiple_of(kv)
            || !(1..=256).contains(&self.num_hidden_layers)
            || !(1..=16384).contains(&self.hidden_size)
            || !(1..=65536).contains(&self.intermediate_size)
            || !(2..=300000).contains(&self.vocab_size)
            || !self.rms_norm_eps.is_finite()
            || self.rms_norm_eps <= 0.
        {
            return Err("Unsupported dense decoder configuration".into());
        }
        let d = self.head_dim.unwrap_or(self.hidden_size / heads);
        if !(2..=512).contains(&d)
            || !d.is_multiple_of(2)
            || heads * d > 16384
            || (self.head_dim.is_none() && d * heads != self.hidden_size)
        {
            return Err("Invalid head dimensions".into());
        }
        let mut theta = self.rope_theta.unwrap_or(10000.);
        for rope in [self.rope_scaling.as_ref(), self.rope_parameters.as_ref()]
            .into_iter()
            .flatten()
        {
            if rope
                .get("rope_type")
                .or_else(|| rope.get("type"))
                .and_then(|v| v.as_str())
                != Some("default")
                || rope
                    .get("partial_rotary_factor")
                    .and_then(|v| v.as_f64())
                    .is_some_and(|f| f != 1.)
            {
                return Err("Only full, unscaled RoPE is supported".into());
            }
            if let Some(v) = rope.get("rope_theta").and_then(|v| v.as_f64()) {
                theta = v as f32;
            }
        }
        if !theta.is_finite() || theta <= 0. {
            return Err("Invalid RoPE base".into());
        }
        Ok((d, theta))
    }
}

fn rms(x: &mut [f32], scale: &[f32], eps: f32) {
    for row in x.chunks_exact_mut(scale.len()) {
        let inv = (row.iter().map(|v| v * v).sum::<f32>() / row.len() as f32 + eps)
            .sqrt()
            .recip();
        for (v, w) in row.iter_mut().zip(scale) {
            *v = *v * inv * w;
        }
    }
}

// Hugging Face split-half pairing, with absolute positions across KV appends.
fn rotate(x: &mut [f32], heads: usize, d: usize, base: usize, theta: f32) {
    for (i, xy) in x.chunks_exact_mut(d).enumerate() {
        let (a, b) = xy.split_at_mut(d / 2);
        for j in 0..d / 2 {
            let (sin, cos) =
                ((base + i / heads) as f32 * theta.powf(-((2 * j) as f32) / d as f32)).sin_cos();
            (a[j], b[j]) = (a[j] * cos - b[j] * sin, b[j] * cos + a[j] * sin);
        }
    }
}

#[derive(Default)]
struct Cache {
    k: Vec<f32>,
    v: Vec<f32>,
}
impl Cache {
    fn attend(&self, q: &mut [f32], c: &Config, base: usize, d: usize) {
        let group = c.num_attention_heads / c.num_key_value_heads;
        let scale = (d as f32).sqrt().recip();
        let mut scores = [0f32; LIMIT];
        for (i, query) in q.chunks_exact_mut(d).enumerate() {
            let head = (i % c.num_attention_heads) / group;
            let active = base + i / c.num_attention_heads + 1;
            let scores = &mut scores[..active];
            for (t, v) in scores.iter_mut().enumerate() {
                let start = (t * c.num_key_value_heads + head) * d;
                *v = query
                    .iter()
                    .zip(&self.k[start..start + d])
                    .map(|(a, b)| a * b)
                    .sum::<f32>()
                    * scale;
            }
            let peak = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut sum = 0.;
            for v in scores.iter_mut() {
                *v = (*v - peak).exp();
                sum += *v;
            }
            query.fill(0.);
            for (t, p) in scores.iter().enumerate() {
                let start = (t * c.num_key_value_heads + head) * d;
                for (v, value) in query.iter_mut().zip(&self.v[start..start + d]) {
                    *v += p / sum * value;
                }
            }
        }
    }
}

pub struct Decoder {
    config: Config,
    store: Store,
    d: usize,
    theta: f32,
}
impl Decoder {
    pub fn open(dir: &Path) -> Result<Self> {
        let config: Config = store::read_json(&dir.join("config.json"))?;
        let (d, theta) = config.validate()?;
        let store = Store::open(dir)?;
        store.check(
            "model.embed_tokens.weight",
            &[config.vocab_size, config.hidden_size],
        )?;
        Ok(Self {
            config,
            store,
            d,
            theta,
        })
    }
    /// Retain FP32 projection weights on a selected CUDA device until drop.
    #[cfg(feature = "cuda")]
    pub fn use_cuda(&mut self, index: usize) -> Result<()> {
        self.store.gpu = Some(cuda::Gpu::new(index)?);
        Ok(())
    }
    fn forward(&mut self, ids: &[usize], cache: &mut [Cache], base: usize) -> Result<Vec<f32>> {
        let c = &self.config;
        let h = c.hidden_size;
        let d = self.d;
        let w = &mut self.store;
        let mut x = w.embedding(ids, c.vocab_size, h)?;
        for (l, history) in cache.iter_mut().enumerate() {
            let prefix = format!("model.layers.{l}");
            let mut z = x.clone();
            rms(
                &mut z,
                &w.vector(&format!("{prefix}.input_layernorm.weight"), h)?,
                c.rms_norm_eps,
            );
            let mut projection = |name: &str, heads: usize| -> Result<Vec<f32>> {
                let key = format!("{prefix}.self_attn.{name}_proj");
                let mut y = w.linear(&format!("{key}.weight"), &z, h, heads * d)?;
                if c.model_type == "qwen2" || c.attention_bias {
                    let bias = w.vector(&format!("{key}.bias"), heads * d)?;
                    for (v, b) in y.iter_mut().zip(bias.iter().cycle()) {
                        *v += b;
                    }
                }
                if name != "v" {
                    if c.model_type == "qwen3" {
                        rms(
                            &mut y,
                            &w.vector(&format!("{prefix}.self_attn.{name}_norm.weight"), d)?,
                            c.rms_norm_eps,
                        );
                    }
                    rotate(&mut y, heads, d, base, self.theta);
                }
                Ok(y)
            };
            let mut q = projection("q", c.num_attention_heads)?;
            history.k.extend(projection("k", c.num_key_value_heads)?);
            history.v.extend(projection("v", c.num_key_value_heads)?);
            history.attend(&mut q, c, base, d);
            let mut attn = w.linear(
                &format!("{prefix}.self_attn.o_proj.weight"),
                &q,
                c.num_attention_heads * d,
                h,
            )?;
            if c.attention_bias && c.model_type != "qwen2" {
                let bias = w.vector(&format!("{prefix}.self_attn.o_proj.bias"), h)?;
                for (v, b) in attn.iter_mut().zip(bias.iter().cycle()) {
                    *v += b;
                }
            }
            for (v, a) in x.iter_mut().zip(attn) {
                *v += a;
            }
            z.copy_from_slice(&x);
            rms(
                &mut z,
                &w.vector(&format!("{prefix}.post_attention_layernorm.weight"), h)?,
                c.rms_norm_eps,
            );
            let n = c.intermediate_size;
            let mut gate = w.linear(&format!("{prefix}.mlp.gate_proj.weight"), &z, h, n)?;
            let up = w.linear(&format!("{prefix}.mlp.up_proj.weight"), &z, h, n)?;
            for (g, u) in gate.iter_mut().zip(up) {
                *g = *g / (1. + (-*g).exp()) * u;
            }
            let down = w.linear(&format!("{prefix}.mlp.down_proj.weight"), &gate, n, h)?;
            for (v, b) in x.iter_mut().zip(down) {
                *v += b;
            }
        }
        let last = &mut x[(ids.len() - 1) * h..];
        rms(last, &w.vector("model.norm.weight", h)?, c.rms_norm_eps);
        let key = if c.tie_word_embeddings {
            "model.embed_tokens.weight"
        } else {
            "lm_head.weight"
        };
        let logits = w.linear(key, last, h, c.vocab_size)?;
        if logits.iter().any(|v| !v.is_finite()) {
            return Err("Nonfinite output".into());
        }
        Ok(logits)
    }
    pub fn generate(&mut self, ids: &[usize], count: usize) -> Result<(Vec<usize>, Vec<f32>)> {
        self.run(ids, count, 1., |_| Ok(true))
    }

    fn run(
        &mut self,
        ids: &[usize],
        count: usize,
        penalty: f32,
        mut progress: impl FnMut(&[usize]) -> Result<bool>,
    ) -> Result<(Vec<usize>, Vec<f32>)> {
        let c = &self.config;
        let limit = LIMIT.min(c.max_position_embeddings);
        if ids.is_empty() || !(1..=64).contains(&count) || ids.len() > limit.saturating_sub(count) {
            return Err(format!(
                "Use a nonempty prompt, 1–64 output tokens and {limit} total tokens or fewer"
            )
            .into());
        }
        if 2 * c.num_hidden_layers * c.num_key_value_heads * self.d * (ids.len() + count)
            > 128 * 1024 * 1024
        {
            return Err("KV cache exceeds 512 MiB".into());
        }
        let mut cache: Vec<_> = (0..c.num_hidden_layers).map(|_| Cache::default()).collect();
        let mut output = Vec::new();
        let mut first = Vec::new();
        for i in 0..count {
            let (tokens, base) = if i == 0 {
                (ids, 0)
            } else {
                (&output[i - 1..], ids.len() + i - 1)
            };
            let mut logits = self.forward(tokens, &mut cache, base)?;
            if penalty != 1. {
                let seen = ids
                    .iter()
                    .chain(&output)
                    .copied()
                    .collect::<std::collections::BTreeSet<_>>();
                for j in seen {
                    let x = logits[j];
                    logits[j] = if x < 0. { x * penalty } else { x / penalty };
                }
            }
            let id = logits
                .iter()
                .enumerate()
                .max_by(|(a, x), (b, y)| x.total_cmp(y).then(b.cmp(a)))
                .unwrap()
                .0;
            if i == 0 {
                first = logits;
            }
            output.push(id);
            if !progress(&output)? {
                break;
            }
            let eos = &self.config.eos_token_id;
            if eos.as_u64() == Some(id as u64)
                || eos
                    .as_array()
                    .is_some_and(|a| a.iter().any(|v| v.as_u64() == Some(id as u64)))
            {
                break;
            }
        }
        Ok((output, first))
    }
}

#[derive(Serialize)]
pub struct Generation {
    pub model: String,
    pub ids: Vec<usize>,
    pub text: String,
    pub input: usize,
    pub bytes_read: u64,
    pub elapsed_ms: f64,
}

pub fn complete(dir: &Path, prompt: &str, count: usize) -> Result<Generation> {
    stream(dir, prompt, count, |_, _| true)
}

pub fn stream(
    dir: &Path,
    prompt: &str,
    count: usize,
    progress: impl FnMut(&str, usize) -> bool,
) -> Result<Generation> {
    stream_on(dir, prompt, count, None, progress)
}

pub fn stream_on(
    dir: &Path,
    prompt: &str,
    count: usize,
    device: Option<usize>,
    mut progress: impl FnMut(&str, usize) -> bool,
) -> Result<Generation> {
    let start = std::time::Instant::now();
    if prompt.len() > 8192 {
        return Err("Prompt exceeds 8192 bytes".into());
    }
    let mut decoder = Decoder::open(dir)?;
    if let Some(index) = device {
        #[cfg(feature = "cuda")]
        decoder.use_cuda(index)?;
        #[cfg(not(feature = "cuda"))]
        return Err(format!("CUDA device {index} requires the cuda feature").into());
    }
    let mut tokenizer = tokenizers::Tokenizer::from_file(dir.join("tokenizer.json"))?;
    tokenizer.with_truncation(None)?.with_padding(None);
    let mut penalty = 1.;
    let path = dir.join("generation_config.json");
    if path.exists() {
        let cfg: serde_json::Value = store::read_json(&path)?;
        if let Some(value) = cfg.get("repetition_penalty").and_then(|v| v.as_f64()) {
            penalty = value as f32;
            if !penalty.is_finite() || penalty <= 0. {
                return Err("Invalid repetition penalty".into());
            }
        }
        if let Some(stop) = cfg.get("eos_token_id").filter(|v| !v.is_null()) {
            decoder.config.eos_token_id = stop.clone();
        }
    }
    let encoding = tokenizer.encode(prompt, false)?;
    let ids: Vec<_> = encoding.get_ids().iter().map(|&id| id as usize).collect();
    let (generated, _) = decoder.run(&ids, count, penalty, |tokens| {
        let text = tokenizer.decode(&tokens.iter().map(|&v| v as u32).collect::<Vec<_>>(), true)?;
        Ok(progress(&text, tokens.len()))
    })?;
    let text = tokenizer.decode(
        &generated.iter().map(|&v| v as u32).collect::<Vec<_>>(),
        true,
    )?;
    Ok(Generation {
        model: decoder.config.model_type,
        ids: generated,
        text,
        input: ids.len(),
        bytes_read: decoder.store.bytes_read,
        elapsed_ms: start.elapsed().as_secs_f64() * 1000.,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn incremental_rope_matches_prefill_for_multiple_heads() {
        let mut full = [1., 0., 0., 1., 1., 0., 0., 1.];
        let mut next = [1., 0., 0., 1.];
        rotate(&mut full, 2, 2, 0, 10000.);
        rotate(&mut next, 2, 2, 1, 10000.);
        assert_eq!(full[..4], [1., 0., 0., 1.]);
        assert_eq!(full[4..], next);
        assert!((next[1] - 1f32.sin()).abs() < 1e-6);
    }

    #[test]
    fn reject_incompatible_groups_and_scaled_rope() {
        let mut cfg: Config = serde_json::from_value(serde_json::json!({
            "model_type":"llama","hidden_size":16,"intermediate_size":32,
            "num_hidden_layers":2,"num_attention_heads":4,"num_key_value_heads":2,
            "vocab_size":32,"max_position_embeddings":64,"rms_norm_eps":0.00001,
            "hidden_act":"silu"
        }))
        .unwrap();
        assert!(cfg.validate().is_ok());
        cfg.num_key_value_heads = 3;
        assert!(cfg.validate().is_err());
        cfg.num_key_value_heads = 2;
        cfg.rope_scaling = Some(serde_json::json!({"rope_type":"linear","factor":2}));
        assert!(cfg.validate().is_err());
    }
}
