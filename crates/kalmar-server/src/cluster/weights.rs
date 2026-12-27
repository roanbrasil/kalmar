//! Portable inference weights. Keep the corpus and optimizer on the coordinator.
use super::{decoder, load_snapshot, prompt_ids, Corpus, Snapshot};
use base64::{engine::general_purpose::STANDARD, Engine};
use safetensors::tensor::{serialize, Dtype, SafeTensors, TensorView};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::HashMap;

const SCHEMA: &str = "kalmar.decoder.v1";
const NAMES: [&str; 7] = [
    "attention.query",
    "attention.key",
    "attention.value",
    "ff.up",
    "ff.down",
    "output",
    "embedding",
];

#[derive(Serialize, Deserialize)]
struct Config {
    heads: usize,
    context: usize,
    bf16: bool,
    step: usize,
    alphabet: Vec<u8>,
    rules: Vec<(usize, usize)>,
}

fn pack(s: &Snapshot) -> Result<Vec<u8>, String> {
    let rules = s.corpus.rules()?;
    let vocab = s.corpus.pieces.len();
    let config = Config {
        heads: s.heads,
        context: s.context,
        bf16: s.bf16,
        step: s.step,
        alphabet: s.corpus.pieces[..vocab - rules.len()]
            .iter()
            .map(|p| p[0])
            .collect(),
        rules,
    };
    let metadata = HashMap::from([(
        SCHEMA.into(),
        serde_json::to_string(&config).map_err(|e| e.to_string())?,
    )]);
    let bytes: Vec<_> = s.state[..96 + 4 * vocab]
        .iter()
        .flat_map(|x| x.to_le_bytes())
        .collect();
    let mut tensors = Vec::new();
    for (i, name) in NAMES.iter().enumerate() {
        let rows = if i == 6 { vocab } else { 4 };
        let view = TensorView::new(
            Dtype::F32,
            vec![rows, 4],
            &bytes[i * 64..i * 64 + rows * 16],
        )
        .map_err(|e| e.to_string())?;
        tensors.push((*name, view));
    }
    serialize(tensors, Some(metadata)).map_err(|e| e.to_string())
}

pub fn export(session: &str) -> Result<Value, String> {
    Ok(json!({"weights":STANDARD.encode(pack(&load_snapshot(session)?)?)}))
}

pub(super) fn model(
    session: &str,
    weights: Option<String>,
    prompt: &str,
) -> Result<(Snapshot, Vec<usize>), String> {
    let Some(encoded) = weights else {
        let s = load_snapshot(session)?;
        let input = prompt_ids(&s, prompt)?;
        return Ok((s, input));
    };
    if prompt.is_empty() {
        return Err("Enter a prompt for imported weights".into());
    }
    let bytes = STANDARD
        .decode(encoded)
        .map_err(|_| "Invalid weight data")?;
    if bytes.len() > 65536 {
        return Err("Decoder file exceeds 64 KiB".into());
    }
    let (_, meta) = SafeTensors::read_metadata(&bytes).map_err(|e| e.to_string())?;
    let cfg: Config = serde_json::from_str(
        meta.metadata()
            .as_ref()
            .and_then(|m| m.get(SCHEMA))
            .ok_or("Expected kalmar.decoder.v1 metadata")?,
    )
    .map_err(|_| "Invalid decoder metadata")?;
    if !matches!(cfg.heads, 1 | 2 | 4)
        || !matches!(cfg.context, 4 | 16)
        || cfg.rules.len() > 32
        || !(1..=256).contains(&cfg.alphabet.len())
        || cfg.alphabet.len() + cfg.rules.len() < 2
    {
        return Err("Invalid decoder dimensions".into());
    }
    let mut seen = [false; 256];
    let mut pieces = Vec::new();
    for byte in cfg.alphabet {
        if seen[byte as usize] {
            return Err("Duplicate alphabet byte".into());
        }
        seen[byte as usize] = true;
        pieces.push(vec![byte]);
    }
    for &(a, b) in &cfg.rules {
        if a >= pieces.len() || b >= pieces.len() || pieces[a].len() + pieces[b].len() > 65536 {
            return Err("Invalid BPE rule".into());
        }
        pieces.push([pieces[a].as_slice(), pieces[b].as_slice()].concat());
    }
    let tensors = SafeTensors::deserialize(&bytes).map_err(|e| e.to_string())?;
    if tensors.len() != NAMES.len() {
        return Err("Expected seven decoder tensors".into());
    }
    let mut state = Vec::new();
    for (i, name) in NAMES.iter().enumerate() {
        let view = tensors.tensor(name).map_err(|e| e.to_string())?;
        if view.shape() != [if i == 6 { pieces.len() } else { 4 }, 4] {
            return Err(format!("Invalid shape for {name}"));
        }
        match view.dtype() {
            Dtype::F32 => state.extend(
                view.data()
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|b| f32::from_le_bytes(*b)),
            ),
            Dtype::F16 => state.extend(
                view.data()
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|b| half::f16::from_le_bytes(*b).to_f32()),
            ),
            Dtype::BF16 => state.extend(
                view.data()
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|b| half::bf16::from_le_bytes(*b).to_f32()),
            ),
            _ => return Err(format!("Unsupported dtype for {name}")),
        }
    }
    if state.iter().any(|v| !v.is_finite()) {
        return Err("Nonfinite weights".into());
    }
    state.resize(decoder::PARAMS, 0.);
    let corpus = Corpus {
        pieces,
        ids: vec![],
        merges: cfg.rules.len(),
    };
    let input = corpus.encode(prompt, cfg.rules)?;
    Ok((
        Snapshot {
            corpus,
            state,
            heads: cfg.heads,
            bf16: cfg.bf16,
            step: cfg.step,
            context: cfg.context,
            version: 2,
            size: 0,
        },
        input,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn portable_bpe_without_training_session() {
        let s = Snapshot {
            corpus: Corpus::new("green blue green blue green blue green blue").unwrap(),
            state: decoder::initial().to_vec(),
            heads: 2,
            bf16: true,
            context: 16,
            version: 2,
            size: 2,
            step: 7,
        };
        let bytes = pack(&s).unwrap();
        let (copy, ids) = model("", Some(STANDARD.encode(&bytes)), "blue green").unwrap();
        assert!(copy.corpus.ids.is_empty());
        assert_eq!(s.corpus.pieces, copy.corpus.pieces);
        assert_eq!(ids, s.corpus.encode_prompt("blue green").unwrap());
        assert!(copy.bf16 && copy.heads == 2 && copy.context == 16);
        let used = 96 + 4 * s.corpus.pieces.len();
        assert_eq!(s.state[..used], copy.state[..used]);
        assert!(model("", Some(STANDARD.encode(&bytes)), "").is_err());
        assert!(model("", Some(STANDARD.encode(&bytes[..bytes.len() - 1])), "blue").is_err());
    }
}
