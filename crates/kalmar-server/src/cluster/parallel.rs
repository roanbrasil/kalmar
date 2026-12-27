//! Vocabulary-parallel inference with tied input/output weights.
use super::{
    decoder::tensor::{range, SHARED},
    distributed, load_snapshot, prompt_ids, validate_nodes, Snapshot,
};
use serde::Deserialize;
use serde_json::{json, Value};
use std::{sync::Mutex, time::Instant};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    nodes: Vec<(String, String)>,
    prompt: String,
    count: usize,
}

fn packet(s: &Snapshot, ids: &[usize], rank: usize, size: usize) -> Vec<u8> {
    let vocab = s.corpus.pieces.len();
    let rows = range(vocab, rank, size);
    let mut data = vec![
        s.heads as f32,
        u8::from(s.bf16) as f32,
        vocab as f32,
        ids.len() as f32,
        rows.start as f32,
        rows.end as f32,
    ];
    data.extend(
        ids[ids.len().saturating_sub(128)..]
            .iter()
            .map(|&v| v as f32),
    );
    data.resize(SHARED, 0.);
    data.extend_from_slice(&s.state[..96]);
    data.extend_from_slice(&s.state[96 + 4 * rows.start..96 + 4 * rows.end]);
    data.into_iter().flat_map(f32::to_le_bytes).collect()
}

pub fn generate(body: &[u8], session: &str) -> Result<Value, String> {
    static BUSY: Mutex<()> = Mutex::new(());
    if std::env::var("KALMAR_SPARK_CHECKS").as_deref() != Ok("1") {
        return Err("SSH disabled".into());
    }
    let _guard = BUSY.try_lock().map_err(|_| "Tensor generation busy")?;
    let started = Instant::now();
    if body.len() > 32768 {
        return Err("Request too large".into());
    }
    let Request {
        nodes,
        prompt,
        count,
    } = serde_json::from_slice(body).map_err(|_| "Invalid tensor request")?;
    let size = nodes.len();
    if !(2..=4).contains(&size) || !(1..=128).contains(&count) || prompt.len() > 4096 {
        return Err("Expected 2–4 hosts, 1–128 tokens and up to 4096 prompt bytes".into());
    }
    validate_nodes(&nodes)?;
    let s = load_snapshot(session)?;
    let input = prompt_ids(&s, &prompt)?;
    let vocab = s.corpus.pieces.len();
    if size > vocab {
        return Err("More ranks than vocabulary entries".into());
    }
    let result = distributed(&nodes, "tensor-v1", "tensor", count, count, |rank| {
        packet(&s, &input, rank, size)
    })?;
    let mut text = Vec::new();
    let mut ids = Vec::new();
    for word in result.as_chunks::<4>().0 {
        let id = u32::from_le_bytes(*word) as usize;
        let piece = s.corpus.pieces.get(id).ok_or("Invalid output ID")?;
        if text.len() + piece.len() > 65536 {
            return Err("Generated text exceeds 64 KiB".into());
        }
        text.extend_from_slice(piece);
        ids.push(id);
    }
    let shards: Vec<_> = nodes
        .iter()
        .enumerate()
        .map(|(rank, (host, _))| {
            let rows = range(vocab, rank, size);
            json!({"host":host,"start":rows.start,"end":rows.end,"parameters":96+4*rows.len()})
        })
        .collect();
    Ok(
        json!({"ids":ids,"text":String::from_utf8_lossy(&text),"shards":shards,"vocab":vocab,"step":s.step,"latencyMs":started.elapsed().as_secs_f64()*1000.}),
    )
}

#[test]
fn packets_partition_tied_rows_without_optimizer_state() {
    let corpus = super::Corpus::new("ABCDEFGHIJKLMNOPQ").unwrap();
    let snapshot = Snapshot {
        context: 16,
        version: 2,
        heads: 2,
        bf16: true,
        size: 2,
        step: 3,
        corpus,
        state: (0..super::decoder::STATE).map(|i| i as f32).collect(),
    };
    for size in 2..=4 {
        let mut rows = Vec::new();
        for rank in 0..size {
            let bytes = packet(&snapshot, &snapshot.corpus.ids, rank, size);
            let data: Vec<_> = bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| f32::from_le_bytes(*b))
                .collect();
            let owned = range(17, rank, size);
            assert_eq!(
                &data[..6],
                &[2., 1., 17., 17., owned.start as f32, owned.end as f32]
            );
            assert_eq!(&data[SHARED..SHARED + 96], &snapshot.state[..96]);
            assert_eq!(data.len(), SHARED + 96 + 4 * owned.len());
            rows.extend_from_slice(&data[SHARED + 96..]);
        }
        assert_eq!(rows, &snapshot.state[96..96 + 4 * 17]);
    }
}
