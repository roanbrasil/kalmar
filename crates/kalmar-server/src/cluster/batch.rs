//! Independent prompt streams, one sequential queue per selected host.
use super::{cuda_tokens, decoder, load_snapshot, prompt_ids, Snapshot};
use crate::{bad, App, Error};
use axum::{
    body::{Body, Bytes},
    extract::State,
    http::{HeaderMap, StatusCode},
    response::{IntoResponse, Response},
};
use serde::Deserialize;
use serde_json::{json, Value};
use std::{sync::Arc, time::Instant};
use tokio::sync::{mpsc, Semaphore};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Batch {
    hosts: Vec<String>,
    prompts: Vec<String>,
    count: usize,
}

impl Batch {
    fn parse(body: &[u8]) -> Result<Self, String> {
        if body.len() > 400_000 {
            return Err("Batch too large".into());
        }
        let b: Self = serde_json::from_slice(body).map_err(|_| "Invalid batch")?;
        if !(1..=16).contains(&b.prompts.len())
            || !(1..=128).contains(&b.count)
            || b.prompts.iter().any(|s| s.len() > 4096)
        {
            return Err("Use 1–16 prompts of at most 4096 bytes and 1–128 tokens".into());
        }
        if b.hosts.len() > 4 || b.hosts.len() > b.prompts.len() {
            return Err("Use up to four hosts and at least one prompt per host".into());
        }
        for (i, h) in b.hosts.iter().enumerate() {
            if crate::gpu::target(h.as_bytes())? != h
                || b.hosts[..i].iter().any(|x| x.eq_ignore_ascii_case(h))
            {
                return Err("Use distinct SSH hosts".into());
            }
        }
        Ok(b)
    }
}

pub(crate) async fn handler(
    State(app): State<Arc<App>>,
    headers: HeaderMap,
    body: Bytes,
) -> Result<Response, Error> {
    if headers.get("x-kalmar-key").and_then(|v| v.to_str().ok()) != Some(&app.key) {
        return Err((StatusCode::FORBIDDEN, "Invalid session key".into()));
    }
    static ACTIVE: Semaphore = Semaphore::const_new(1);
    let batch = Batch::parse(&body).map_err(bad)?;
    let permit = ACTIVE
        .try_acquire()
        .map_err(|_| bad("A batch is already running"))?;
    let (tx, rx) = mpsc::channel::<Value>(8);
    tokio::task::spawn_blocking(move || {
        let _permit = permit;
        if let Err(error) = run(&app.file, batch, &tx) {
            let _ = tx.blocking_send(json!({"error":error}));
        }
    });
    let records = futures_util::stream::unfold(rx, |mut rx| async move {
        let event = rx.recv().await?;
        Some((Ok::<_, std::convert::Infallible>(format!("{event}\n")), rx))
    });
    Ok((
        [
            ("content-type", "application/x-ndjson"),
            ("cache-control", "no-store"),
        ],
        Body::from_stream(records),
    )
        .into_response())
}

fn run(session: &str, batch: Batch, tx: &mpsc::Sender<Value>) -> Result<(), String> {
    let snapshot = load_snapshot(session)?;
    let width = batch.hosts.len().max(1);
    let started = Instant::now();
    std::thread::scope(|scope| {
        for rank in 0..width {
            let host = batch.hosts.get(rank).map(String::as_str);
            let s = &snapshot;
            let b = &batch;
            scope.spawn(move || {
                for index in (rank..b.prompts.len()).step_by(width) {
                    if tx.is_closed() {
                        return;
                    }
                    let send = |ids: &[usize], text: &str, done: bool| {
                        let event = json!({
                            "index": index, "host": host, "ids": ids, "text": text,
                            "done": done, "elapsedMs": started.elapsed().as_secs_f64() * 1000.
                        });
                        tx.blocking_send(event).is_ok()
                    };
                    if let Err(error) = decode(session, s, host, &b.prompts[index], b.count, send) {
                        let event = json!({"index":index,"host":host,"error":error,"done":true});
                        let _ = tx.blocking_send(event);
                    }
                }
            });
        }
    });
    Ok(())
}

fn decode(
    session: &str,
    s: &Snapshot,
    host: Option<&str>,
    prompt: &str,
    count: usize,
    mut emit: impl FnMut(&[usize], &str, bool) -> bool,
) -> Result<(), String> {
    let mut context = prompt_ids(s, prompt)?;
    let input = context.len();
    let mut bytes = Vec::new();
    let mut cpu = host.is_none().then(|| {
        decoder::cached_tokens(
            s.state[..decoder::PARAMS].try_into().unwrap(),
            s.heads,
            s.bf16,
            s.corpus.pieces.len(),
            &context,
        )
    });
    while context.len() - input < count {
        let n = (count - (context.len() - input)).min(16);
        let chunk: Vec<usize> = if let Some(h) = host {
            // The worker accepts up to 4096 positions. Keep the same ring
            // slots and cyclic position offsets when a long prompt overflows.
            let start = if context.len() > 4096 { 128 } else { 0 };
            cuda_tokens(session, h, s, &context[start..], n)?.0
        } else {
            cpu.as_mut().unwrap().take(n).collect()
        };
        for id in chunk {
            let piece = &s.corpus.pieces[id];
            if bytes.len() + piece.len() > 65536 {
                return Err("Generated text exceeds 64 KiB".into());
            }
            bytes.extend_from_slice(piece);
            context.push(id);
        }
        let done = context.len() - input == count;
        let text = String::from_utf8_lossy(&bytes);
        if !emit(&context[input..], &text, done) {
            break;
        }
    }
    Ok(())
}

#[test]
fn invalid_batches() {
    for b in [
        json!({"hosts":[],"count":1,"prompts":[]}),
        json!({"hosts":["a","A"],"count":4,"prompts":["a","b"]}),
        json!({"hosts":["a","b"],"count":1,"prompts":["x"]}),
        json!({"hosts":["-x"],"count":1,"prompts":[""]}),
    ] {
        assert!(Batch::parse(b.to_string().as_bytes()).is_err());
    }
}
