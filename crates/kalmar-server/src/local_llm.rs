//! Local-only model selection. The HTTP request never supplies a filesystem path.
use crate::{bad, App, Error};
use axum::{
    body::Bytes,
    extract::State,
    http::{HeaderMap, StatusCode},
    response::Response,
};
use serde::Deserialize;
use serde_json::json;
use std::{path::PathBuf, sync::Arc};
use tokio::sync::{mpsc, Semaphore};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Input {
    prompt: String,
    count: usize,
}

pub(crate) async fn handler(
    State(app): State<Arc<App>>,
    headers: HeaderMap,
    body: Bytes,
) -> Result<Response, Error> {
    if headers.get("x-kalmar-key").and_then(|v| v.to_str().ok()) != Some(&app.key) {
        return Err((StatusCode::FORBIDDEN, "Invalid session key".into()));
    }
    let path = std::env::var_os("KALMAR_LLM_DIR")
        .filter(|s| !s.is_empty())
        .map(PathBuf::from)
        .ok_or_else(|| {
            bad("Set KALMAR_LLM_DIR to a trusted local model directory before starting Rustbook")
        })?;
    if body.len() > 65536 {
        return Err(bad("Request too large"));
    }
    let input: Input = serde_json::from_slice(&body).map_err(bad)?;
    if input.prompt.is_empty() || input.prompt.len() > 8192 || !(1..=64).contains(&input.count) {
        return Err(bad("Use a prompt of 1–8192 bytes and 1–64 output tokens"));
    }
    static ACTIVE: Semaphore = Semaphore::const_new(1);
    let permit = ACTIVE
        .try_acquire()
        .map_err(|_| bad("Local decoder busy"))?;
    let (tx, rx) = mpsc::channel(4);
    tokio::task::spawn_blocking(move || {
        let _permit = permit;
        let result = kalmar_llm::stream(&path, &input.prompt, input.count, |text, n| {
            tx.blocking_send(json!({"text":text,"tokens":n})).is_ok()
        });
        let event = match result {
            Ok(g) => json!({"done":true,"result":g}),
            Err(e) => json!({"error":e.to_string()}),
        };
        let _ = tx.blocking_send(event);
    });
    Ok(super::ndjson(rx))
}
