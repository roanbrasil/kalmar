use axum::{
    body::Bytes,
    extract::{DefaultBodyLimit, Path, State},
    http::{HeaderMap, StatusCode},
    response::Html,
    routing::{get, post},
    Json, Router,
};
use kalmar_kernel::{id, Kernel};
use serde_json::{json, Value};
use std::sync::atomic::{AtomicBool, Ordering};
use std::{
    env, fs,
    sync::{Arc, Mutex},
};

struct App {
    key: String,
    file: String,
    gpu: bool,
    libs: Vec<String>,
    kernel: Mutex<Option<Kernel>>,
    stop: Arc<AtomicBool>,
    cpu: bool,
    doc: Mutex<Value>,
}
type Error = (StatusCode, String);
fn bad(e: impl ToString) -> Error {
    (StatusCode::BAD_REQUEST, e.to_string())
}
async fn api(
    State(app): State<Arc<App>>,
    Path(op): Path<String>,
    headers: HeaderMap,
    body: Bytes,
) -> Result<Json<Value>, Error> {
    if headers.get("x-kalmar-key").and_then(|k| k.to_str().ok()) != Some(&app.key) {
        return Err((StatusCode::FORBIDDEN, "Chave inválida".into()));
    }
    tokio::task::spawn_blocking(move || {
        match op.as_str() {
            "load" => {
                return Ok(Json(
                    json!({"doc":app.doc.lock().unwrap().clone(),"gpu":app.gpu}),
                ))
            }
            "save" => {
                let mut doc = app.doc.lock().unwrap();
                let mut new: Value = serde_json::from_slice(&body).map_err(bad)?;
                if !new["cells"].is_array() {
                    return Err(bad("Documento inválido"));
                }
                if new["revision"] != doc["revision"] {
                    return Err((
                        StatusCode::CONFLICT,
                        "Outra aba salvou alterações. Exporte sua versão antes de recarregar."
                            .into(),
                    ));
                }
                new["revision"] = json!(doc["revision"].as_u64().unwrap_or(0) + 1);
                let tmp = format!("{}.tmp", app.file);
                fs::write(&tmp, new.to_string()).map_err(bad)?;
                fs::rename(tmp, &app.file).map_err(bad)?;
                *doc = new;
                return Ok(Json(doc["revision"].clone()));
            }
            "stop" => {
                app.stop.store(true, Ordering::Relaxed);
                *app.kernel.lock().unwrap() = None;
                app.stop.store(false, Ordering::Relaxed);
                return Ok(Json(Value::Null));
            }
            "md" => {
                use pulldown_cmark::{html, Event, Parser};
                let mut out = String::new();
                let input = std::str::from_utf8(&body).map_err(bad)?;
                html::push_html(
                    &mut out,
                    Parser::new(input).map(|e| match e {
                        Event::Html(s) | Event::InlineHtml(s) => Event::Text(s),
                        e => e,
                    }),
                );
                return Ok(Json(json!(out)));
            }
            "run" | "upload" => {}
            _ => return Err(bad("Operação inválida")),
        }
        let mut lock = app.kernel.try_lock().map_err(|_| bad("Kernel ocupado"))?;
        if lock.is_none() {
            let name = format!("{}{}", if app.cpu { "cpu-" } else { "kalmar-run-" }, id());

            *lock = Some(Kernel::start(name, app.gpu, &app.libs, app.stop.clone()).map_err(bad)?);
        }
        let k = lock.as_mut().unwrap();
        if op == "upload" {
            let name = headers
                .get("x-file")
                .and_then(|x| x.to_str().ok())
                .ok_or_else(|| bad("Nome inválido"))?;
            k.upload(name, &body).map_err(bad)?;
            return Ok(Json(json!(format!(
                "/{}/{name}",
                if app.cpu { "uploads" } else { "tmp" }
            ))));
        }
        match k.eval(std::str::from_utf8(&body).map_err(bad)?) {
            Ok((ok, out)) => Ok(Json(json!({"ok":ok,"out":out}))),
            Err(e) => {
                *lock = None;
                Err(bad(e))
            }
        }
    })
    .await
    .map_err(bad)?
}
#[tokio::main]
async fn main() -> std::io::Result<()> {
    let port = env::var("KALMAR_PORT")
        .unwrap_or("8844".into())
        .parse::<u16>()
        .expect("port");
    let name = env::var("KALMAR_SESSION").unwrap_or("lab".into());
    assert!(
        !name.is_empty()
            && name
                .bytes()
                .all(|c| c.is_ascii_alphanumeric() || b"-_".contains(&c))
    );
    fs::create_dir_all(".kalmar")?;
    let file = format!(".kalmar/{name}.json");
    let guard = fs::File::options()
        .create(true)
        .truncate(false)
        .write(true)
        .open(format!("{file}.lock"))?;
    guard.try_lock()?;
    let doc = if fs::exists(&file)? {
        serde_json::from_slice(&fs::read(&file)?)?
    } else {
        json!({"revision":0})
    };
    let key = id();
    let socket = tokio::net::TcpListener::bind(("127.0.0.1", port)).await?;
    println!("http://127.0.0.1:{port}/#{key}");
    let app = App {
        key,
        file,
        gpu: env::args().any(|s| s == "--gpu"),
        libs: env::var("KALMAR_LIBS")
            .unwrap_or_default()
            .split(':')
            .filter(|s| !s.is_empty())
            .map(String::from)
            .collect(),
        doc: Mutex::new(doc),
        kernel: Mutex::new(None),
        stop: Arc::default(),
        cpu: env::args().any(|s| s == "--cpu"),
    };
    let routes = Router::new()
        .route(
            "/",
            get(|| async { Html(include_str!("../../../notebook/web/index.html")) }),
        )
        .route("/api/{op}", post(api))
        .layer(DefaultBodyLimit::max(16 * 1024 * 1024))
        .with_state(Arc::new(app));
    axum::serve(socket, routes).await
}
