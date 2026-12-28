mod cluster;
mod editor;
mod gpu;
mod local_llm;
mod metrics;
mod models;
mod tooling;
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
    gpu: AtomicBool,
    preferred_gpu: AtomicBool,
    libs: Vec<String>,
    kernel: Mutex<Option<Kernel>>,
    stop: Arc<AtomicBool>,
    ready: tokio::sync::watch::Sender<bool>,
    startup_error: Mutex<Option<String>>,
    pending: Mutex<Option<Arc<AtomicBool>>>,
    doc: Mutex<Value>,
}
impl App {
    fn open_kernel(&self, gpu: bool) -> Result<Kernel, String> {
        let prefix = if gpu { "kalmar-run-" } else { "cpu-" };
        Kernel::start(
            format!("{prefix}{}", id()),
            gpu,
            &self.libs,
            self.stop.clone(),
        )
    }
    fn preferred(&self) -> &'static str {
        if self.preferred_gpu.load(Ordering::Acquire) {
            "gpu"
        } else {
            "cpu"
        }
    }
    fn remember_device(&self, gpu: bool) -> Result<(), String> {
        let dest = format!("{}.device", self.file);
        let tmp = format!("{dest}.tmp");
        fs::write(&tmp, if gpu { "gpu" } else { "cpu" })
            .and_then(|_| fs::rename(tmp, dest))
            .map_err(|e| e.to_string())
    }
    fn cancel_switch(&self) {
        if let Some(flag) = self.pending.lock().unwrap().take() {
            flag.store(true, Ordering::Release);
            self.preferred_gpu
                .store(self.gpu.load(Ordering::Acquire), Ordering::Release);
        }
    }

    fn switch(self: &Arc<Self>, gpu: bool) -> Result<(), String> {
        use std::sync::mpsc::{sync_channel, RecvTimeoutError};
        use std::time::{Duration, Instant};
        let cancelled = Arc::new(AtomicBool::new(false));
        {
            let active = self.kernel.try_lock().map_err(|_| "Kernel busy")?;
            let mut pending = self.pending.lock().unwrap();
            if pending.is_some() {
                return Err("Device change already in progress".into());
            }
            self.preferred_gpu.store(gpu, Ordering::Release);
            if self.gpu.load(Ordering::Acquire) == gpu && active.is_some() {
                return Ok(());
            }
            *pending = Some(cancelled.clone());
        }
        // Build in isolation. A hung Docker daemon must never hold the live kernel lock.
        let app = self.clone();
        let (tx, rx) = sync_channel(1);
        let flag = cancelled.clone();
        std::thread::spawn(move || {
            let prefix = if gpu { "kalmar-run-" } else { "cpu-" };
            let result = Kernel::start(format!("{prefix}{}", id()), gpu, &app.libs, flag);
            let _ = tx.send(result);
        });
        let began = Instant::now();
        let result = loop {
            if cancelled.load(Ordering::Acquire) {
                break Err("Device change cancelled".to_string());
            }
            if began.elapsed() >= Duration::from_secs(15) {
                break Err(if gpu {
                    "Docker/NVIDIA did not start within 15 s. Check docker info and nvidia-smi."
                } else {
                    "CPU kernel timed out after 15 s."
                }
                .to_string());
            }
            match rx.recv_timeout(Duration::from_millis(100)) {
                Ok(r) => break r,
                Err(RecvTimeoutError::Timeout) => continue,
                Err(RecvTimeoutError::Disconnected) => break Err("Kernel launcher stopped".into()),
            }
        };
        let mut slot = self.pending.lock().unwrap();
        let current = slot.as_ref().is_some_and(|v| Arc::ptr_eq(v, &cancelled));
        if current {
            slot.take();
        }
        cancelled.store(true, Ordering::Release);
        let mut next = result?;
        let active = self.kernel.try_lock();
        if !current || active.is_err() {
            std::thread::spawn(move || drop(next));
            return Err("Device change cancelled".into());
        }
        let mut active = active.unwrap();
        next.set_stop(self.stop.clone());
        let old = active.replace(next);
        self.gpu.store(gpu, Ordering::Release);
        drop(slot);
        drop(active);
        std::thread::spawn(move || drop(old));
        Ok(())
    }
    fn ensure_kernel(&self, lock: &mut Option<Kernel>) -> Result<(), String> {
        if lock.is_none() {
            *lock = Some(self.open_kernel(self.gpu.load(Ordering::Acquire))?);
        }
        Ok(())
    }
}
type Error = (StatusCode, String);
fn bad(e: impl ToString) -> Error {
    (StatusCode::BAD_REQUEST, e.to_string())
}
fn ndjson(rx: tokio::sync::mpsc::Receiver<Value>) -> axum::response::Response {
    use axum::{body::Body, response::IntoResponse};
    let records = futures_util::stream::unfold(rx, |mut rx| async move {
        let event = rx.recv().await?;
        Some((Ok::<_, std::convert::Infallible>(format!("{event}\n")), rx))
    });
    (
        [
            ("content-type", "application/x-ndjson"),
            ("cache-control", "no-store"),
        ],
        Body::from_stream(records),
    )
        .into_response()
}

async fn read_file(
    State(app): State<Arc<App>>,
    headers: HeaderMap,
    body: Bytes,
) -> Result<([(&'static str, &'static str); 2], Vec<u8>), Error> {
    if headers.get("x-kalmar-key").and_then(|k| k.to_str().ok()) != Some(&app.key) {
        return Err((StatusCode::FORBIDDEN, "Chave inválida".into()));
    }
    tokio::task::spawn_blocking(move || {
        let lock = app.kernel.try_lock().map_err(|_| bad("Kernel ocupado"))?;
        let k = lock.as_ref().ok_or_else(|| bad("Kernel sem arquivos"))?;
        let data = k
            .read_file(std::str::from_utf8(&body).map_err(bad)?)
            .map_err(bad)?;
        Ok((
            [
                ("content-type", "application/octet-stream"),
                ("cache-control", "no-store"),
            ],
            data,
        ))
    })
    .await
    .map_err(bad)?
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
    // Opening the page can race CUDA validation. Never create a second CPU
    // kernel, or return an interim placement to a client caching /warm.
    if matches!(
        op.as_str(),
        "warm" | "run" | "upload" | "vars" | "device" | "stop"
    ) {
        let mut ready = app.ready.subscribe();
        ready.wait_for(|v| *v).await.map_err(bad)?;
    }
    tokio::task::spawn_blocking(move || {
        match op.as_str() {
            "files" | "deletefile" => {
                let mut lock=app.kernel.try_lock().map_err(|_|bad("Kernel ocupado"))?;
                if op=="files"{
                    let rows:Vec<_>=lock.iter().flat_map(|k|k.files()).map(|(name,size)|json!({"name":name,"size":size})).collect();
                    return Ok(Json(Value::Array(rows)));
                }
                lock.as_mut().ok_or_else(||bad("Kernel sem arquivos"))?.delete_file(std::str::from_utf8(&body).map_err(bad)?).map_err(bad)?;
                return Ok(Json(Value::Null))
            }
            "lsp" | "debug" => return tooling::run(&op,&body).map(Json).map_err(bad),
            "gpucheck" => return gpu::verify(&body).map(Json).map_err(bad),
            "cluster" => return cluster::train(&body,&app.file).map(Json).map_err(bad),
            "export-weights" => return cluster::weights::export(&app.file).map(Json).map_err(bad),
            "tensor-generate" => return cluster::parallel::generate(&body,&app.file).map(Json).map_err(bad),
            "generate" => return cluster::generate(&body,&app.file).map(Json).map_err(bad),
            "node-metrics" => return cluster::metrics(&body).map(Json).map_err(bad),
            "metrics" => {
                let name=app.kernel.try_lock().ok().and_then(|k|k.as_ref().and_then(Kernel::gpu_container));
                return Ok(Json(metrics::sample(name)));
            }
            "device" => {
                let gpu = match body.as_ref() {
                    b"gpu" => true,
                    b"cpu" => false,
                    _ => return Err(bad("Dispositivo inválido")),
                };
                app.switch(gpu).map_err(bad)?;
                *app.startup_error.lock().unwrap()=None;
                if let Err(e) = app.remember_device(gpu){eprintln!("Could not persist device preference: {e}");}
                return Ok(Json(json!({"gpu":gpu})));
            }
            "canceldevice" => {
                app.cancel_switch();
                return Ok(Json(json!({"gpu":app.gpu.load(Ordering::Acquire),"preferred":app.preferred()})));
            }
            "chat" => return models::chat(&body).map(Json).map_err(bad),
            "steps" => {
                return editor::steps(std::str::from_utf8(&body).map_err(bad)?)
                    .map(Json)
                    .map_err(bad)
            }
            "methods" => return Ok(Json(editor::methods())),
            "load" => {
                return Ok(Json(
                    json!({"doc":app.doc.lock().unwrap().clone(),"gpu":app.gpu.load(Ordering::Acquire),"preferred":app.preferred(),"nativeCuda":Kernel::native_cuda(),"sparkChecks":env::var("KALMAR_SPARK_CHECKS").as_deref()==Ok("1")}),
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
            "checkpoint" | "history" | "snapshot" => {
                let doc = app.doc.lock().unwrap();
                let dir = std::path::PathBuf::from(format!("{}.history", app.file));
                fs::create_dir_all(&dir).map_err(bad)?;
                let mut revisions: Vec<u64> = fs::read_dir(&dir)
                    .map_err(bad)?
                    .filter_map(|entry| entry.ok()?.file_name().to_str()?.parse().ok())
                    .collect();
                revisions.sort_unstable_by(|a, b| b.cmp(a));
                if op == "snapshot" {
                    let revision: u64 = serde_json::from_slice(&body).map_err(bad)?;
                    if !revisions.contains(&revision) {
                        return Err(bad("Versão ausente"));
                    }
                    let bytes = fs::read(dir.join(revision.to_string())).map_err(bad)?;
                    return Ok(Json(serde_json::from_slice(&bytes).map_err(bad)?));
                }
                if op == "checkpoint" {
                    if !doc["cells"].is_array()
                        || doc["revision"] != serde_json::from_slice::<Value>(&body).map_err(bad)?
                    {
                        return Err(bad("Salve o documento antes de criar a versão"));
                    }
                    let revision = doc["revision"]
                        .as_u64()
                        .ok_or_else(|| bad("Revisão inválida"))?;
                    if !revisions.contains(&revision) {
                        let tmp = dir.join("pending");
                        fs::write(&tmp, doc.to_string()).map_err(bad)?;
                        fs::rename(tmp, dir.join(revision.to_string())).map_err(bad)?;
                        revisions.insert(0, revision);
                        for old in revisions.drain(10.min(revisions.len())..) {
                            fs::remove_file(dir.join(old.to_string())).map_err(bad)?;
                        }
                    }
                }
                return Ok(Json(json!(revisions)));
            }
            "stop" => {
                app.cancel_switch();
                app.stop.store(true, Ordering::Relaxed);
                *app.kernel.lock().unwrap() = None;
                app.stop.store(false, Ordering::Relaxed);
                return Ok(Json(Value::Null));
            }
            "md" => {
                use pulldown_cmark::{html, Event, Parser, Options};
                let mut out = String::new();
                let input = std::str::from_utf8(&body).map_err(bad)?;
                html::push_html(
                    &mut out,
                    Parser::new_ext(input, Options::ENABLE_TABLES|Options::ENABLE_STRIKETHROUGH).map(|e| match e {
                        Event::Html(s) | Event::InlineHtml(s) => Event::Text(s),
                        e => e,
                    }),
                );
                return Ok(Json(json!(out)));
            }
            "run" | "upload" | "warm" | "vars" => {}
            _ => return Err(bad("Operação inválida")),
        }
        let mut lock = if op == "warm" {
            app.kernel.lock().unwrap()
        } else {
            app.kernel.try_lock().map_err(|_| bad("Kernel ocupado"))?
        };
        if matches!(op.as_str(),"run"|"upload") { app.cancel_switch(); }
        if op == "vars" && lock.is_none() {
            return Ok(Json(json!({"ok":true,"out":""})));
        }
        app.ensure_kernel(&mut lock).map_err(bad)?;
        if op == "warm" {
            return Ok(Json(json!({"gpu":app.gpu.load(Ordering::Acquire),"preferred":app.preferred(),"startupError":app.startup_error.lock().unwrap().clone()})));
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
                if k.gpu_container().is_none() { "uploads" } else { "tmp" }
            ))));
        }
        let result = if op == "vars" {
            k.variables()
        } else {
            k.eval(std::str::from_utf8(&body).map_err(bad)?)
        };
        match result {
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
    let prefer_gpu = env::args().any(|s| s == "--gpu")
        || (!env::args().any(|s| s == "--cpu")
            && fs::read_to_string(format!("{file}.device")).is_ok_and(|value| value == "gpu"));
    let app = App {
        key,
        file,
        gpu: AtomicBool::new(false),
        preferred_gpu: AtomicBool::new(prefer_gpu),
        libs: env::var("KALMAR_LIBS")
            .unwrap_or_default()
            .split(':')
            .filter(|s| !s.is_empty())
            .map(String::from)
            .collect(),
        doc: Mutex::new(doc),
        kernel: Mutex::new(None),
        stop: Arc::default(),
        ready: tokio::sync::watch::channel(false).0,
        startup_error: Mutex::new(None),
        pending: Mutex::new(None),
    };
    let app = Arc::new(app);
    let background = app.clone();
    std::thread::spawn(move || {
        if prefer_gpu {
            match background.switch(true) {
                Ok(()) => {
                    if let Err(e) = background.remember_device(true) {
                        eprintln!("Could not persist device preference: {e}");
                    }
                }
                Err(e) => {
                    eprintln!("CUDA: {e}");
                    *background.startup_error.lock().unwrap() = Some(e);
                }
            }
        }
        let mut lock = background.kernel.lock().unwrap();
        if let Err(msg) = background.ensure_kernel(&mut lock) {
            eprintln!("Kernel: {msg}");
        }
        drop(lock);
        background.ready.send_replace(true);
    });
    let routes = Router::new()
        .route(
            "/",
            get(|| async { Html(include_str!("../../../notebook/web/index.html")) }),
        )
        .route(
            "/transformer.irstnb",
            get(|| async { include_str!("../../../notebook/samples/transformer.irstnb") }),
        )
        .route(
            "/editor.js",
            get(|| async {
                (
                    [("content-type", "text/javascript")],
                    include_str!("../../../notebook/web/editor.js"),
                )
            }),
        )
        .route(
            "/assets/kalmar-saturn-rustbook.png",
            get(|| async {
                (
                    [("content-type", "image/png")],
                    include_bytes!("../../../assets/kalmar-saturn-rustbook.png").as_slice(),
                )
            }),
        )
        .route(
            "/assets/kalmar-logo.png",
            get(|| async {
                (
                    [("content-type", "image/png")],
                    include_bytes!("../../../assets/kalmar-logo.png").as_slice(),
                )
            }),
        )
        .route(
            "/assets/kalmar-icon.png",
            get(|| async {
                (
                    [("content-type", "image/png")],
                    include_bytes!("../../../assets/kalmar-icon.png").as_slice(),
                )
            }),
        )
        .route(
            "/workspace.css",
            get(|| async {
                (
                    [("content-type", "text/css")],
                    include_str!("../../../notebook/web/workspace.css"),
                )
            }),
        )
        .route(
            "/workspace.js",
            get(|| async {
                (
                    [("content-type", "text/javascript")],
                    include_str!("../../../notebook/web/workspace.js"),
                )
            }),
        )
        .route(
            "/format.js",
            get(|| async {
                (
                    [("content-type", "text/javascript")],
                    include_str!("../../../notebook/web/format.js"),
                )
            }),
        )
        .route(
            "/i18n.js",
            get(|| async {
                (
                    [("content-type", "text/javascript")],
                    include_str!("../../../notebook/web/i18n.js"),
                )
            }),
        )
        .route("/api/readfile", post(read_file))
        .route("/api/generate-stream", post(cluster::batch::handler))
        .route("/api/local-complete", post(local_llm::handler))
        .route("/api/{op}", post(api))
        .layer(DefaultBodyLimit::max(16 * 1024 * 1024))
        .with_state(app);
    axum::serve(socket, routes).await
}
