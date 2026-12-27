//! Only the selected token windows and model state cross SSH.
pub(super) mod batch;
mod corpus;
pub(super) mod parallel;
pub(super) mod weights;
use corpus::Corpus;
#[path = "../../kalmar-compute/device/decoder.rs"]
mod decoder;
#[path = "../../kalmar-compute/device/stream.rs"]
#[allow(dead_code)]
mod stream;
use serde::Deserialize;
use serde_json::{json, Value};
use std::{
    io::{Read, Write},
    process::{Child, Command, Stdio},
    sync::Mutex,
};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Job {
    #[serde(default = "default_context")]
    context: usize,
    nodes: Vec<(String, String)>,
    steps: usize,
    #[serde(default)]
    heads: Option<usize>,
    #[serde(default)]
    bf16: bool,
    #[serde(default)]
    text: String,
    #[serde(default)]
    checkpoint: String,
}
fn default_context() -> usize {
    4
}
impl Job {
    fn parse(body: &[u8]) -> Result<Self, String> {
        if body.len() > 400000 {
            return Err("Invalid cluster request".into());
        }
        let job: Self = serde_json::from_slice(body).map_err(|_| "Expected nodes and steps")?;
        if !(1..=4).contains(&job.nodes.len()) || !(1..=128).contains(&job.steps) {
            return Err("Expected 1–4 nodes and 1–128 steps".into());
        }
        validate_nodes(&job.nodes)?;
        if !matches!(job.context, 4 | 16)
            || !matches!(job.heads.unwrap_or(1), 1 | 2 | 4)
            || !matches!(job.checkpoint.as_str(), "" | "save" | "resume")
        {
            return Err("Invalid decoder configuration".into());
        }
        Ok(job)
    }
}
struct Rank(Child);
impl Drop for Rank {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

#[derive(serde::Serialize, Deserialize)]
struct Snapshot {
    #[serde(default = "default_context")]
    context: usize,
    version: u32,
    heads: usize,
    bf16: bool,
    size: usize,
    step: usize,
    corpus: Corpus,
    state: Vec<f32>,
}
impl Snapshot {
    fn save(&self, path: &str) -> Result<(), String> {
        use std::fs::{rename, File};
        let tmp = format!("{path}.{}", kalmar_kernel::id());
        let mut f = File::create_new(&tmp).map_err(|e| e.to_string())?;
        let result = (|| -> std::io::Result<()> {
            serde_json::to_writer(&mut f, self)?;
            f.sync_all()?;
            rename(&tmp, path)
        })();
        if result.is_err() {
            let _ = std::fs::remove_file(tmp);
        }
        result.map_err(|e| e.to_string())
    }
}

pub fn metrics(body: &[u8]) -> Result<Value, String> {
    if std::env::var("KALMAR_SPARK_CHECKS").as_deref() != Ok("1") {
        return Err("Remote execution disabled".into());
    }
    let host = super::gpu::target(body)?;
    let output=Command::new("timeout").args(["7","ssh","-T","-oBatchMode=yes","-oClearAllForwardings=yes","-oConnectTimeout=4","--",host,
        "nvidia-smi -i 0 --query-gpu=name,utilization.gpu,memory.used,temperature.gpu --format=csv,noheader,nounits"]).output().map_err(|e|e.to_string())?;
    let text = String::from_utf8_lossy(&output.stdout);
    let parts: Vec<_> = text.trim().split(',').map(str::trim).collect();
    if !output.status.success() || parts.len() != 4 {
        return Err("GPU metrics unavailable".into());
    }
    let number = |i: usize| parts[i].parse::<u32>().ok();
    Ok(json!({"device":parts[0],"gpu":number(1),"memory":number(2),"temperature":number(3)}))
}

pub fn train(body: &[u8], session: &str) -> Result<Value, String> {
    static BUSY: Mutex<()> = Mutex::new(());
    if std::env::var("KALMAR_SPARK_CHECKS").as_deref() != Ok("1") {
        return Err("Remote execution disabled".into());
    }
    let _guard = BUSY
        .try_lock()
        .map_err(|_| "Another training job is running")?;
    let Job {
        context,
        nodes,
        steps,
        heads,
        bf16,
        text,
        checkpoint,
    } = Job::parse(body)?;
    let heads = heads.unwrap_or(1);
    let corpus = Corpus::new(&text)?;
    let path = format!("{session}.decoder-v2");
    let mut saved = if checkpoint == "resume" {
        let s: Snapshot =
            serde_json::from_slice(&std::fs::read(&path).map_err(|_| "No saved decoder")?)
                .map_err(|_| "Invalid checkpoint")?;
        if s.version != 2
            || s.context != context
            || s.heads != heads
            || s.bf16 != bf16
            || s.size != nodes.len()
            || s.corpus != corpus
            || s.state.len() != decoder::STATE
            || s.step > 1000000
            || s.state.iter().any(|v| !v.is_finite())
        {
            return Err(
                "Checkpoint requires matching context, data, head count, precision and node count"
                    .into(),
            );
        }
        s
    } else {
        let mut state = vec![0.; decoder::STATE];
        state[..decoder::PARAMS].copy_from_slice(&decoder::initial());
        Snapshot {
            context,
            version: 2,
            heads,
            bf16,
            size: nodes.len(),
            step: 0,
            corpus,
            state,
        }
    };
    let vocab = saved.corpus.pieces.len();
    let start = saved.step;
    let started = std::time::Instant::now();
    let size = nodes.len();
    let (folder, mode) = if context == 16 {
        ("decoder-v3", "decoder16")
    } else {
        ("decoder-v2", "decoder")
    };
    let result = distributed(
        &nodes,
        folder,
        mode,
        steps,
        decoder::STATE + steps,
        |rank| {
            let mut packet = Vec::new();
            for v in [
                vocab as f32,
                heads as f32,
                u8::from(bf16) as f32,
                start as f32,
            ]
            .into_iter()
            .chain(saved.state.iter().copied())
            .chain(
                (start..start + steps)
                    .flat_map(|step| saved.corpus.window(step, rank, size, context)),
            ) {
                packet.extend(v.to_le_bytes());
            }
            packet
        },
    )?;
    let values: Vec<_> = result
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect();
    if values.iter().any(|v| !v.is_finite()) {
        return Err("Nonfinite training result".into());
    }
    let losses = &values[decoder::STATE..];
    let first = (0..size)
        .map(|rank| {
            decoder::evaluate(
                saved.state[..decoder::PARAMS].try_into().unwrap(),
                heads,
                bf16,
                vocab,
                &saved.corpus.window(start, rank, size, context),
                decoder::PARAMS,
            )
            .0
        })
        .sum::<f32>()
        / size as f32;
    let mut max_error = (losses[0] - first).abs();
    // Keep the end-to-end CPU oracle for the small synthetic dataset.
    // Larger vocabularies only recompute the first loss on the host.
    if text.is_empty() && !bf16 {
        let mut cpu = saved.state.clone();
        for (index, &observed) in losses.iter().enumerate() {
            let t = (start + index + 1) as i32;
            let mut entropy = 0.;
            let mut grads = [0.; 112];
            for rank in 0..size {
                let window = saved.corpus.window(start + index, rank, size, context);
                for (lane, g) in grads.iter_mut().enumerate() {
                    let (value, d) = decoder::evaluate(
                        cpu[..decoder::PARAMS].try_into().unwrap(),
                        heads,
                        false,
                        4,
                        &window,
                        lane,
                    );
                    if lane == 0 {
                        entropy += value;
                    }
                    *g += d;
                }
            }
            max_error = max_error.max((entropy / size as f32 - observed).abs());
            for (lane, g) in grads.into_iter().enumerate() {
                let g = g / size as f32;
                let m = lane + decoder::PARAMS;
                let v = m + decoder::PARAMS;
                cpu[m] = 0.9 * cpu[m] + 0.1 * g;
                cpu[v] = 0.999 * cpu[v] + 0.001 * g * g;
                let correction1 = 1. - 0.9f64.powi(t) as f32;
                let correction2 = 1. - 0.999f64.powi(t) as f32;
                cpu[lane] = cpu[lane] * 0.9997
                    - 0.03 * (cpu[m] / correction1) / ((cpu[v] / correction2).sqrt() + 1e-8);
            }
        }
        for (&expected, &actual) in cpu.iter().zip(&values) {
            max_error = max_error.max((expected - actual).abs());
        }
    }
    if !max_error.is_finite() || max_error > 0.0001 {
        return Err(format!("CPU loss comparison failed ({max_error})"));
    }
    saved.state.copy_from_slice(&values[..decoder::STATE]);
    saved.step += steps;
    let prompt = &saved.corpus.ids[..context.min(saved.corpus.ids.len())];
    let token = decoder::predict(
        saved.state[..decoder::PARAMS].try_into().unwrap(),
        heads,
        bf16,
        vocab,
        prompt,
    );
    if !checkpoint.is_empty() {
        saved.save(&path)?;
    }
    let piece = &saved.corpus.pieces[token];
    Ok(
        json!({"ranks":size,"steps":steps,"total":saved.step,"losses":losses,"maxError":max_error,
        "context":context,"vocab":vocab,"tokens":saved.corpus.ids.len(),"merges":saved.corpus.merges,"prediction":token,"piece":String::from_utf8_lossy(piece),"ms":started.elapsed().as_millis()}),
    )
}
#[test]
fn validate() {
    for host in ["node", "-arg", "bad;command", "node ", ""] {
        assert!(Job::parse(
            json!({"nodes":[["node","eth0"],[host,"eth1"]],"steps":10})
                .to_string()
                .as_bytes()
        )
        .is_err());
    }
    assert!(Job::parse(br#"{"nodes":[["a","eth0"],["b","eth;id"]],"steps":1}"#).is_err());
    assert!(Job::parse(br#"{"nodes":[["a","eth0"],["b","eth1"]],"steps":128}"#).is_ok());
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Prompt {
    weights: Option<String>,
    #[serde(default)]
    host: Option<String>,
    #[serde(default)]
    extended: bool,
    prompt: String,
    count: usize,
}

type Slot = std::sync::Arc<Mutex<Option<Connection>>>;

// Hold the pool lock for lookup only. A checked-out slot cannot be evicted.
fn connection_slot(key: String) -> Result<Slot, String> {
    static POOL: Mutex<Vec<(String, Slot)>> = Mutex::new(Vec::new());
    let mut pool = POOL.lock().map_err(|_| "CUDA pool unavailable")?;
    let slot = if let Some(i) = pool.iter().position(|(name, _)| name == &key) {
        pool.remove(i).1
    } else {
        if pool.len() == 4 {
            let i = pool
                .iter()
                .position(|(_, s)| std::sync::Arc::strong_count(s) == 1)
                .ok_or("All CUDA hosts busy")?;
            pool.remove(i);
        }
        Slot::default()
    };
    pool.push((key, slot.clone()));
    Ok(slot)
}

struct Connection {
    since: std::time::Instant,
    rank: Rank,
    compact: bool,
    previous: Vec<u8>,
}

fn cuda_tokens(
    session: &str,
    host: &str,
    s: &Snapshot,
    ids: &[usize],
    count: usize,
) -> Result<(Vec<usize>, Value), String> {
    if std::env::var("KALMAR_SPARK_CHECKS").as_deref() != Ok("1") {
        return Err("SSH disabled. Start with KALMAR_SPARK_CHECKS=1".into());
    }
    let host = super::gpu::target(host.as_bytes())?;
    let mut packet = s.state[..decoder::PARAMS].to_vec();
    packet.extend([
        s.heads as f32,
        u8::from(s.bf16) as f32,
        s.corpus.pieces.len() as f32,
        ids.len() as f32,
        count as f32,
    ]);
    packet.extend(
        ids[ids.len().saturating_sub(128)..]
            .iter()
            .map(|&id| id as f32),
    );
    packet.resize(decoder::OUTPUT, 0.);
    let slot = connection_slot(format!("{session}@{host}"))?;
    let mut guard = slot.try_lock().map_err(|_| "CUDA host busy")?;
    let mut existing = guard.take();
    if existing.as_mut().is_some_and(|c| {
        c.since.elapsed().as_secs() >= 90 || !matches!(c.rank.0.try_wait(), Ok(None))
    }) {
        existing = None;
    }
    let reused = existing.is_some();
    let mut connection = if let Some(c) = existing {
        c
    } else {
        let child = Command::new("timeout")
            .args([
                "-k",
                "2",
                "125",
                "ssh",
                "-T",
                "-oBatchMode=yes",
                "-oClearAllForwardings=yes",
                "-oConnectTimeout=4",
                "--",
                host,
                "if test -x ~/.local/lib/kalmar/decoder-v4/rank; then printf 4; exec timeout 120 ~/.local/lib/kalmar/decoder-v4/rank stream; else printf 3; exec timeout 120 ~/.local/lib/kalmar/decoder-v3/rank generate; fi",
            ])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .map_err(|_| "Cannot start SSH")?;
        Connection {
            since: std::time::Instant::now(),
            rank: Rank(child),
            compact: false,
            previous: Vec::new(),
        }
    };
    let packet = packet
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect::<Vec<_>>();
    let bytes = if connection.compact {
        stream::encode(&connection.previous, &packet, count)
    } else {
        packet.clone()
    };
    let sent = bytes.len();
    let (tx, rx) = std::sync::mpsc::sync_channel(1);
    std::thread::spawn(move || {
        let mut output = vec![0; 40 + 4 * count];
        let child = &mut connection.rank.0;
        if child.stdin.as_mut().unwrap().write_all(&bytes).is_err() {
            return;
        }
        let stdout = child.stdout.as_mut().unwrap();
        if !reused {
            let mut version = [0];
            if stdout.read_exact(&mut version).is_err() {
                return;
            }
            connection.compact = match version[0] {
                b'4' => true,
                b'3' => false,
                _ => return,
            };
        }
        if stdout.read_exact(&mut output).is_ok() {
            let _ = tx.send((connection, output));
        }
    });
    let (mut connection, output) = rx
        .recv_timeout(std::time::Duration::from_secs(30))
        .map_err(|_| "CUDA generation failed. Check SSH and decoder worker installation")?;
    let metrics: Vec<_> = output[..40]
        .as_chunks::<8>()
        .0
        .iter()
        .map(|b| u64::from_le_bytes(*b))
        .collect();
    if metrics[0] > 1 || metrics[2] > metrics[3] || metrics[4] != decoder::WORDS as u64 * 4 {
        return Err("Invalid CUDA metrics".into());
    }
    let tokens = output[40..]
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| {
            let id = u32::from_le_bytes(*b) as usize;
            (id < s.corpus.pieces.len())
                .then_some(id)
                .ok_or_else(|| "Invalid CUDA token".to_string())
        })
        .collect::<Result<Vec<_>, _>>()?;
    if connection.compact {
        connection.previous = packet;
    }
    *guard = Some(connection);
    Ok((
        tokens,
        json!({"requestBytes":sent,"connectionReused":reused,"cacheHit":metrics[0]==1,"deviceMicros":metrics[1],"freeBytes":metrics[2],"totalBytes":metrics[3],"bufferBytes":metrics[4]}),
    ))
}
/// Read a completed snapshot without changing training state.
pub fn generate(body: &[u8], session: &str) -> Result<Value, String> {
    let started = std::time::Instant::now();
    if body.len() > 131072 {
        return Err("Request too large".into());
    }
    let Prompt {
        weights,
        host,
        prompt,
        count,
        extended,
    } = serde_json::from_slice(body).map_err(|_| "Invalid inference request")?;
    if prompt.len() > 4096 || !(1..=128).contains(&count) {
        return Err("Use at most 4096 prompt bytes and 1–128 tokens".into());
    }
    let (s, mut context) = weights::model(session, weights, &prompt)?;
    let input = context.len();
    let mut bytes = Vec::new();
    let remote = host
        .as_deref()
        .map(|h| cuda_tokens(session, h, &s, &context, count))
        .transpose()?;
    let mut cache = (extended && remote.is_none()).then(|| {
        decoder::cached_tokens(
            s.state[..decoder::PARAMS].try_into().unwrap(),
            s.heads,
            s.bf16,
            s.corpus.pieces.len(),
            &context,
        )
    });
    for index in 0..count {
        let window = &context[context.len().saturating_sub(s.context)..];
        let id = if let Some((ids, _)) = &remote {
            ids[index]
        } else if let Some(stream) = &mut cache {
            stream.next().unwrap()
        } else {
            decoder::predict(
                s.state[..decoder::PARAMS].try_into().unwrap(),
                s.heads,
                s.bf16,
                s.corpus.pieces.len(),
                window,
            )
        };
        let piece = &s.corpus.pieces[id];
        if bytes.len() + piece.len() > 65536 {
            return Err("Generated text exceeds 64 KiB".into());
        }
        bytes.extend_from_slice(piece);
        context.push(id);
    }
    let elapsed = started.elapsed().as_secs_f64().max(1e-9);
    Ok(
        json!({"latencyMs":elapsed*1000.,"tokensPerSecond":count as f64/elapsed,"cuda":remote.as_ref().map(|(_,m)|m),"trainingContext":s.context,"host":host,"context":if extended || remote.is_some() {128} else {s.context},"text":String::from_utf8_lossy(&bytes),"ids":&context[input..],"promptTokens":input,"step":s.step,"heads":s.heads}),
    )
}

#[test]
fn context_controls_training_window_and_loss() {
    let corpus = Corpus::new("abcdefghijklmnopqrstuvwxyzaabbccddeeffgghhiijj").unwrap();
    let window = corpus.window(1, 0, 1, 16);
    assert_eq!(window.len(), 17);
    assert_eq!(window[0], corpus.ids[16 % corpus.ids.len()] as f32);
    let weights = decoder::initial();
    let loss = |tokens: &[f32]| {
        decoder::evaluate(
            &weights,
            2,
            false,
            corpus.pieces.len(),
            tokens,
            decoder::PARAMS,
        )
        .0
    };
    let mut changed = window.clone();
    changed[16] = (changed[16] + 1.) % corpus.pieces.len() as f32;
    assert_ne!(loss(&window), loss(&changed));
    assert_eq!(loss(&window[..5]), loss(&changed[..5]));
}

#[test]
fn training_context_defaults_and_validation() {
    let mut job = json!({"nodes":[["node","eth0"]],"steps":1});
    assert_eq!(Job::parse(job.to_string().as_bytes()).unwrap().context, 4);
    for context in [0, 4, 8, 16, 128] {
        job["context"] = json!(context);
        assert_eq!(
            Job::parse(job.to_string().as_bytes()).is_ok(),
            matches!(context, 4 | 16)
        );
    }
}

fn load_snapshot(session: &str) -> Result<Snapshot, String> {
    let path = format!("{session}.decoder-v2");
    let mut file = std::fs::File::open(path).map_err(|_| "No saved decoder in this session")?;
    let mut data = Vec::new();
    Read::by_ref(&mut file)
        .take(2097153)
        .read_to_end(&mut data)
        .map_err(|_| "Cannot read checkpoint")?;
    if data.len() > 2097152 {
        return Err("Invalid checkpoint size".into());
    }
    let s: Snapshot = serde_json::from_slice(&data).map_err(|_| "Invalid checkpoint")?;
    if s.version != 2
        || !matches!(s.context, 4 | 16)
        || !matches!(s.heads, 1 | 2 | 4)
        || s.state.len() != decoder::STATE
        || s.state.iter().any(|v| !v.is_finite())
    {
        return Err("Invalid model state".into());
    }
    Ok(s)
}
fn prompt_ids(s: &Snapshot, prompt: &str) -> Result<Vec<usize>, String> {
    let mut context = s.corpus.encode_prompt(prompt)?;
    if prompt.is_empty() {
        context = s.corpus.ids[..s.context.min(s.corpus.ids.len())].to_vec();
    }
    Ok(context)
}

fn validate_nodes(nodes: &[(String, String)]) -> Result<(), String> {
    for (i, (name, nic)) in nodes.iter().enumerate() {
        super::gpu::target(name.as_bytes())?;
        if name.trim() != name || nodes[..i].iter().any(|(h, _)| h.eq_ignore_ascii_case(name)) {
            return Err("Use distinct SSH hosts".into());
        }
        if nic.is_empty()
            || nic.len() > 15
            || !nic
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b"._-".contains(&b))
        {
            return Err("Invalid network interface".into());
        }
    }

    Ok(())
}
fn distributed(
    nodes: &[(String, String)],
    folder: &str,
    mode: &str,
    steps: usize,
    words: usize,
    packet_for: impl Fn(usize) -> Vec<u8>,
) -> Result<Vec<u8>, String> {
    let mut workers = Vec::new();
    let mut id = [0; 128];
    let size = nodes.len();
    for (rank, (host, nic)) in nodes.iter().enumerate() {
        let command=format!("NCCL_SOCKET_IFNAME={nic} NCCL_IB_DISABLE=1 NCCL_BUFFSIZE=1048576 NCCL_MAX_NCHANNELS=2 timeout 60 ~/.local/lib/kalmar/{folder}/rank {mode} {rank} {size} {steps}");
        let child = Command::new("timeout")
            .args([
                "-k",
                "2",
                "75",
                "ssh",
                "-T",
                "-oBatchMode=yes",
                "-oConnectTimeout=8",
                "-oClearAllForwardings=yes",
                "--",
                host,
                &command,
            ])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .map_err(|e| e.to_string())?;
        let mut worker = Rank(child);
        if rank == 0 {
            worker
                .0
                .stdout
                .as_mut()
                .unwrap()
                .read_exact(&mut id)
                .map_err(|_| format!("{host}: check SSH and {folder} installation"))?;
        } else {
            worker
                .0
                .stdin
                .as_mut()
                .unwrap()
                .write_all(&id)
                .map_err(|_| format!("{host}: handshake failed"))?;
        }
        let packet = packet_for(rank);
        worker
            .0
            .stdin
            .take()
            .unwrap()
            .write_all(&packet)
            .map_err(|_| format!("{host}: failed to send decoder input"))?;
        workers.push(worker);
    }
    let mut result = None;
    for (i, mut worker) in workers.into_iter().enumerate() {
        let mut bytes = vec![0; 4 * words];
        let output = worker.0.stdout.as_mut().unwrap();
        if output.read_exact(&mut bytes).is_err()
            || output.read(&mut [0]).ok() != Some(0)
            || !worker.0.wait().is_ok_and(|s| s.success())
        {
            return Err(format!(
                "{}: check CUDA, NCCL and network interfaces",
                nodes[i].0
            ));
        }
        if result.as_ref().is_some_and(|prior| prior != &bytes) {
            return Err("NCCL replicas disagree".into());
        }
        result = Some(bytes);
    }

    result.ok_or_else(|| "No ranks".into())
}
