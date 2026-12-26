//! Only the selected token windows and model state cross SSH.
mod corpus;
use corpus::Corpus;
#[path = "../../kalmar-compute/device/decoder.rs"]
mod decoder;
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
impl Job {
    fn parse(body: &[u8]) -> Result<Self, String> {
        if body.len() > 400000 {
            return Err("Invalid cluster request".into());
        }
        let job: Self = serde_json::from_slice(body).map_err(|_| "Expected nodes and steps")?;
        if !(1..=4).contains(&job.nodes.len()) || !(1..=128).contains(&job.steps) {
            return Err("Expected 1–4 nodes and 1–128 steps".into());
        }
        for (i, (name, nic)) in job.nodes.iter().enumerate() {
            super::gpu::target(name.as_bytes())?;
            if name.trim() != name
                || job.nodes[..i]
                    .iter()
                    .any(|(h, _)| h.eq_ignore_ascii_case(name))
            {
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
        if !matches!(job.heads.unwrap_or(1), 1 | 2 | 4)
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
            || s.heads != heads
            || s.bf16 != bf16
            || s.size != nodes.len()
            || s.corpus != corpus
            || s.state.len() != decoder::STATE
            || s.step > 1000000
            || s.state.iter().any(|v| !v.is_finite())
        {
            return Err(
                "Checkpoint requires matching data, head count, precision and node count".into(),
            );
        }
        s
    } else {
        let mut state = vec![0.; decoder::STATE];
        state[..decoder::PARAMS].copy_from_slice(&decoder::initial());
        Snapshot {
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
    let mut workers = Vec::new();
    let mut id = [0; 128];
    let size = nodes.len();
    for (rank, (host, nic)) in nodes.iter().enumerate() {
        let command=format!("NCCL_SOCKET_IFNAME={nic} NCCL_IB_DISABLE=1 NCCL_BUFFSIZE=1048576 NCCL_MAX_NCHANNELS=2 timeout 60 ~/.local/lib/kalmar/decoder-v2/rank decoder {rank} {size} {steps}");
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
                .map_err(|_| format!("{host}: check SSH and decoder-v1 installation"))?;
        } else {
            worker
                .0
                .stdin
                .as_mut()
                .unwrap()
                .write_all(&id)
                .map_err(|_| format!("{host}: handshake failed"))?;
        }
        let mut packet = Vec::new();
        for v in [
            vocab as f32,
            heads as f32,
            u8::from(bf16) as f32,
            start as f32,
        ]
        .into_iter()
        .chain(saved.state.iter().copied())
        .chain((start..start + steps).flat_map(|step| saved.corpus.window(step, rank, size)))
        {
            packet.extend(v.to_le_bytes());
        }
        worker
            .0
            .stdin
            .take()
            .unwrap()
            .write_all(&packet)
            .map_err(|_| format!("{host}: failed to send training state"))?;
        workers.push(worker);
    }
    let mut result = None;
    for (i, mut worker) in workers.into_iter().enumerate() {
        let mut bytes = vec![0; 4 * (decoder::STATE + steps)];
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
    let values: Vec<_> = result
        .unwrap()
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
                &saved.corpus.window(start, rank, size),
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
                let window = saved.corpus.window(start + index, rank, size);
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
    let prompt = &saved.corpus.ids[..4];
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
        "vocab":vocab,"tokens":saved.corpus.ids.len(),"merges":saved.corpus.merges,"prediction":token,"piece":String::from_utf8_lossy(piece),"ms":started.elapsed().as_millis()}),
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
    #[serde(default)]
    host: Option<String>,
    #[serde(default)]
    extended: bool,
    prompt: String,
    count: usize,
}

fn cuda_tokens(
    host: &str,
    s: &Snapshot,
    ids: &[usize],
    count: usize,
) -> Result<Vec<usize>, String> {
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
    let mut rank = Rank(
        Command::new("timeout")
            .args([
                "35",
                "ssh",
                "-T",
                "-oBatchMode=yes",
                "-oClearAllForwardings=yes",
                "-oConnectTimeout=4",
                "--",
                host,
                "timeout 25 ~/.local/lib/kalmar/infer-v1/rank generate",
            ])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .map_err(|_| "Cannot start SSH")?,
    );
    rank.0
        .stdin
        .take()
        .unwrap()
        .write_all(
            &packet
                .into_iter()
                .flat_map(f32::to_le_bytes)
                .collect::<Vec<_>>(),
        )
        .map_err(|_| "CUDA input failed")?;
    let mut output = Vec::new();
    rank.0
        .stdout
        .take()
        .unwrap()
        .take((4 * count + 1) as u64)
        .read_to_end(&mut output)
        .map_err(|_| "CUDA output failed")?;
    if output.len() != 4 * count || !rank.0.wait().is_ok_and(|s| s.success()) {
        return Err("CUDA generation failed. Check SSH and infer-v1 installation".into());
    }
    output
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| {
            let id = u32::from_le_bytes(*b) as usize;
            (id < s.corpus.pieces.len())
                .then_some(id)
                .ok_or_else(|| "Invalid CUDA token".into())
        })
        .collect()
}

/// Read a completed snapshot without changing training state.
pub fn generate(body: &[u8], session: &str) -> Result<Value, String> {
    if body.len() > 32768 {
        return Err("Request too large".into());
    }
    let Prompt {
        host,
        prompt,
        count,
        extended,
    } = serde_json::from_slice(body).map_err(|_| "Invalid inference request")?;
    if prompt.len() > 4096 || !(1..=128).contains(&count) {
        return Err("Use at most 4096 prompt bytes and 1–128 tokens".into());
    }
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
        || !matches!(s.heads, 1 | 2 | 4)
        || s.state.len() != decoder::STATE
        || s.state.iter().any(|v| !v.is_finite())
    {
        return Err("Invalid model state".into());
    }
    let mut context = s.corpus.encode_prompt(&prompt)?;
    let input = context.len();
    let mut bytes = Vec::new();
    let remote = host
        .as_deref()
        .map(|h| cuda_tokens(h, &s, &context, count))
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
        let window = &context[context.len().saturating_sub(4)..];
        let id = if let Some(ids) = &remote {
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
    Ok(
        json!({"host":host,"context":if extended || remote.is_some() {128} else {4},"text":String::from_utf8_lossy(&bytes),"ids":&context[input..],"promptTokens":input,"step":s.step,"heads":s.heads}),
    )
}
