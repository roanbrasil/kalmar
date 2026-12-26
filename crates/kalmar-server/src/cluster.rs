//! Fixed, synthetic training job. No notebook code or data crosses SSH.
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
}
impl Job {
    fn parse(body: &[u8]) -> Result<Self, String> {
        if body.len() > 2048 {
            return Err("Invalid cluster request".into());
        }
        let job: Self = serde_json::from_slice(body).map_err(|_| "Expected nodes and steps")?;
        if !(2..=4).contains(&job.nodes.len()) || !(1..=128).contains(&job.steps) {
            return Err("Expected 2–4 nodes and 1–128 steps".into());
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

pub fn train(body: &[u8]) -> Result<Value, String> {
    static BUSY: Mutex<()> = Mutex::new(());
    if std::env::var("KALMAR_SPARK_CHECKS").as_deref() != Ok("1") {
        return Err("Remote execution disabled".into());
    }
    let _guard = BUSY
        .try_lock()
        .map_err(|_| "Another training job is running")?;
    let Job { nodes, steps } = Job::parse(body)?;
    let started = std::time::Instant::now();
    let mut workers = Vec::new();
    let mut id = [0; 128];
    let size = nodes.len();
    for (rank, (host, nic)) in nodes.iter().enumerate() {
        let command=format!("NCCL_SOCKET_IFNAME={nic} NCCL_IB_DISABLE=1 timeout 60 ~/.local/lib/kalmar/decoder-v1/rank decoder {rank} {size} {steps}");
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
        worker.0.stdin.take();
        workers.push(worker);
    }
    let mut result = None;
    for (i, mut worker) in workers.into_iter().enumerate() {
        let mut bytes = vec![0; 4 * (decoder::PARAMS + steps)];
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
    let (history, weights) = decoder::reference(size, steps);
    let mut max_error = 0f32;
    for (&v, w) in values.iter().zip(weights.into_iter().chain(history)) {
        if !v.is_finite() || !w.is_finite() {
            return Err("Nonfinite training result".into());
        }
        max_error = max_error.max((v - w).abs());
    }
    if max_error > 0.0001 {
        return Err(format!("CPU comparison failed ({max_error})"));
    }
    Ok(
        json!({"ranks":size,"steps":steps,"losses":&values[decoder::PARAMS..],"maxError":max_error,"ms":started.elapsed().as_millis()}),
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
