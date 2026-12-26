//! Each private workspace owns a long-lived Evcxr process in a networkless container.
use rustc_lexer::{tokenize, TokenKind};
use std::{
    io::{Read, Write},
    process::{Child, ChildStdin, Command, Stdio},
    sync::mpsc::{self, Receiver},
    time::{Duration, Instant},
};

pub fn id() -> String {
    let mut bytes = [0u8; 16];
    getrandom::fill(&mut bytes).expect("OS random source");
    format!("{:032x}", u128::from_be_bytes(bytes))
}
fn single_line(src: &str) -> Result<String, String> {
    let mut offset = 0;
    let mut result = String::new();
    for tok in tokenize(src) {
        let s = &src[offset..offset + tok.len];
        offset += tok.len;
        match tok.kind {
            TokenKind::Whitespace
            | TokenKind::LineComment
            | TokenKind::BlockComment { terminated: true } => result.push(' '),
            TokenKind::BlockComment { terminated: false } => {
                return Err("Comentário incompleto".into())
            }
            _ if s.contains(['\n', '\r']) => {
                return Err("Use \\n em literais com múltiplas linhas".into())
            }
            _ => result.push_str(s),
        }
    }
    if result.trim_start().starts_with(':') {
        return Err("Apenas células Rust são aceitas".into());
    }
    Ok(result)
}

use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc,
};
/// CUDA operations confirmed by a worker during the last evaluation.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct DeviceUse {
    pub operations: usize,
    pub names: Vec<String>,
    pub remote: bool,
}

/// Separate worker reports from what the cell printed.
fn device_use(text: &str) -> (String, DeviceUse) {
    let mut used = DeviceUse::default();
    let mut rest = text;
    let mut out = String::with_capacity(text.len());
    while let Some((before, after)) = rest.split_once("\x1edevice\t") {
        let Some((event, tail)) = after.split_once('\x1f') else {
            break;
        };
        out.push_str(before);
        let mut fields = event.split('\t');
        used.remote |= fields.next() == Some("ssh");
        used.operations += 1;
        if let Some(name) = fields.nth(1).filter(|n| !n.is_empty()) {
            if !used.names.iter().any(|n| n == name) {
                used.names.push(name.into());
            }
        }
        rest = tail
            .strip_prefix("\r\n")
            .or_else(|| tail.strip_prefix('\n'))
            .unwrap_or(tail);
    }
    out.push_str(rest);
    (out, used)
}

pub struct Kernel {
    device: DeviceUse,
    tracked: bool,
    uploads: std::collections::BTreeMap<String, usize>,
    stop: Arc<AtomicBool>,
    name: String,
    child: Child,
    input: ChildStdin,
    rx: Receiver<Vec<u8>>,
}
fn kill(name: &str) {
    if name.starts_with("kalmar-run-") {
        // A stalled daemon must not block switching back to the live CPU kernel.
        let _ = Command::new("timeout")
            .args(["-k", "2s", "8s", "docker", "rm", "-f", name])
            .output();
    }
}
impl Drop for Kernel {
    fn drop(&mut self) {
        if self.gpu_container().is_none() {
            let _ = self.child.kill();
            let _ = std::fs::remove_dir_all(format!(".kalmar/{}", self.name));
        } else {
            let _ = self.child.kill();
            kill(&self.name);
        }
        let _ = self.child.wait();
    }
}
impl Kernel {
    pub fn native_cuda() -> bool {
        std::env::var("KALMAR_CUDA_BACKEND").as_deref() != Ok("docker")
            && [
                "/dev/nvidiactl",
                "/dev/nvidia0",
                "/dev/nvidia-uvm",
                ".kalmar/runtime/bin/kalmar-compute",
                ".kalmar/runtime/bin/kalmar.ptx",
            ]
            .iter()
            .all(|p| std::path::Path::new(p).exists())
    }
    pub fn set_stop(&mut self, stop: Arc<AtomicBool>) {
        self.stop = stop;
    }
    pub fn gpu_container(&self) -> Option<String> {
        self.name
            .starts_with("kalmar-run-")
            .then(|| self.name.clone())
    }

    pub fn start(
        name: String,
        gpu: bool,
        libs: &[String],
        stop: Arc<AtomicBool>,
    ) -> Result<Self, String> {
        if !name.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-')
            || !(name.starts_with("cpu-") || name.starts_with("kalmar-run-"))
        {
            return Err("Identificador inválido".into());
        }
        let native = gpu && Self::native_cuda();
        let name = if native {
            format!("native-{name}")
        } else {
            name
        };
        let mut cmd = Command::new("docker");
        cmd.args([
            "run",
            "--rm",
            "--pull=never",
            "-i",
            "--network=none",
            "--read-only",
            "--cap-drop=ALL",
            "--user=1000:1000",
            "--memory=4g",
            "--cpus=4",
            "--pids-limit=256",
            "--tmpfs",
            "/tmp:exec,nosuid,size=2g,mode=1777",
            "--name",
            &name,
        ]);
        if gpu && !native {
            let check = Command::new("timeout")
                .args([
                    "12",
                    "docker",
                    "image",
                    "inspect",
                    "--format",
                    "{{.Id}}",
                    "kalmar-rust:local",
                ])
                .output()
                .map_err(|e| e.to_string())?;
            if !check.status.success() {
                return Err(
                    if String::from_utf8_lossy(&check.stderr).contains("No such image") {
                        "Missing kalmar-rust:local. Run bash notebook/build.sh --gpu.".into()
                    } else {
                        "Docker unavailable. Check docker info and NVIDIA Container Toolkit.".into()
                    },
                );
            }
            cmd.args(["--runtime=nvidia", "--gpus", "all"]);
            cmd.args(["--env", "KALMAR_DEVICE_EVENTS=1"]);
            for (i, path) in libs.iter().enumerate() {
                cmd.args([
                    "--mount",
                    &format!("type=bind,src={path},dst=/gpu/{i},readonly"),
                ]);
            }
        }
        // Only the explicitly enabled session directory persists across kernels.
        let persistent = std::env::var("KALMAR_CHECKPOINTS").as_deref() == Ok("1");
        let mut storage = None;
        if persistent {
            let session = std::env::var("KALMAR_SESSION").unwrap_or_else(|_| "lab".into());
            if session.is_empty()
                || !session
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b"-_".contains(&b))
            {
                return Err("Invalid checkpoint session".into());
            }
            let dir = std::fs::canonicalize(".kalmar")
                .map_err(|e| e.to_string())?
                .join(format!("{session}.checkpoints"));
            std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
            if dir.is_symlink() || !dir.is_dir() || dir.to_string_lossy().contains(',') {
                return Err("Invalid checkpoint directory".into());
            }
            cmd.args([
                "--mount",
                &format!("type=bind,src={},dst=/checkpoints", dir.display()),
            ]);
            storage = Some(dir);
        }
        cmd.arg("kalmar-rust:local");
        if name.starts_with("cpu-") || native {
            std::fs::create_dir(format!(".kalmar/{name}")).map_err(|e| e.to_string())?;
            cmd = Command::new("bash");
            cmd.args(["notebook/cpu.sh", &name]);
            cmd.env_remove("KALMAR_STORAGE_DIR");
            if let Some(dir) = storage {
                cmd.env("KALMAR_STORAGE_DIR", dir);
            }
            if native {
                cmd.arg("cuda").args(libs);
            }
        }
        let mut child = cmd
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .map_err(|e| e.to_string())?;
        let input = child.stdin.take().unwrap();
        let mut reader = child.stdout.take().unwrap();
        let (tx, rx) = mpsc::sync_channel(32);
        std::thread::spawn(move || {
            let mut bytes = [0u8; 8192];
            while let Ok(n) = reader.read(&mut bytes) {
                if n == 0 || tx.send(bytes[..n].to_vec()).is_err() {
                    break;
                }
            }
        });
        let mut k = Self {
            device: DeviceUse::default(),
            tracked: true,
            uploads: Default::default(),
            stop,
            name,
            child,
            input,
            rx,
        };
        k.read_prompt()?;
        for line in [
            ":dep kalmar-notebook = { path = \"/opt/kalmar/crates/kalmar-notebook\" }",
            "use kalmar_notebook::*;",
            "let _ = Tensor::ones(vec![1]);",
        ] {
            let (ok, msg) = k.line(line)?;
            if !ok {
                return Err(msg);
            }
        }
        if gpu {
            let (ok, report) = k.line(r#"gpu("gemm", 8)?;"#)?;
            if !ok || !report.contains("cuBLAS SGEMM") {
                return Err(format!("CUDA validation failed: {report}"));
            }
            // Images built before device reports existed cannot confirm placement.
            k.tracked = k.device.operations > 0;
        }
        let engine = if gpu { "Cuda(0)" } else { "Cpu" };
        for line in [
            format!("fn active_device() -> execution::Engine {{ execution::Engine::{engine} }}"),
            "fn device_matmul(a: &Tensor, b: &Tensor, precision: execution::Precision) -> Result<Tensor, Box<dyn std::error::Error>> { Ok(active_device().matmul(a,b,precision)?) }".into(),
            "fn device_attention(q: &Tensor, k: &Tensor, v: &Tensor, heads: usize) -> Result<Tensor, Box<dyn std::error::Error>> { Ok(active_device().flash(q,k,v,heads)?) }".into(),
        ] {
            let (ok, msg) = k.line(&line)?;
            if !ok { return Err(msg); }
        }
        Ok(k)
    }
    fn read_prompt(&mut self) -> Result<(bool, String), String> {
        let start = Instant::now();
        let mut bytes = Vec::new();
        loop {
            let timeout = Duration::from_secs(120).saturating_sub(start.elapsed());
            if self.stop.load(Ordering::Relaxed) || timeout.is_zero() {
                return Err("Kernel interrompido ou tempo esgotado".into());
            }
            let buf = match self
                .rx
                .recv_timeout(timeout.min(Duration::from_millis(100)))
            {
                Ok(b) => b,
                Err(mpsc::RecvTimeoutError::Timeout) => continue,
                Err(_) => {
                    return Err(format!(
                        "Kernel finalizado. {}",
                        String::from_utf8_lossy(&bytes)
                    ))
                }
            };
            bytes.extend(buf);
            if bytes.len() > 1_500_000 {
                return Err("Limite de saída excedido".into());
            }
            if bytes.ends_with(b"\x1b[33m>> \x1b[0m") {
                let (text, used) = device_use(&String::from_utf8_lossy(&bytes));
                self.device = used;
                let ok = !text.contains('\u{92}');
                let mut out = String::new();
                let mut esc = false;
                for c in text.chars() {
                    if c == '\x1b' {
                        esc = true;
                    }
                    if esc {
                        if c == 'm' {
                            esc = false;
                        }
                        continue;
                    }
                    if c == '\n' || c == '\t' || !c.is_control() {
                        out.push(c);
                    }
                }
                return Ok((ok, out.trim_end_matches(">> ").trim_end().to_owned()));
            }
        }
    }
    fn line(&mut self, s: &str) -> Result<(bool, String), String> {
        writeln!(self.input, "{s}").map_err(|e| e.to_string())?;
        self.read_prompt()
    }
    /// None when this kernel cannot report which device ran an operation.
    pub fn device_use(&self) -> Option<&DeviceUse> {
        self.tracked.then_some(&self.device)
    }
    pub fn variables(&mut self) -> Result<(bool, String), String> {
        self.line(":vars")
    }
    pub fn eval(&mut self, source: &str) -> Result<(bool, String), String> {
        self.device = DeviceUse::default();
        match single_line(source) {
            Ok(s) if s.trim().is_empty() => Ok((true, String::new())),
            Ok(s) => self.line(&s),
            Err(e) => Ok((false, e)),
        }
    }
    pub fn files(&self) -> &std::collections::BTreeMap<String, usize> {
        &self.uploads
    }

    pub fn read_file(&self, name: &str) -> Result<Vec<u8>, String> {
        let size = *self.uploads.get(name).ok_or("Arquivo desconhecido")?;
        if self.gpu_container().is_none() {
            return std::fs::read(format!(".kalmar/{}/{name}", self.name))
                .map_err(|e| e.to_string());
        }
        // Bound reads even if a cell modified the uploaded file in the container.
        let out = Command::new("timeout")
            .args([
                "15s",
                "docker",
                "exec",
                &self.name,
                "head",
                "-c",
                &(size + 1).to_string(),
                &format!("/tmp/{name}"),
            ])
            .output()
            .map_err(|e| e.to_string())?;
        if !out.status.success() || out.stdout.len() != size {
            return Err("O arquivo foi removido ou alterado no kernel".into());
        }
        Ok(out.stdout)
    }
    pub fn delete_file(&mut self, name: &str) -> Result<(), String> {
        if !self.uploads.contains_key(name) {
            return Err("Arquivo desconhecido".into());
        }
        if self.gpu_container().is_none() {
            std::fs::remove_file(format!(".kalmar/{}/{name}", self.name))
                .map_err(|e| e.to_string())?;
        } else if !Command::new("docker")
            .args(["exec", &self.name, "rm", "--", &format!("/tmp/{name}")])
            .status()
            .map_err(|e| e.to_string())?
            .success()
        {
            return Err("Falha ao remover arquivo".into());
        }
        self.uploads.remove(name);
        Ok(())
    }
    pub fn upload(&mut self, name: &str, bytes: &[u8]) -> Result<(), String> {
        self.write_file(name, bytes)?;
        self.uploads.insert(name.into(), bytes.len());
        Ok(())
    }
    fn write_file(&self, name: &str, bytes: &[u8]) -> Result<(), String> {
        if !(name.ends_with(".csv") || name.ends_with(".parquet"))
            || name.len() > 100
            || !name
                .bytes()
                .all(|x| x.is_ascii_alphanumeric() || b"-_.".contains(&x))
        {
            return Err("Nome de arquivo inválido".into());
        }
        if self.gpu_container().is_none() {
            return std::fs::write(format!(".kalmar/{}/{name}", self.name), bytes)
                .map_err(|e| e.to_string());
        }
        let mut proc = Command::new("docker")
            .args([
                "exec",
                "-i",
                &self.name,
                "sh",
                "-c",
                "cat > \"$1\"",
                "upload",
                &format!("/tmp/{name}"),
            ])
            .stdin(Stdio::piped())
            .spawn()
            .map_err(|e| e.to_string())?;
        let result = proc.stdin.take().unwrap().write_all(bytes);
        let status = proc.wait().map_err(|e| e.to_string())?;
        result.map_err(|e| e.to_string())?;
        if status.success() {
            Ok(())
        } else {
            Err("Falha ao carregar dados".into())
        }
    }
}
#[test]
fn separate_device_reports() {
    let (out, used) = device_use(
        "a\n\x1edevice\tlocal\tfp16\tRTX 3080\x1f\nb\n\x1edevice\tlocal\tadam\tRTX 3080\x1f\r\n@table {}",
    );
    assert_eq!(out, "a\nb\n@table {}");
    assert_eq!((used.operations, used.remote), (2, false));
    assert_eq!(used.names, ["RTX 3080"]);
    let (_, remote) = device_use("\x1edevice\tssh\tflash\t\x1f\n");
    assert!(remote.remote && remote.names.is_empty());
    // Ordinary output, including an unfinished report, is never dropped.
    for text in ["device\tlocal", "x\x1edevice\tlocal"] {
        assert_eq!(device_use(text), (text.into(), DeviceUse::default()));
    }
}
#[test]
fn lines() {
    assert_eq!(
        single_line("let a=\"//\";// test\n a").unwrap().trim(),
        "let a=\"//\";  a"
    );
    assert!(single_line("//x\n:foo").is_err());
}
