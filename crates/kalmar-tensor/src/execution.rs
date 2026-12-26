//! Explicit placement. FP16 and BF16 use FP32 sums. INT8 uses exact i32 sums.
use super::*;
use half::{bf16, f16};
use std::{
    io::Write,
    process::{Command, Stdio},
};
pub(crate) fn error(reason: impl ToString) -> KalmarError {
    KalmarError::InvalidParameter {
        name: "execution",
        reason: reason.to_string(),
    }
}

#[derive(Debug, Clone, Copy)]
pub enum Precision {
    F32,
    F16,
    BF16,
    Int8,
}
#[derive(Debug)]
pub enum Packed {
    F32(Vec<f32>),
    F16(Vec<f16>),
    BF16(Vec<bf16>),
    Int8 { values: Vec<i8>, scale: f32 },
}
impl Packed {
    pub fn unpack(&self) -> Vec<f32> {
        match self {
            Self::F32(v) => v.clone(),
            Self::F16(v) => v.iter().map(|x| x.to_f32()).collect(),
            Self::BF16(v) => v.iter().map(|x| x.to_f32()).collect(),
            Self::Int8 { values, scale } => values.iter().map(|&x| x as f32 * scale).collect(),
        }
    }
}
impl Tensor {
    pub fn pack(&self, p: Precision) -> Result<Packed> {
        let x: Vec<_> = self.data.iter().map(|&v| v as f32).collect();
        if x.iter().any(|v| !v.is_finite()) {
            return Err(error("non-finite FP32 input"));
        }
        Ok(match p {
            Precision::F32 => Packed::F32(x),
            Precision::F16 => Packed::F16(x.into_iter().map(f16::from_f32).collect()),
            Precision::BF16 => Packed::BF16(x.into_iter().map(bf16::from_f32).collect()),
            Precision::Int8 => {
                let peak = x.iter().fold(0f32, |m, v| m.max(v.abs()));
                let scale = if peak == 0. {
                    1.
                } else {
                    (peak / 127.).max(f32::from_bits(1))
                };
                Packed::Int8 {
                    values: x
                        .iter()
                        .map(|v| (v / scale).round_ties_even().clamp(-127., 127.) as i8)
                        .collect(),
                    scale,
                }
            }
        })
    }
}
#[derive(Clone, Debug)]
pub enum Engine {
    Cpu,
    Simd,
    Cuda(usize),
    Ssh(String),
    SshCuda(String, usize),
    Wgpu(usize),
}
fn operands(x: &Tensor, p: Precision) -> Result<Vec<f32>> {
    let v = x.pack(p)?.unpack();
    if v.iter().any(|x| !x.is_finite()) {
        return Err(error("precision overflow"));
    }
    Ok(v)
}
const REMOTE_CUDA: &str = "./.local/lib/kalmar/v02/compute";

/// Tell a Rustbook kernel that a CUDA worker finished an operation. The device
/// name comes from the worker itself, so a cell is never labelled GPU by intent.
/// Silent unless the kernel sets KALMAR_DEVICE_EVENTS=1.
pub fn device_event(place: &str, op: &str, diagnostic: &[u8]) {
    if std::env::var("KALMAR_DEVICE_EVENTS").as_deref() != Ok("1") {
        return;
    }
    let text = String::from_utf8_lossy(diagnostic);
    let name = text
        .lines()
        .find_map(|l| l.strip_prefix("GPU ")?.split_once(" · "))
        .map_or("", |(_, name)| name.trim());
    println!("\x1edevice\t{place}\t{op}\t{name}\x1f");
}

pub(crate) fn invoke(
    mut cmd: Command,
    op: &str,
    id: usize,
    dims: [usize; 3],
    count: usize,
    write: impl FnOnce(&mut dyn Write) -> std::io::Result<()>,
) -> Result<Vec<u8>> {
    let place = if cmd.get_program() == cuda().get_program() {
        Some("local")
    } else {
        cmd.get_args().any(|a| a == REMOTE_CUDA).then_some("ssh")
    };
    let mut child = cmd
        .arg(op)
        .arg(id.to_string())
        .args(dims.map(|d| d.to_string()))
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(error)?;
    let mut input = std::io::BufWriter::new(child.stdin.take().unwrap());
    let sent = write(&mut input).and_then(|_| input.flush());
    drop(input);
    let out = child.wait_with_output().map_err(error)?;
    if !out.status.success() || out.stdout.len() != 4 * count {
        return Err(error(format!(
            "{op} worker failed: {}",
            String::from_utf8_lossy(&out.stderr)
        )));
    }
    sent.map_err(error)?;
    if let Some(place) = place {
        device_event(place, op, &out.stderr);
    }
    Ok(out.stdout)
}
fn worker(
    cmd: Command,
    op: &str,
    id: usize,
    dims: [usize; 3],
    parts: &[&[f32]],
    count: usize,
) -> Result<Vec<f32>> {
    let out = invoke(cmd, op, id, dims, count, |w| {
        for part in parts {
            for x in *part {
                w.write_all(&x.to_le_bytes())?
            }
        }
        Ok(())
    })?;
    Ok(out
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect())
}
fn portable() -> Command {
    Command::new(std::env::var_os("KALMAR_WGPU").unwrap_or_else(|| "kalmar-wgpu".into()))
}
pub(crate) fn cuda() -> Command {
    Command::new(
        std::env::var_os("KALMAR_COMPUTE").unwrap_or_else(|| "/opt/bin/kalmar-compute".into()),
    )
}
fn remote(host: &str, program: &str) -> Command {
    let mut cmd = Command::new("ssh");
    cmd.args([
        "-T",
        "-oBatchMode=yes",
        "-oConnectTimeout=10",
        "-oServerAliveInterval=15",
        "-oServerAliveCountMax=2",
        "--",
        host,
        program,
    ]);
    cmd
}
impl Engine {
    fn accelerator(&self) -> Option<(Command, usize)> {
        match self {
            Self::Cuda(id) => Some((cuda(), *id)),
            Self::SshCuda(host, id) => Some((remote(host, REMOTE_CUDA), *id)),
            _ => None,
        }
    }

    fn int8_product(&self, [m, k, n]: [usize; 3], a: &[i8], b: &[i8]) -> Result<Vec<i32>> {
        let (cmd, id) = match self {
            Self::Cpu | Self::Simd => {
                // With K <= 4096 the largest possible sum is 4096 * 127^2 < i32::MAX.
                let mut sums = vec![0i32; m * n];
                for (row, out) in a.chunks_exact(k).zip(sums.chunks_exact_mut(n)) {
                    for (&x, rhs) in row.iter().zip(b.chunks_exact(n)) {
                        for (s, &y) in out.iter_mut().zip(rhs) {
                            *s += i32::from(x) * i32::from(y)
                        }
                    }
                }
                return Ok(sums);
            }
            Self::Ssh(host) => (remote(host, "./kalmar-worker"), 0),
            Self::Wgpu(id) => (portable(), *id),
            _ => self.accelerator().unwrap(),
        };
        let bytes = invoke(cmd, "int8", id, [m, k, n], m * n, |w| {
            for xs in [a, b] {
                for part in xs.chunks(8192) {
                    w.write_all(&part.iter().map(|&v| v as u8).collect::<Vec<_>>())?;
                }
            }
            Ok(())
        })?;
        Ok(bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| i32::from_le_bytes(*b))
            .collect())
    }
    fn product(
        &self,
        p: Precision,
        [m, k, n]: [usize; 3],
        a: &[f32],
        b: &[f32],
    ) -> Result<Vec<f32>> {
        match self {
            Self::Cuda(_) | Self::SshCuda(..) => {
                let (cmd, id) = self.accelerator().unwrap();
                worker(
                    cmd,
                    match p {
                        Precision::F16 => "fp16",
                        Precision::BF16 => "bf16",
                        _ => "tensor",
                    },
                    id,
                    [m, k, n],
                    &[a, b],
                    m * n,
                )
            }
            Self::Wgpu(id) => worker(portable(), "tensor", *id, [m, k, n], &[a, b], m * n),
            Self::Ssh(host) => worker(
                remote(host, "./kalmar-worker"),
                "tensor",
                0,
                [m, k, n],
                &[a, b],
                m * n,
            ),
            Self::Cpu | Self::Simd => {
                let mut y = vec![0.; m * n];
                if matches!(self, Self::Cpu) {
                    for i in 0..m {
                        for p in 0..k {
                            for j in 0..n {
                                y[i * n + j] += a[i * k + p] * b[p * n + j];
                            }
                        }
                    }
                } else {
                    // SAFETY: validated dense, nonempty, row-major inputs, separate m*n output.
                    // matrixmultiply selects the available SIMD microkernel at runtime.
                    unsafe {
                        matrixmultiply::sgemm(
                            m,
                            k,
                            n,
                            1.,
                            a.as_ptr(),
                            k as isize,
                            1,
                            b.as_ptr(),
                            n as isize,
                            1,
                            0.,
                            y.as_mut_ptr(),
                            n as isize,
                            1,
                        )
                    }
                }
                Ok(y)
            }
        }
    }
    pub fn matmul(&self, a: &Tensor, b: &Tensor, p: Precision) -> Result<Tensor> {
        distributed(a, b, p, std::slice::from_ref(self))
    }
    pub fn flash(&self, q: &Tensor, k: &Tensor, v: &Tensor, heads: usize) -> Result<Tensor> {
        let (n, width, _) = super::transformer::dimensions(q, k, v, heads)?;
        if let Some((cmd, id)) = self.accelerator() {
            if n > 4096 || width > 4096 || width / heads > 32 {
                return Err(error("CUDA flash requires T,D <=4096, head width <=32"));
            }
            let result = worker(
                cmd,
                "flash",
                id,
                [n, width, heads],
                &[
                    &operands(q, Precision::F32)?,
                    &operands(k, Precision::F32)?,
                    &operands(v, Precision::F32)?,
                ],
                n * width,
            )?;
            Tensor::from_vec(q.shape.clone(), result.into_iter().map(f64::from).collect())
        } else if matches!(self, Self::Cpu) {
            super::transformer::flash(q, k, v, heads)
        } else {
            Err(error("flash requires Cpu or Cuda"))
        }
    }
}
/// Row sharding, replicated RHS, ordered gather. Never return a partial product.
pub fn distributed(a: &Tensor, b: &Tensor, p: Precision, engines: &[Engine]) -> Result<Tensor> {
    let ([m, k], [r, n]) = (a.shape(), b.shape()) else {
        return Err(error("expected matrices"));
    };
    let (m, k, n) = (*m, *k, *n);
    if k != *r
        || [m, k, n].iter().any(|d| !(1..=4096).contains(d))
        || engines.is_empty()
        || engines.len() > m.min(64)
    {
        return Err(error("invalid matrix or worker count"));
    }
    // Quantize both matrices once, before sharding. Every worker sees the same scales.
    let data = if matches!(p, Precision::Int8) {
        let Packed::Int8 {
            values: x,
            scale: sx,
        } = a.pack(p)?
        else {
            unreachable!()
        };
        let Packed::Int8 {
            values: y,
            scale: sy,
        } = b.pack(p)?
        else {
            unreachable!()
        };
        let scale = f64::from(sx) * f64::from(sy);
        shards(m, engines, |e, start, end| {
            let sums = e.int8_product([end - start, k, n], &x[start * k..end * k], &y)?;
            Ok(sums.into_iter().map(|s| f64::from(s) * scale).collect())
        })?
    } else {
        let (x, y) = (operands(a, p)?, operands(b, p)?);
        shards(m, engines, |e, start, end| {
            let values = e.product(p, [end - start, k, n], &x[start * k..end * k], &y)?;
            Ok(values.into_iter().map(f64::from).collect())
        })?
    };
    Tensor::from_vec(vec![m, n], data)
}

fn shards(
    m: usize,
    engines: &[Engine],
    run: impl Fn(&Engine, usize, usize) -> Result<Vec<f64>> + Sync,
) -> Result<Vec<f64>> {
    let count = engines.len();
    std::thread::scope(|scope| {
        let run = &run;
        let jobs: Vec<_> = engines
            .iter()
            .enumerate()
            .map(|(i, e)| scope.spawn(move || run(e, i * m / count, (i + 1) * m / count)))
            .collect();
        let mut values = Vec::new();
        for job in jobs {
            values.extend(job.join().map_err(|_| error("worker failed"))??);
        }
        Ok(values)
    })
}

impl Engine {
    pub(crate) fn adam_update(
        &self,
        w: &Tensor,
        g: &Tensor,
        m: &[f64],
        v: &[f64],
        h: [f32; 7],
    ) -> Result<Vec<f32>> {
        let (cmd, id) = self
            .accelerator()
            .ok_or_else(|| error("Adam requires CUDA"))?;
        let [rows, cols] = *w.shape() else {
            return Err(error("expected matrix"));
        };
        let len = w.numel();
        if !(1..=4096).contains(&rows)
            || !(1..=4096).contains(&cols)
            || g.shape() != w.shape()
            || m.len() != len
            || v.len() != len
            || !h.iter().all(|x| x.is_finite())
            || h[0] >= 1.
            || h[1] >= 1.
            || h[5] <= 0.
        {
            return Err(error("invalid FP32 Adam input"));
        }
        let data: Vec<_> = w
            .data()
            .iter()
            .chain(g.data())
            .chain(m)
            .chain(v)
            .map(|&x| x as f32)
            .collect();
        if data.iter().any(|x| !x.is_finite()) {
            return Err(error("Adam FP32 overflow"));
        }
        let out = worker(cmd, "adam", id, [rows, cols, 1], &[&data, &h], 3 * len)?;
        if out.iter().any(|x| !x.is_finite()) {
            return Err(error("nonfinite CUDA Adam result"));
        }
        Ok(out)
    }
}
