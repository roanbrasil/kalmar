//! Controlled training. GEMMs run on the requested engines. AdamW and
//! orchestration live on the coordinator. NCCL ranks sum weighted gradients.
use super::{Optimizer, Result, Tensor, TrainingState};
use crate::execution::{error, Engine, Precision};
use std::{
    io::{Read, Write},
    process::{Command, Stdio},
};

pub enum Target {
    Local(Engine),
    /// SSH alias and NCCL socket interface per node, one GPU per host.
    Nccl(Vec<(String, String)>),
}

#[derive(Clone, Copy)]
pub enum Schedule {
    Constant(f64),
    Step {
        initial: f64,
        every: usize,
        factor: f64,
    },
    Cosine {
        initial: f64,
        minimum: f64,
        duration: usize,
    },
}
impl Schedule {
    fn rate(self, epoch: usize) -> Result<f64> {
        let lr = match self {
            Self::Constant(lr) => lr,
            Self::Step {
                initial,
                every,
                factor,
            } if every > 0 && factor > 0. && factor <= 1. => {
                initial * factor.powf((epoch / every) as f64)
            }
            Self::Cosine {
                initial,
                minimum,
                duration,
            } if duration > 0 && minimum > 0. && minimum <= initial => {
                minimum
                    + (initial - minimum)
                        * 0.5
                        * (1.
                            + (std::f64::consts::PI * epoch.min(duration) as f64 / duration as f64)
                                .cos())
            }
            _ => return Err(error("invalid schedule")),
        };
        if lr.is_finite() && lr > 0. {
            Ok(lr)
        } else {
            Err(error("invalid rate"))
        }
    }
}
pub struct Options {
    pub epochs: usize,
    pub batch: usize,
    pub accumulate: usize,
    pub clip_norm: Option<f64>,
    pub schedule: Schedule,
    pub precision: Precision,
    pub initial_scale: f64,
    pub growth_interval: usize,
    /// Patience in epochs and minimum absolute improvement in training MSE.
    pub early_stop: Option<(usize, f64)>,
}
impl Default for Options {
    fn default() -> Self {
        Self {
            epochs: 1,
            batch: 32,
            accumulate: 1,
            clip_norm: None,
            schedule: Schedule::Constant(0.001),
            precision: Precision::F32,
            initial_scale: 1.,
            growth_interval: 0,
            early_stop: None,
        }
    }
}
#[derive(Debug)]
pub struct Report {
    pub rates: Vec<f64>,
    pub scale: f64,
    pub retries: usize,
    pub clipped: usize,
    pub stopped: bool,
}

fn sum_ranks(nodes: &[(String, String)], parts: Vec<Vec<f64>>) -> Result<Vec<f64>> {
    let count = parts[0].len();
    if count > 16777216 {
        return Err(error("NCCL gradient too large"));
    }
    let mut id = [0; 128];
    let mut ranks = Vec::new();
    for (rank, ((host, interface), part)) in nodes.iter().zip(parts).enumerate() {
        let mut child=Command::new("ssh").args(["-T","-oBatchMode=yes","-oConnectTimeout=8","-oServerAliveInterval=10","-oServerAliveCountMax=2","--",host])
            .arg(format!("NCCL_SOCKET_IFNAME={interface} NCCL_IB_DISABLE=1 timeout 45 ~/.local/lib/kalmar/nccl-v1/rank {rank} {} {count}",nodes.len()))
            .stdin(Stdio::piped()).stdout(Stdio::piped()).spawn().map_err(error)?;
        let mut input = std::io::BufWriter::new(child.stdin.take().unwrap());
        if rank == 0 {
            child
                .stdout
                .as_mut()
                .unwrap()
                .read_exact(&mut id)
                .map_err(error)?;
        } else {
            input.write_all(&id).map_err(error)?;
        }
        for v in part {
            input.write_all(&(v as f32).to_le_bytes()).map_err(error)?;
        }
        input.flush().map_err(error)?;
        drop(input);
        ranks.push(child);
    }
    let mut result = None;
    for child in ranks {
        let out = child.wait_with_output().map_err(error)?;
        if !out.status.success()
            || out.stdout.len() != count * 4
            || result.as_ref().is_some_and(|v| v != &out.stdout)
        {
            return Err(error("NCCL ranks failed or disagreed"));
        }
        result = Some(out.stdout);
    }
    Ok(result
        .unwrap()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b) as f64)
        .collect())
}

impl TrainingState {
    /// Fit a dense model transactionally. Each accumulation group commits one
    /// optimizer step, including short final groups and uneven data shards.
    pub fn fit_dense(
        &mut self,
        target: &Target,
        x: &Tensor,
        y: &Tensor,
        o: &Options,
    ) -> Result<Report> {
        let [rows, cols] = *x.shape() else {
            return Err(error("expected matrices"));
        };
        if rows == 0
            || cols == 0
            || y.shape().len() != 2
            || y.shape()[0] != rows
            || y.numel() == 0
            || self.params.is_empty()
            || o.batch == 0
            || o.accumulate == 0
            || o.epochs == 0
            || matches!(o.precision, Precision::Int8)
            || !o.initial_scale.is_finite()
            || !(1.0..=16777216.).contains(&o.initial_scale)
            || o.clip_norm.is_some_and(|v| !v.is_finite() || v <= 0.)
            || o.early_stop
                .is_some_and(|(p, d)| p == 0 || !d.is_finite() || d < 0.)
        {
            return Err(error("invalid fit configuration"));
        }
        self.validate()?;
        let devices = match target {
            Target::Local(e) => vec![e.clone()],
            Target::Nccl(nodes) => {
                let valid = |s: &str| {
                    !s.is_empty()
                        && !s.starts_with('-')
                        && s.bytes()
                            .all(|b| b.is_ascii_alphanumeric() || b"._-".contains(&b))
                };
                if !(2..=64).contains(&nodes.len())
                    || nodes.iter().enumerate().any(|(i, (h, n))| {
                        !valid(h) || !valid(n) || nodes[..i].iter().any(|(prior, _)| prior == h)
                    })
                {
                    return Err(error(
                        "expected distinct SSH aliases and network interfaces",
                    ));
                }
                nodes
                    .iter()
                    .map(|(h, _)| Engine::SshCuda(h.clone(), 0))
                    .collect()
            }
        };
        let mut next = self.clone();
        let mut report = Report {
            rates: vec![],
            scale: o.initial_scale,
            retries: 0,
            clipped: 0,
            stopped: false,
        };
        let (mut best, mut stale, mut good) = (f64::INFINITY, 0, 0);
        let group = o.batch.saturating_mul(o.accumulate).min(rows);
        for _ in 0..o.epochs {
            let lr = o.schedule.rate(next.epochs())?;
            let mut loss = 0.;
            for begin in (0..rows).step_by(group) {
                let end = (begin + group).min(rows);
                let mut merged = loop {
                    let mut parts = vec![vec![0.; next.params.numel() + 1]; devices.len()];
                    let mut overflow = false;
                    for start in (begin..end).step_by(o.batch) {
                        let size = (end - start).min(o.batch);
                        let shard = |rank: usize| -> Result<Option<Vec<f64>>> {
                            let lo = start + rank * size / devices.len();
                            let hi = start + (rank + 1) * size / devices.len();
                            if lo == hi {
                                return Ok(Some(vec![]));
                            }
                            let slice = |t: &Tensor| {
                                let width = t.shape()[1];
                                Tensor::from_vec(
                                    vec![hi - lo, width],
                                    t.data()[lo * width..hi * width].to_vec(),
                                )
                            };
                            let Some((mse, grads)) = next.dense_gradients(
                                &devices[rank],
                                &slice(x)?,
                                &slice(y)?,
                                o.precision,
                                report.scale,
                            )?
                            else {
                                return Ok(None);
                            };
                            let weight = (hi - lo) as f64 / (end - begin) as f64;
                            Ok(Some(
                                std::iter::once(mse * weight)
                                    .chain(
                                        grads
                                            .iter()
                                            .rev()
                                            .flat_map(|g| g.data())
                                            .map(|v| v / report.scale * weight),
                                    )
                                    .collect(),
                            ))
                        };
                        let results = std::thread::scope(|s| {
                            let jobs = (0..devices.len())
                                .map(|i| s.spawn(move || shard(i)))
                                .collect::<Vec<_>>();
                            jobs.into_iter()
                                .map(|job| job.join().map_err(|_| error("rank failed"))?)
                                .collect::<Result<Vec<_>>>()
                        })?;
                        for (part, result) in parts.iter_mut().zip(results) {
                            let Some(values) = result else {
                                overflow = true;
                                break;
                            };
                            for (dst, v) in part.iter_mut().zip(values) {
                                *dst += v;
                            }
                        }
                        if overflow {
                            break;
                        }
                    }
                    if !overflow {
                        break match target {
                            Target::Local(_) => parts.pop().unwrap(),
                            Target::Nccl(nodes) => sum_ranks(nodes, parts)?,
                        };
                    }
                    if report.scale <= 1. {
                        return Err(error("gradient overflow at unit scale"));
                    }
                    report.scale = (report.scale * 0.5).max(1.);
                    report.retries += 1;
                    good = 0;
                };
                loss += merged[0] * (end - begin) as f64 / rows as f64;
                let grad = &mut merged[1..];
                let norm = grad.iter().fold(0f64, |s, &v| s.hypot(v));
                if !norm.is_finite() {
                    return Err(error("nonfinite global gradient"));
                }
                if let Some(limit) = o.clip_norm.filter(|&v| v < norm) {
                    for g in grad.iter_mut() {
                        *g *= limit / norm;
                    }
                    report.clipped += 1;
                }
                let Optimizer::Adam(a) = &mut next.optimizer else {
                    unreachable!()
                };
                a.lr = lr;
                a.t += 1;
                let mut offset = 0;
                for t in &mut next.params.tensors {
                    let end = offset + t.numel();
                    a.update(offset, &mut t.data, &grad[offset..end]);
                    offset = end;
                }
                good += 1;
                if good == o.growth_interval {
                    report.scale = (report.scale * 2.).min(16777216.);
                    good = 0;
                }
            }
            next.finish_epoch(loss)?;
            next.validate()?;
            report.rates.push(lr);
            if let Some((patience, delta)) = o.early_stop {
                if best - loss > delta {
                    best = loss;
                    stale = 0;
                } else {
                    stale += 1;
                }
                if stale >= patience {
                    report.stopped = true;
                    break;
                }
            }
        }
        *self = next;
        Ok(report)
    }
}
