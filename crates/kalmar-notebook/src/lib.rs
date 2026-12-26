//! Local notebook helpers for Evcxr. Data never leaves the session container.
mod parser;
pub use kalmar_core::{Estimator, Matrix, Predictor};
pub use kalmar_metrics::{mae, mse, r2_score};
pub use kalmar_ml::{FittedLinearRegression, LinearRegression};
pub use kalmar_stats::{mean, std_dev};
pub use kalmar_track::Tracker;
pub use kalmar_viz::scatter;
pub use parser::*;
use std::io;
use std::process::Command;

fn output(out: std::process::Output) -> io::Result<String> {
    if !out.status.success() {
        return Err(io::Error::other(
            String::from_utf8_lossy(&out.stderr).to_string(),
        ));
    }
    String::from_utf8(out.stdout).map_err(io::Error::other)
}

fn frame(path: &str, mode: &str, column: &str) -> io::Result<String> {
    output(
        Command::new("/opt/bin/kalmar-data")
            .args([path, mode, column])
            .output()?,
    )
}

/// Show a sortable and searchable preview of up to 500 rows.
pub fn table(path: &str) -> io::Result<()> {
    println!("@table {}", frame(path, "table", "")?.trim());
    Ok(())
}

/// Load a finite numeric column. Reject missing values to preserve row alignment.
pub fn column(path: &str, name: &str) -> io::Result<Vec<f64>> {
    frame(path, "column", name)?
        .lines()
        .map(|v| v.parse().map_err(io::Error::other))
        .collect()
}

pub fn describe(path: &str) -> io::Result<String> {
    frame(path, "describe", "")
}

/// Display a Kalmar chart in a frontend supporting Vega-Lite.
pub fn chart(spec: &str) {
    println!("@chart {spec}");
}

pub use kalmar_tensor::{autograd, backend, execution, nn, npy, seq2seq, transformer, Tensor};

pub fn gpu(op: &str, n: usize) -> io::Result<()> {
    let out = Command::new("/opt/bin/kalmar-compute")
        .args([op, &n.to_string()])
        .output()?;
    let diagnostic = out.stderr.clone();
    print!("{}", output(out)?);
    execution::device_event("local", op, &diagnostic);
    Ok(())
}

pub fn compensated(x: &[f64]) -> f64 {
    let (mut s, mut c) = (0f64, 0f64);
    for &v in x {
        let t = s + v;
        c += if s.abs() >= v.abs() {
            (s - t) + v
        } else {
            (v - t) + s
        };
        s = t;
    }
    s + c
}

pub fn ieee(x: f32) -> String {
    let b = x.to_bits();
    format!(
        "{} {:08b} {:023b} {:?} ties-even={}",
        b >> 31,
        (b >> 23) & 255,
        b & 0x7fffff,
        x.classify(),
        x.round_ties_even()
    )
}

/// Causal decoding, one projected token at a time. Running softmax per head.
#[derive(Default)]
pub struct KvCache {
    keys: Vec<Vec<f64>>,
    values: Vec<Vec<f64>>,
}
impl KvCache {
    pub fn step(
        &mut self,
        q: &[f64],
        k: &[f64],
        v: &[f64],
        heads: usize,
        tile: usize,
    ) -> io::Result<Vec<f64>> {
        let n = q.len();
        if heads == 0
            || tile == 0
            || n == 0
            || !n.is_multiple_of(heads)
            || k.len() != n
            || v.len() != n
            || self.keys.first().is_some_and(|x| x.len() != n)
            || q.iter().chain(k).chain(v).any(|x| !x.is_finite())
        {
            return Err(io::Error::other("invalid attention shape or input"));
        }
        let d = n / heads;
        self.keys.push(k.to_vec());
        self.values.push(v.to_vec());
        let mut out = vec![0.; n];
        for h in 0..heads {
            let range = h * d..(h + 1) * d;
            let (mut max, mut sum) = (f64::NEG_INFINITY, 0.);
            for (ks, vs) in self.keys.chunks(tile).zip(self.values.chunks(tile)) {
                let scores = ks
                    .iter()
                    .map(|key| {
                        range.clone().map(|i| q[i] * key[i]).sum::<f64>() / (d as f64).sqrt()
                    })
                    .collect::<Vec<_>>();
                let new = scores.iter().copied().fold(max, f64::max);
                let scale = (max - new).exp();
                sum *= scale;
                for i in range.clone() {
                    out[i] *= scale;
                }
                for (s, val) in scores.iter().zip(vs) {
                    let w = (s - new).exp();
                    sum += w;
                    for i in range.clone() {
                        out[i] += w * val[i];
                    }
                }
                max = new;
            }
            for i in range {
                out[i] /= sum;
            }
        }
        Ok(out)
    }
}
#[test]
fn attention() {
    let mut c = KvCache::default();
    let q = [1., 0.];
    let a = [1., 2.];
    let b = [3., 4.];
    assert_eq!(c.step(&q, &q, &a, 2, 1).unwrap(), a);
    let y = c.step(&q, &[0., 0.], &b, 2, 1).unwrap();
    assert!((y[0] - (1f64.exp() + 3.) / (1f64.exp() + 1.)).abs() < 1e-12);
    assert_eq!(y[1], 3.);
    assert_eq!(compensated(&[1e16, 1., -1e16]), 1.);
}
pub fn simd_sum(x: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx") {
        use std::arch::x86_64::*;
        // SAFETY: feature checked, each unaligned load has eight elements.
        unsafe {
            let mut a = _mm256_setzero_ps();
            let (chunks, tail) = x.as_chunks::<8>();
            for chunk in chunks {
                a = _mm256_add_ps(a, _mm256_loadu_ps(chunk.as_ptr()));
            }
            let mut lanes = [0f32; 8];
            _mm256_storeu_ps(lanes.as_mut_ptr(), a);
            return lanes.iter().chain(tail).sum();
        }
    }
    x.iter().sum()
}
