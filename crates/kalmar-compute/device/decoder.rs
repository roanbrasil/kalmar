//! Tiny causal decoder shared by the CPU reference and the Rust CUDA worker.
//! A lane differentiates one scalar parameter using forward-mode AD.
#![cfg_attr(target_arch = "nvptx64", no_std)]
#![cfg_attr(
    target_arch = "nvptx64",
    feature(abi_ptx, stdarch_nvptx, asm_experimental_arch)
)]
#[cfg(target_arch = "nvptx64")]
use core::arch::{asm, nvptx::*};
use core::ops::{Add, Mul};

#[derive(Clone, Copy, Default)]
struct Dual(f32, f32);
impl Add for Dual {
    type Output = Self;
    fn add(self, b: Self) -> Self {
        Self(self.0 + b.0, self.1 + b.1)
    }
}
impl Mul for Dual {
    type Output = Self;
    fn mul(self, b: Self) -> Self {
        Self(self.0 * b.0, self.0 * b.1 + self.1 * b.0)
    }
}
fn exp(x: Dual) -> Dual {
    #[cfg(target_arch = "nvptx64")]
    let y = unsafe {
        let v: f32;
        asm!("ex2.approx.f32 {0}, {1};",out(reg32)v,in(reg32)(x.0*core::f32::consts::LOG2_E));
        v
    };
    #[cfg(not(target_arch = "nvptx64"))]
    let y = x.0.exp();
    Dual(y, y * x.1)
}
fn log(x: Dual) -> Dual {
    #[cfg(target_arch = "nvptx64")]
    let y = unsafe {
        let v: f32;
        asm!("lg2.approx.f32 {0}, {1};",out(reg32)v,in(reg32)x.0);
        v * core::f32::consts::LN_2
    };
    #[cfg(not(target_arch = "nvptx64"))]
    let y = x.0.ln();
    Dual(y, x.1 / x.0)
}
type Row = [Dual; 4];
const ZERO: Dual = Dual(0., 0.);
fn project(x: Row, w: &[Dual; 96], layer: usize) -> Row {
    let mut y = [ZERO; 4];
    for i in 0..4 {
        for j in 0..4 {
            y[j] = y[j] + x[i] * w[layer * 16 + i * 4 + j];
        }
    }
    y
}
fn plus(mut a: Row, b: Row) -> Row {
    for i in 0..4 {
        a[i] = a[i] + b[i];
    }
    a
}
fn softmax(mut x: Row, len: usize) -> Row {
    let mut peak = x[0].0;
    for v in x.iter().take(len) {
        if v.0 > peak {
            peak = v.0;
        }
    }
    let mut sum = ZERO;
    for v in x.iter_mut().take(len) {
        *v = exp(*v + Dual(-peak, 0.));
        sum = sum + *v;
    }
    let inv = Dual(1. / sum.0, -sum.1 / (sum.0 * sum.0));
    for z in &mut x {
        *z = *z * inv;
    }
    x
}
pub const PARAMS: usize = 96;
pub fn initial() -> [f32; PARAMS] {
    core::array::from_fn(|i| (((i * 37 + 13) % 101) as f32 - 50.) * 0.006)
}
// Fixed one-hot token inputs, positional offsets, Q/K/V, residual MLP and LM head.
fn loss(weights: &[f32; PARAMS], lane: usize, rank: usize) -> Dual {
    let mut w = [ZERO; 96];
    for i in 0..96 {
        w[i] = Dual(weights[i], if lane == i { 1. } else { 0. });
    }
    let mut keys = [[ZERO; 4]; 4];
    let mut values = keys;
    let mut total = ZERO;
    for t in 0..4 {
        let mut x = [ZERO; 4];
        x[(rank + t) & 3] = Dual(1., 0.);
        x[t].0 += 0.05;
        let q = project(x, &w, 0);
        keys[t] = project(x, &w, 1);
        values[t] = project(x, &w, 2);
        let mut scores = [ZERO; 4];
        for j in 0..4 {
            for d in 0..4 {
                scores[j] = scores[j] + q[d] * keys[j][d] * Dual(0.5, 0.);
            }
        }
        let att = softmax(scores, t + 1);
        let mut z = x;
        for j in 0..4 {
            if j <= t {
                for d in 0..4 {
                    z[d] = z[d] + att[j] * values[j][d];
                }
            }
        }
        let mut hidden = project(z, &w, 3);
        for v in &mut hidden {
            if v.0 < 0. {
                *v = ZERO;
            }
        }
        let residual = plus(z, project(hidden, &w, 4));
        let probs = softmax(project(residual, &w, 5), 4);
        total = total + log(probs[(rank + t + 1) & 3]) * Dual(-0.25, 0.);
    }
    total
}
#[cfg(not(target_arch = "nvptx64"))]
pub fn reference(nodes: usize, steps: usize) -> (Vec<f32>, [f32; 96]) {
    let mut weights = initial();
    let mut losses = Vec::new();
    for _ in 0..steps {
        let mut grad = [0.; 96];
        let mut value = 0.;
        for rank in 0..nodes {
            for (i, g) in grad.iter_mut().enumerate() {
                let l = loss(&weights, i, rank);
                *g += l.1;
                if i == 0 {
                    value += l.0;
                }
            }
        }
        losses.push(value / nodes as f32);
        for i in 0..96 {
            weights[i] -= 0.2 * grad[i] / nodes as f32;
        }
    }
    (losses, weights)
}
#[cfg(target_arch = "nvptx64")]
#[no_mangle]
pub unsafe extern "ptx-kernel" fn train(
    state: *mut f32,
    rank: u32,
    nodes: u32,
    step: u32,
    update: u32,
) {
    let lane = _thread_idx_x() as usize;
    if lane >= 96 {
        return;
    }
    let grad = state.add(96);
    if update == 0 {
        let l = loss(&*(state as *const [f32; 96]), lane, rank as usize);
        *grad.add(lane) = l.1;
        if lane == 0 {
            *grad.add(96) = l.0;
        }
    } else {
        *state.add(lane) -= 0.2 * *grad.add(lane) / nodes as f32;
        if lane == 0 {
            *grad.add(97 + step as usize) = *grad.add(96) / nodes as f32;
        }
    }
}
#[test]
fn derivative() {
    let mut w = initial();
    for i in [1, 17, 33, 49, 65, 81] {
        let d = loss(&w, i, 1).1;
        w[i] += 0.001;
        let a = loss(&w, 96, 1).0;
        w[i] -= 0.002;
        let b = loss(&w, 96, 1).0;
        w[i] += 0.001;
        assert!((d - (a - b) / 0.002).abs() < 0.0003);
    }
}
