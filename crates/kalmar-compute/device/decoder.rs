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

#[repr(C)]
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
fn finish(z: Row, w: &[Dual; 96]) -> Row {
    let mut hidden = project(z, w, 3);
    for v in &mut hidden {
        if v.0 < 0. {
            *v = ZERO;
        }
    }
    project(plus(z, project(hidden, w, 4)), w, 5)
}
pub const PARAMS: usize = 96 + 288 * 4;
pub const STATE: usize = 3 * PARAMS;
#[allow(dead_code)]
pub const DATA: usize = STATE + PARAMS + 1;
#[allow(dead_code)]
pub const CONFIG: usize = DATA + 17 * 128 + 1;
pub fn initial() -> [f32; PARAMS] {
    core::array::from_fn(|i| (((i * 37 + i * i * 13 + 13) % 1009) as f32 - 504.) * 0.0006)
}

fn round(x: Dual, bf: bool) -> Dual {
    if !bf {
        return x;
    }
    let bits = x.0.to_bits();
    Dual(
        f32::from_bits(bits.wrapping_add(0x7fff + ((bits >> 16) & 1)) & 0xffff0000),
        x.1,
    )
}
struct Model<'a> {
    weights: &'a [f32; PARAMS],
    lane: usize,
    heads: usize,
    bf: bool,
    vocab: usize,
}
impl Model<'_> {
    fn param(&self, i: usize) -> Dual {
        // Only indices 0..96 and 96+4*token+dimension, token < 288.
        round(
            Dual(
                self.weights.get(i).copied().unwrap_or_default(),
                if self.lane == i { 1. } else { 0. },
            ),
            self.bf,
        )
    }
    fn embedding(&self, token: usize) -> Row {
        core::array::from_fn(|d| self.param(96 + 4 * token + d))
    }
    fn logits(&self, z: Row, token: usize) -> Dual {
        let e = self.embedding(token);
        let mut score = ZERO;
        for d in 0..4 {
            score = score + round(z[d], self.bf) * e[d];
        }
        score
    }
    // Cache each projected key and value once. Online softmax over blocks
    // of two keys avoids materializing a sequence-by-sequence score matrix.
    fn step<const N: usize>(
        &self,
        token: usize,
        t: usize,
        keys: &mut [Row; N],
        values: &mut [Row; N],
    ) -> Row {
        let w: [Dual; 96] = core::array::from_fn(|i| self.param(i));
        let mut x = self.embedding(token);
        x[t & 3].0 += 0.05;
        let q = project(x, &w, 0);
        keys[t & (N - 1)] = project(x, &w, 1);
        values[t & (N - 1)] = project(x, &w, 2);
        let mut z = x;
        let (width, scale) = match self.heads {
            1 => (4, 0.5),
            2 => (2, core::f32::consts::FRAC_1_SQRT_2),
            _ => (1, 1.),
        };
        for h in 0..self.heads {
            let mut peak = f32::NEG_INFINITY;
            let mut sum = ZERO;
            let mut out = [ZERO; 4];
            for tile in 0..N / 2 {
                for j in tile * 2..tile * 2 + 2 {
                    if j > t {
                        break;
                    }
                    // Both window sizes are powers of two. Visit oldest first.
                    let slot = ((t + 1).saturating_sub(N) + j) & (N - 1);
                    let mut score = ZERO;
                    for d in h * width..(h + 1) * width {
                        score = score + q[d & 3] * keys[slot][d & 3] * Dual(scale, 0.);
                    }
                    let next = if peak > score.0 { peak } else { score.0 };
                    let correction = exp(Dual(peak - next, 0.));
                    let p = exp(score + Dual(-next, 0.));
                    sum = sum * correction + p;
                    for d in h * width..(h + 1) * width {
                        out[d & 3] = out[d & 3] * correction + values[slot][d & 3] * p;
                    }
                    peak = next;
                }
            }
            let inv = Dual(1. / sum.0, -sum.1 / (sum.0 * sum.0));
            for d in h * width..(h + 1) * width {
                z[d & 3] = z[d & 3] + out[d & 3] * inv;
            }
        }
        finish(z, &w)
    }
    fn loss(&self, tokens: &[f32]) -> Dual {
        let mut keys = [[ZERO; 4]; 16];
        let mut values = keys;
        let mut total = ZERO;
        for (t, pair) in tokens.windows(2).enumerate() {
            let z = self.step(pair[0] as usize, t, &mut keys, &mut values);
            let mut sum = ZERO;
            for v in 0..self.vocab {
                sum = sum + exp(self.logits(z, v));
            }
            total = total
                + (log(sum) + self.logits(z, pair[1] as usize) * Dual(-1., 0.))
                    * Dual(1. / (tokens.len() - 1) as f32, 0.);
        }
        total
    }
}
#[cfg(not(target_arch = "nvptx64"))]
pub fn predict(
    weights: &[f32; PARAMS],
    heads: usize,
    bf: bool,
    vocab: usize,
    prompt: &[usize],
) -> usize {
    let model = Model {
        weights,
        heads,
        bf,
        vocab,
        lane: PARAMS,
    };
    let mut keys = [[ZERO; 4]; 16];
    let mut values = keys;
    let mut z = [ZERO; 4];
    for (t, &token) in prompt.iter().enumerate() {
        z = model.step(token, t, &mut keys, &mut values);
    }
    (0..vocab)
        .max_by(|&i, &j| model.logits(z, i).0.total_cmp(&model.logits(z, j).0))
        .unwrap()
}
pub fn cached_tokens<'a>(
    weights: &'a [f32; PARAMS],
    heads: usize,
    bf: bool,
    vocab: usize,
    prompt: &[usize],
) -> impl Iterator<Item = usize> + 'a {
    let start = prompt.len().saturating_sub(128);
    continuation(weights, heads, bf, vocab, &prompt[start..], start)
}

fn continuation<'a>(
    weights: &'a [f32; PARAMS],
    heads: usize,
    bf: bool,
    vocab: usize,
    prompt: &[usize],
    offset: usize,
) -> impl Iterator<Item = usize> + 'a {
    let model = Model {
        weights,
        heads,
        bf,
        vocab,
        lane: PARAMS,
    };
    let mut keys = [[ZERO; 4]; 128];
    let mut values = keys;

    let mut z = [ZERO; 4];
    for (t, &token) in prompt.iter().enumerate() {
        z = model.step(token, offset + t, &mut keys, &mut values);
    }
    let mut t = offset + prompt.len();
    core::iter::from_fn(move || {
        let id = (0..vocab)
            .max_by(|&i, &j| model.logits(z, i).0.total_cmp(&model.logits(z, j).0))
            .unwrap_or(0);
        z = model.step(id, t, &mut keys, &mut values);
        t += 1;
        Some(id)
    })
}

#[test]
fn cached_matches_replay_after_wrap() {
    let weights = initial();
    for heads in [1, 2, 4] {
        for bf in [false, true] {
            let mut prompt: Vec<_> = (0..131).map(|i| i % 11).collect();
            let stream = cached_tokens(&weights, heads, bf, 11, &prompt);
            for id in stream.take(8) {
                // Replay the retained prefix with a fresh cache.
                assert_eq!(
                    id,
                    cached_tokens(&weights, heads, bf, 11, &prompt)
                        .next()
                        .unwrap()
                );
                prompt.push(id);
            }
        }
    }
}

#[cfg(not(target_arch = "nvptx64"))]
pub fn evaluate(
    weights: &[f32; PARAMS],
    heads: usize,
    bf: bool,
    vocab: usize,
    tokens: &[f32],
    lane: usize,
) -> (f32, f32) {
    let l = Model {
        weights,
        lane,
        heads,
        bf,
        vocab,
    }
    .loss(tokens);
    (l.0, l.1)
}
#[cfg(target_arch = "nvptx64")]
#[no_mangle]
pub unsafe extern "ptx-kernel" fn train(
    state: *mut f32,
    _rank: u32,
    nodes: u32,
    step: u32,
    update: u32,
) {
    let lane = (_block_idx_x() * 128 + _thread_idx_x()) as usize;
    let cfg = state.add(CONFIG);
    let vocab = *cfg as usize;
    if lane >= 96 + 4 * vocab {
        return;
    }
    let grad = state.add(STATE);
    if update == 0 {
        let model = Model {
            weights: &*(state as *const [f32; PARAMS]),
            lane,
            heads: *cfg.add(1) as usize,
            bf: *cfg.add(2) != 0.,
            vocab,
        };
        let stride = *state.add(CONFIG - 1) as usize;
        let l = model.loss(core::slice::from_raw_parts(
            state.add(DATA + stride * step as usize),
            stride,
        ));
        *grad.add(lane) = l.1;
        if lane == 0 {
            *grad.add(PARAMS) = l.0;
        }
    } else {
        let g = *grad.add(lane) / nodes as f32;
        let m = state.add(PARAMS + lane);
        let v = state.add(2 * PARAMS + lane);
        *m = 0.9 * *m + 0.1 * g;
        *v = 0.999 * *v + 0.001 * g * g;
        let factors = cfg.add(3 + step as usize * 2);
        let root: f32;
        asm!("sqrt.rn.f32 {0}, {1};",out(reg32)root,in(reg32)(*v/ *factors.add(1)));
        *state.add(lane) = *state.add(lane) * 0.9997 - 0.03 * (*m / *factors) / (root + 1e-8);
        if lane == 0 {
            *cfg.add(259 + step as usize) = *grad.add(PARAMS) / nodes as f32;
        }
    }
}
#[test]
fn derivative() {
    let mut w = initial();
    let tokens = [0., 1., 2., 3., 0.];
    for heads in [1, 2, 4] {
        for i in [1, 17, 33, 49, 65, 81, 99] {
            let d = evaluate(&w, heads, false, 4, &tokens, i).1;
            w[i] += 0.001;
            let a = evaluate(&w, heads, false, 4, &tokens, PARAMS).0;
            w[i] -= 0.002;
            let b = evaluate(&w, heads, false, 4, &tokens, PARAMS).0;
            w[i] += 0.001;
            assert!((d - (a - b) / 0.002).abs() < 0.0003);
        }
    }
}

// Wire layout: weights, heads, BF16, vocabulary, prompt length, count,
// last 128 input IDs, then space for 128 output IDs.
pub const OUTPUT: usize = PARAMS + 5 + 128;
// One warp produces one output channel. Every lane participates in every
// shuffle, even for short prompts where most lanes have no valid key.
#[cfg(target_arch = "nvptx64")]
#[inline(always)]
unsafe fn exchange(value: f32, mask: u32) -> f32 {
    let other: f32;
    asm!("shfl.sync.bfly.b32 {0}, {1}, {2}, 31, 0xffffffff;",out(reg32)other,in(reg32)value,in(reg32)mask);
    other
}

#[cfg(any(test, target_arch = "nvptx64"))]
#[inline(always)]
unsafe fn attention_channel(
    work: *const Row,
    q: Row,
    heads: usize,
    t: usize,
    lane: usize,
    exchange: impl Fn(f32, u32) -> f32,
) -> f32 {
    let channel = lane / 32;
    let (width, scale) = match heads {
        1 => (4, 0.5),
        2 => (2, core::f32::consts::FRAC_1_SQRT_2),
        _ => (1, 1.),
    };
    let base = channel / width * width;
    let mut logits = [f32::NEG_INFINITY; 4];
    let mut values = [0.; 4];
    let mut peak = f32::NEG_INFINITY;
    for k in 0..4 {
        let j = (lane & 31) + 32 * k;
        if j <= t {
            let slot = ((t + 1).saturating_sub(128) + j) & 127;
            let key = *work.add(slot);
            let mut score = 0.;
            for d in base..base + width {
                score += q[d & 3].0 * key[d & 3].0 * scale;
            }
            logits[k] = score;
            values[k] = (*work.add(128 + slot))[channel & 3].0;
            if score > peak {
                peak = score;
            }
        }
    }
    for mask in [16, 8, 4, 2, 1] {
        let other = exchange(peak, mask);
        if other > peak {
            peak = other;
        }
    }
    let mut sum = 0.;
    let mut weighted = 0.;
    for k in 0..4 {
        let p = exp(Dual(logits[k] - peak, 0.)).0;
        sum += p;
        weighted += p * values[k];
    }
    for mask in [16, 8, 4, 2, 1] {
        sum += exchange(sum, mask);
        weighted += exchange(weighted, mask);
    }
    weighted * (1. / sum)
}

// One block per stream. Four warps project independent prompt positions,
// then score the vocabulary in parallel at each autoregressive step.
// Layout after output: hit flag, hidden row, 288 logits, four warp winners,
// persistent prompt K/V and a working copy for the generated suffix.
#[allow(dead_code)]
pub const WORDS: usize = OUTPUT + 128 + 1 + 8 + 288 + 4 + 2 * 2 * 128 * 8;

#[cfg(target_arch = "nvptx64")]
#[no_mangle]
pub unsafe extern "ptx-kernel" fn generate(state: *mut f32) {
    let lane = _thread_idx_x() as usize;
    let cfg = state.add(PARAMS);
    let len = *cfg.add(3) as usize;
    let count = *cfg.add(4) as usize;
    let model = Model {
        weights: &*(state as *const [f32; PARAMS]),
        heads: *cfg as usize,
        bf: *cfg.add(1) != 0.,
        vocab: *cfg.add(2) as usize,
        lane: PARAMS,
    };
    let hit = state.add(OUTPUT + 128);
    let hidden = hit.add(1).cast::<Row>();
    let scores = hit.add(9);
    let winners = scores.add(288);
    let prefix = winners.add(4).cast::<Row>();
    let work = prefix.add(256);
    let n = len.min(128);
    let pos = len - n + lane;
    if lane < n {
        let slot = pos & 127;
        if *hit == 0. {
            let mut x = model.embedding(*cfg.add(5 + lane) as usize);
            x[pos & 3].0 += 0.05;
            let w = core::array::from_fn(|i| model.param(i));
            *prefix.add(slot) = project(x, &w, 1);
            *prefix.add(128 + slot) = project(x, &w, 2);
        }
        *work.add(slot) = *prefix.add(slot);
        *work.add(128 + slot) = *prefix.add(128 + slot);
    }
    asm!("bar.sync 0;");
    for i in 0..count {
        let t = len + i - 1;
        let token = if i == 0 {
            *cfg.add(4 + n)
        } else {
            *state.add(OUTPUT + i - 1)
        };
        let mut x = model.embedding(token as usize);
        x[t & 3].0 += 0.05;
        let w = core::array::from_fn(|j| model.param(j));
        let q = project(x, &w, 0);
        if lane == 0 && i > 0 {
            *work.add(t & 127) = project(x, &w, 1);
            *work.add(128 + (t & 127)) = project(x, &w, 2);
        }
        asm!("bar.sync 0;");
        let value = attention_channel(work, q, model.heads, t, lane, |v, m| exchange(v, m));
        // The vocabulary score buffer is free until the output projection.
        if lane & 31 == 0 {
            *scores.add(lane / 32) = value;
        }
        asm!("bar.sync 0;");
        if lane == 0 {
            for d in 0..4 {
                x[d].0 += *scores.add(d);
            }
            *hidden = finish(x, &w);
        }
        asm!("bar.sync 0;");
        let mut j = lane;
        while j < model.vocab {
            *scores.add(j) = model.logits(*hidden, j).0;
            j += 128;
        }
        asm!("bar.sync 0;");
        // Match CPU total ordering, including the highest ID on ties.
        if lane & 31 == 0 {
            let warp = lane / 32;
            let mut best = warp;
            let mut k = warp + 4;
            while k < model.vocab {
                if !(*scores.add(k)).total_cmp(&*scores.add(best)).is_lt() {
                    best = k;
                }
                k += 4;
            }
            *winners.add(warp) = best as f32;
        }
        asm!("bar.sync 0;");
        if lane == 0 {
            let mut best = 0;
            for k in 0..model.vocab.min(4) {
                let id = *winners.add(k) as usize;
                let order = (*scores.add(id)).total_cmp(&*scores.add(best));
                if order.is_gt() || (order.is_eq() && id > best) {
                    best = id;
                }
            }
            *state.add(OUTPUT + i) = best as f32;
        }
        asm!("bar.sync 0;");
    }
}

#[test]
fn warp_attention_matches_online_softmax() {
    // Simulate a full warp. Synchronize both sides of every XOR exchange
    // so a faster lane cannot overwrite another lane's input.
    use std::sync::{
        atomic::{AtomicU32, Ordering::Relaxed},
        Barrier,
    };
    let sync = Barrier::new(32);
    let registers = [const { AtomicU32::new(0) }; 32];
    let weights = initial();
    std::thread::scope(|scope| {
        let mut workers = Vec::new();
        for lane in 0..32 {
            let (sync, registers, weights) = (&sync, &registers, &weights);
            workers.push(scope.spawn(move || {
                let exchange = |v: f32, mask: u32| {
                    registers[lane].store(v.to_bits(), Relaxed);
                    sync.wait();
                    let bits = registers[lane ^ mask as usize].load(Relaxed);
                    sync.wait();
                    f32::from_bits(bits)
                };
                let mut results = Vec::new();
                for heads in [1, 2, 4] {
                    let model = Model {
                        weights,
                        lane: PARAMS,
                        heads,
                        bf: false,
                        vocab: 11,
                    };
                    let w = core::array::from_fn(|j| model.param(j));
                    let mut keys = [[ZERO; 4]; 128];
                    let mut values = keys;
                    for t in 0..=130 {
                        let token = (t * 7) % 11;
                        let expected = model.step(token, t, &mut keys, &mut values);
                        if !matches!(t, 0 | 30 | 31 | 32 | 127 | 128 | 130) {
                            continue;
                        }
                        let work = [keys, values];
                        let mut x = model.embedding(token);
                        x[t & 3].0 += 0.05;
                        let q = project(x, &w, 0);
                        for (c, v) in x.iter_mut().enumerate() {
                            v.0 += unsafe {
                                attention_channel(
                                    work.as_ptr().cast(),
                                    q,
                                    heads,
                                    t,
                                    c * 32 + lane,
                                    exchange,
                                )
                            };
                        }
                        results.push((finish(x, &w), expected));
                    }
                }
                results
            }));
        }
        for worker in workers {
            for (actual, expected) in worker.join().unwrap() {
                for (x, y) in actual.iter().zip(expected) {
                    assert!((x.0 - y.0).abs() < 1e-6);
                }
            }
        }
    });
}

#[path = "tensor.rs"]
#[allow(dead_code)]
pub mod tensor;
