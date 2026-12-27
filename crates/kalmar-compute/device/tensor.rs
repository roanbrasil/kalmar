//! Tensor parallelism. Each rank owns projection columns and tied rows.
//! Only activations and scores are exchanged. All offsets count f32s.
#[cfg(target_arch = "nvptx64")]
use super::*;

pub const INPUT: usize = 8;
pub const WEIGHTS: usize = INPUT + 128;
pub fn rows(columns: usize) -> usize {
    WEIGHTS + 24 * columns
}
#[cfg(target_arch = "nvptx64")]
unsafe fn row_offset(cfg: *const f32) -> usize {
    rows(*cfg.add(7) as usize - *cfg.add(6) as usize)
}
pub const EMBED: usize = 0;
pub const SCORES: usize = 512;
pub const OUTPUT: usize = SCORES + 288;
const KV: usize = OUTPUT + 128;
pub const QKV: usize = KV + 256 * 8;
const RESIDUAL: usize = QKV + 12 * 128;
pub const ATTENTION: usize = RESIDUAL + 4;
pub const PACKET: usize = ATTENTION + 16;

pub fn range(vocab: usize, rank: usize, size: usize) -> core::ops::Range<usize> {
    vocab * rank / size..vocab * (rank + 1) / size
}

#[cfg(target_arch = "nvptx64")]
#[no_mangle]
pub unsafe extern "ptx-kernel" fn tp_embed(state: *mut f32, step: u32) {
    let lane = _thread_idx_x() as usize;
    let cfg = state.add(PACKET);
    let n = if step == 0 {
        (*cfg.add(3) as usize).min(128)
    } else {
        1
    };
    if lane >= n {
        return;
    }
    let id = if step == 0 {
        *cfg.add(INPUT + lane)
    } else {
        *state.add(OUTPUT + step as usize - 1)
    } as usize;
    let begin = *cfg.add(4) as usize;
    let end = *cfg.add(5) as usize;
    for d in 0..4 {
        *state.add(EMBED + 4 * lane + d) = if id >= begin && id < end {
            *cfg.add(row_offset(cfg) + 4 * (id - begin) + d)
        } else {
            0.
        };
    }
}

// A rank stores its output columns packed in row-major order for each
// projection. All-reduce joins disjoint activation channels between layers.
#[cfg(target_arch = "nvptx64")]
#[inline(always)]
unsafe fn column(cfg: *const f32, layer: usize, x: [f32; 4], d: usize) -> f32 {
    let lo = *cfg.add(6) as usize;
    let hi = *cfg.add(7) as usize;
    if d < lo || d >= hi {
        return 0.;
    }
    let mut y = 0.;
    for i in 0..4 {
        let index = WEIGHTS + (layer * 4 + i) * (hi - lo) + d - lo;
        y += x[i] * round(Dual(*cfg.add(index), 0.), *cfg.add(1) != 0.).0;
    }
    y
}

#[cfg(target_arch = "nvptx64")]
#[no_mangle]
pub unsafe extern "ptx-kernel" fn tp_qkv(state: *mut f32, step: u32) {
    let lane = _thread_idx_x() as usize;
    let cfg = state.add(PACKET);
    let len = *cfg.add(3) as usize;
    let n = if step == 0 { len.min(128) } else { 1 };
    if lane >= n {
        return;
    }
    let mut x: [f32; 4] = core::array::from_fn(|d| {
        round(
            Dual(*state.add(EMBED + 4 * lane + d), 0.),
            *cfg.add(1) != 0.,
        )
        .0
    });
    x[(len + step as usize - n + lane) & 3] += 0.05;
    for d in 0..4 {
        if lane + 1 == n {
            *state.add(RESIDUAL + d) = x[d];
        }
        for layer in 0..3 {
            *state.add(QKV + 12 * lane + 4 * layer + d) = column(cfg, layer, x, d);
        }
    }
}

#[cfg(target_arch = "nvptx64")]
#[no_mangle]
pub unsafe extern "ptx-kernel" fn tp_attention(state: *mut f32, step: u32) {
    let lane = _thread_idx_x() as usize;
    let cfg = state.add(PACKET);
    let len = *cfg.add(3) as usize;
    let n = if step == 0 { len.min(128) } else { 1 };
    let t = len + step as usize - 1;
    let kv = state.add(KV).cast::<Row>();
    let read = |i: usize| -> Row { core::array::from_fn(|d| Dual(*state.add(QKV + i + d), 0.)) };
    if lane < n {
        let slot = (t + 1 - n + lane) & 127;
        *kv.add(slot) = read(12 * lane + 4);
        *kv.add(128 + slot) = read(12 * lane + 8);
    }
    asm!("bar.sync 0;");
    let channel = lane / 32;
    // Branch uniformly within each warp so all shuffle participants agree.
    let value = if channel >= *cfg.add(6) as usize && channel < *cfg.add(7) as usize {
        let q = read(12 * (n - 1));
        *state.add(RESIDUAL + channel)
            + attention_channel(kv, q, *cfg as usize, t, lane, |v, m| exchange(v, m))
    } else {
        0.
    };
    if lane & 31 == 0 {
        *state.add(ATTENTION + channel) = value;
    }
}

#[cfg(target_arch = "nvptx64")]
#[no_mangle]
pub unsafe extern "ptx-kernel" fn tp_dense(state: *mut f32, layer: u32) {
    let d = _thread_idx_x() as usize;
    if d >= 4 {
        return;
    }
    let input = ATTENTION + 4 * (layer as usize - 3);
    let x = core::array::from_fn(|i| {
        let v = *state.add(input + i);
        if layer == 5 {
            v + *state.add(ATTENTION + i)
        } else {
            v
        }
    });
    let value = column(state.add(PACKET), layer as usize, x, d);
    *state.add(input + 4 + d) = if layer == 3 && value < 0. { 0. } else { value };
}

#[cfg(target_arch = "nvptx64")]
#[no_mangle]
pub unsafe extern "ptx-kernel" fn tp_scores(state: *mut f32, _step: u32) {
    let cfg = state.add(PACKET);
    let bf = *cfg.add(1) != 0.;
    let vocab = *cfg.add(2) as usize;
    let begin = *cfg.add(4) as usize;
    let end = *cfg.add(5) as usize;
    let mut id = _thread_idx_x() as usize;
    while id < vocab {
        let mut score = 0.;
        if id >= begin && id < end {
            for d in 0..4 {
                let weight = *cfg.add(row_offset(cfg) + 4 * (id - begin) + d);
                let x = *state.add(ATTENTION + 12 + d);
                score += round(Dual(x, 0.), bf).0 * round(Dual(weight, 0.), bf).0;
            }
        }
        *state.add(SCORES + id) = score;
        id += 128;
    }
}

// After the score all-reduce every rank makes the same greedy choice.
#[cfg(target_arch = "nvptx64")]
#[no_mangle]
pub unsafe extern "ptx-kernel" fn tp_pick(state: *mut f32, step: u32) {
    if _thread_idx_x() != 0 {
        return;
    }
    let scores = state.add(SCORES);
    let mut best = 0;
    for id in 1..*state.add(PACKET + 2) as usize {
        if !(*scores.add(id)).total_cmp(&*scores.add(best)).is_lt() {
            best = id;
        }
    }
    *state.add(OUTPUT + step as usize) = best as f32;
}
