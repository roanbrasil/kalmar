//! Vocabulary parallelism. Each rank owns a contiguous slice of tied rows.
//! Only projected inputs and scores are exchanged. All offsets count f32s.
#[cfg(target_arch = "nvptx64")]
use super::*;

pub const INPUT: usize = 6;
pub const SHARED: usize = INPUT + 128;
pub const ROWS: usize = SHARED + 96;
pub const EMBED: usize = 0;
pub const SCORES: usize = 512;
pub const OUTPUT: usize = SCORES + 288;
const KV: usize = OUTPUT + 128;
const HIDDEN: usize = KV + 256 * 8;
pub const PACKET: usize = HIDDEN + 8;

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
            *cfg.add(ROWS + 4 * (id - begin) + d)
        } else {
            0.
        };
    }
}

#[cfg(target_arch = "nvptx64")]
#[no_mangle]
pub unsafe extern "ptx-kernel" fn tp_scores(state: *mut f32, step: u32) {
    let lane = _thread_idx_x() as usize;
    let cfg = state.add(PACKET);
    let heads = *cfg as usize;
    let bf = *cfg.add(1) != 0.;
    let vocab = *cfg.add(2) as usize;
    let len = *cfg.add(3) as usize;
    let begin = *cfg.add(4) as usize;
    let end = *cfg.add(5) as usize;
    let n = if step == 0 { len.min(128) } else { 1 };
    let t = len + step as usize - 1;
    let kv = state.add(KV).cast::<Row>();
    let hidden = state.add(HIDDEN).cast::<Row>();
    let w = core::array::from_fn(|i| round(Dual(*cfg.add(SHARED + i), 0.), bf));
    let embedding = |i: usize| -> Row {
        let mut x: Row =
            core::array::from_fn(|d| round(Dual(*state.add(EMBED + 4 * i + d), 0.), bf));
        x[(t + 1 - n + i) & 3].0 += 0.05;
        x
    };
    if lane < n {
        let slot = (t + 1 - n + lane) & 127;
        let x = embedding(lane);
        *kv.add(slot) = project(x, &w, 1);
        *kv.add(128 + slot) = project(x, &w, 2);
    }
    asm!("bar.sync 0;");
    let mut x = embedding(n - 1);
    let q = project(x, &w, 0);
    let value = attention_channel(kv, q, heads, t, lane, |v, m| exchange(v, m));
    if lane & 31 == 0 {
        *state.add(SCORES + lane / 32) = value;
    }
    asm!("bar.sync 0;");
    if lane == 0 {
        for d in 0..4 {
            x[d].0 += *state.add(SCORES + d);
        }
        *hidden = finish(x, &w);
    }
    asm!("bar.sync 0;");
    let mut id = lane;
    while id < vocab {
        let mut score = 0.;
        if id >= begin && id < end {
            for d in 0..4 {
                let weight = *cfg.add(ROWS + 4 * (id - begin) + d);
                score += round((*hidden)[d], bf).0 * round(Dual(weight, 0.), bf).0;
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
