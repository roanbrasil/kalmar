//! Device kernels. Compile separately for nvptx64-nvidia-cuda with nightly Rust.
#![no_std]
#![feature(abi_ptx, stdarch_nvptx, asm_experimental_arch)]
use core::arch::{asm, nvptx::*};

#[inline(always)]
unsafe fn put(i: u32, v: f32) {
    asm!("st.shared.f32 [{0}], {1};",in(reg32) i*4,in(reg32) v);
}
#[inline(always)]
unsafe fn get(i: u32) -> f32 {
    let v: f32;
    asm!("ld.shared.f32 {0}, [{1}];",out(reg32)v,in(reg32)i*4);
    v
}
#[inline(always)]
unsafe fn add(p: *mut f32, v: f32) {
    asm!("red.global.add.f32 [{0}], {1};",in(reg64)p,in(reg32)v);
}
#[inline(always)]
unsafe fn read(p: *const f32, i: u32) -> f32 {
    *p.add(i as usize)
}
#[inline(always)]
unsafe fn store(p: *mut f32, i: u32, v: f32) {
    *p.add(i as usize) = v;
}

// Matrix product C[b,m,n] = A[b,m,k] B[b,k,n]. One grid layer per batch.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn gemm(
    a: *const f32,
    b: *const f32,
    c: *mut f32,
    m: u32,
    n: u32,
    k: u32,
    _: u32,
) {
    let r = _block_idx_y() * 16 + _thread_idx_y();
    let col = _block_idx_x() * 16 + _thread_idx_x();
    let z = _block_idx_z();
    if r >= m || col >= n {
        return;
    }
    let mut sum = 0.;
    for i in 0..k {
        sum += read(a, (z * m + r) * k + i) * read(b, (z * k + i) * n + col);
    }
    store(c, (z * m + r) * n + col, sum);
}

// One 16x16 block computes two adjacent 16x16 tiles. One padded shared B panel.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn tiled(
    a: *const f32,
    b: *const f32,
    c: *mut f32,
    m: u32,
    n: u32,
    k: u32,
    _: u32,
) {
    let x = _thread_idx_x();
    let y = _thread_idx_y();
    let z = _block_idx_z();
    let r = _block_idx_y() * 16 + y;
    let col = _block_idx_x() * 32 + x;
    let mut p = 0.;
    let mut q = 0.;
    let mut base = 0;
    while base < k {
        put(
            y * 16 + x,
            if r < m && base + x < k {
                read(a, (z * m + r) * k + base + x)
            } else {
                0.
            },
        );
        for j in [0, 16] {
            put(
                256 + y * 33 + x + j,
                if base + y < k && col + j < n {
                    read(b, (z * k + base + y) * n + col + j)
                } else {
                    0.
                },
            );
        }
        _syncthreads();
        let mut i = 0;
        while i < 16 {
            macro_rules! step {
                ($d:expr) => {{
                    let w = get(y * 16 + i + $d);
                    p += w * get(256 + (i + $d) * 33 + x);
                    q += w * get(272 + (i + $d) * 33 + x);
                }};
            }
            step!(0);
            step!(1);
            step!(2);
            step!(3);
            i += 4;
        }
        _syncthreads();
        base += 16;
    }
    if r < m && col < n {
        store(c, (z * m + r) * n + col, p);
    }
    if r < m && col + 16 < n {
        store(c, (z * m + r) * n + col + 16, q);
    }
}

// Single-block scans. Both banks contain 256 floats. Never exit before a barrier.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn scan(
    a: *const f32,
    _: *const f32,
    c: *mut f32,
    n: u32,
    mode: u32,
    _: u32,
    _: u32,
) {
    let t = _thread_idx_x();
    let mut v = if t < n { read(a, t) } else { 0. };
    if mode == 2 {
        let mut d = 1;
        while d < 32 {
            let other: f32;
            asm!("shfl.sync.up.b32 {0}, {1}, {2}, 0, 0xffffffff;",out(reg32)other,in(reg32)v,in(reg32)d);
            if t % 32 >= d {
                v += other;
            }
            d *= 2;
        }
        if t % 32 == 31 {
            put(t / 32, v);
        }
        _syncthreads();
        for w in 0..t / 32 {
            v += get(w);
        }
    } else {
        let mut bank = 0;
        put(t, v);
        _syncthreads();
        let mut d = 1;
        while d < 256 {
            if t >= d {
                v += get(bank + t - d);
            }
            if mode == 0 {
                _syncthreads();
            } else {
                bank = 256 - bank;
            }
            put(bank + t, v);
            _syncthreads();
            d *= 2;
        }
    }
    if t < n {
        store(c, t, v);
    }
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn reduce(
    a: *const f32,
    _: *const f32,
    c: *mut f32,
    n: u32,
    _: u32,
    _: u32,
    _: u32,
) {
    let t = _thread_idx_x();
    let mut v = 0.;
    let mut i = t;
    while i < n {
        v += read(a, i);
        i += 256;
    }
    put(t, v);
    _syncthreads();
    let mut d = 128;
    while d > 0 {
        if t < d {
            put(t, get(t) + get(t + d));
        }
        _syncthreads();
        d /= 2;
    }
    if t == 0 {
        store(c, 0, get(0));
    }
}

// Uniform ABI. Indices and dimensions are generated and checked by the Rust host.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn patterns(
    a: *const f32,
    b: *const f32,
    c: *mut f32,
    n: u32,
    mode: u32,
    k: u32,
    step: u32,
) {
    let i = _block_idx_x() * 256 + _thread_idx_x();
    if i >= n {
        return;
    }
    match mode {
        0 => add(c.add(read(a, i) as usize), 1.), // histogram
        1 => {
            // COO triples [row,column,value] in three consecutive planes
            add(
                c.add(read(a, i) as usize),
                read(a, 2 * n + i) * read(b, read(a, n + i) as u32),
            );
        }
        2 => {
            // CSR row offsets, column indices, values
            let mut v = 0.;
            for j in read(a, i) as u32..read(a, i + 1) as u32 {
                v += read(a, n + 1 + k + j) * read(b, read(a, n + 1 + j) as u32);
            }
            store(c, i, v);
        }
        3 => {
            let mut v = 0.;
            for j in 0..3 {
                if i + j >= 1 && i + j - 1 < n {
                    v += read(a, i + j - 1) * read(b, 2 - j);
                }
            }
            store(c, i, v);
        }
        4 => {
            if k == 0 {
                return;
            }
            let x = i % k;
            let y = i / k;
            let mut v = -4. * read(a, i);
            if x > 0 {
                v += read(a, i - 1);
            }
            if x + 1 < k {
                v += read(a, i + 1);
            }
            if y > 0 {
                v += read(a, i - k);
            }
            if i + k < n {
                v += read(a, i + k);
            }
            store(c, i, v);
        }
        5 => {
            // bitonic compare/exchange, one launch per stage
            let j = i ^ step;
            if j > i {
                let u = read(c, i);
                let v = read(c, j);
                if (u > v) == (i & k == 0) {
                    store(c, i, v);
                    store(c, j, u);
                }
            }
        }
        6 => {
            // merge by rank, left side wins ties
            let (src, other, pos, len) = if i < k {
                (a, b, i, n - k)
            } else {
                (b, a, i - k, k)
            };
            let v = read(src, pos);
            let mut lo = 0;
            let mut hi = len;
            while lo < hi {
                let mid = (hi + lo) / 2;
                let w = read(other, mid);
                if w < v || (i >= k && w == v) {
                    lo = mid + 1;
                } else {
                    hi = mid;
                }
            }
            store(c, pos + lo, v);
        }
        7 => {
            if read(a, i) > 0. {
                store(c, read(b, i) as u32 - 1, read(a, i));
            }
        }
        8 => {
            // LCS wavefront, the two preceding diagonals are complete
            let row = i + 1;
            if step > row && step - row <= k {
                let col = step - row;
                let idx = row * (k + 1) + col;
                let v = if read(a, i) == read(b, col - 1) {
                    read(c, idx - k - 2) + 1.
                } else {
                    read(c, idx - k - 1).max(read(c, idx - 1))
                };
                store(c, idx, v);
            }
        }
        9 => {
            // BFS pull from an immutable previous frontier
            let mut v = read(b, i);
            if v < 0. {
                for j in 0..n {
                    if read(a, j * n + i) > 0. && read(b, j) == step as f32 {
                        v = (step + 1) as f32;
                        break;
                    }
                }
            }
            store(c, i, v);
        }
        10 => {
            if k == 0 {
                return;
            }
            let x = (i % k) as f32;
            let y = (i / k) as f32;
            let mut v = 0.;
            for j in 0..step {
                let dx = x - read(a, j * 3);
                let dy = y - read(a, j * 3 + 1);
                let s = dx * dx + dy * dy + 0.25;
                let inv: f32;
                asm!("rsqrt.approx.f32 {0}, {1};",out(reg32)inv,in(reg32)s);
                v += read(a, j * 3 + 2) * inv;
            }
            store(c, i, v);
        }
        _ => {}
    }
}

// One warp per query. Scores live in shared memory for only one key tile.
// K and V are packed consecutively. Every lane participates in both barriers.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn flash(
    q: *const f32,
    kv: *const f32,
    out: *mut f32,
    n: u32,
    d: u32,
    heads: u32,
    scale_bits: u32,
) {
    let row = _block_idx_x();
    let head = _block_idx_y();
    let lane = _thread_idx_x();
    let width = d * heads;
    let base = row * width + head * d;
    let mut m = f32::NEG_INFINITY;
    let mut den = 0.;
    let mut acc = 0.;
    let mut tile = 0;
    while tile <= row {
        let key = tile + lane;
        let mut score = f32::NEG_INFINITY;
        if key <= row {
            score = 0.;
            for j in 0..d {
                score += read(q, base + j) * read(kv, key * width + head * d + j);
            }
            score *= f32::from_bits(scale_bits);
        }
        put(lane, score);
        _syncthreads();
        let mut next = m;
        let count = (row + 1 - tile).min(32);
        for j in 0..count {
            next = next.max(get(j));
        }
        let factor = exp2((m - next) * core::f32::consts::LOG2_E);
        den *= factor;
        acc *= factor;
        for j in 0..count {
            let p = exp2((get(j) - next) * core::f32::consts::LOG2_E);
            den += p;
            if lane < d {
                acc += p * read(kv, (n + tile + j) * width + head * d + lane);
            }
        }
        m = next;
        tile += 32;
        _syncthreads();
    }
    if lane < d {
        store(out, base + lane, acc / den);
    }
}
#[inline(always)]
unsafe fn exp2(x: f32) -> f32 {
    let y: f32;
    asm!("ex2.approx.f32 {0}, {1};",out(reg32)y,in(reg32)x);
    y
}

// b contains gradients, first and second moments, then seven step constants.
// Each thread updates a single independent AdamW coordinate.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn adam(
    weights: *const f32,
    b: *const f32,
    out: *mut f32,
    len: u32,
    _: u32,
    _: u32,
    _: u32,
) {
    let i = _block_idx_x() * 256 + _thread_idx_x();
    if i >= len {
        return;
    }
    let h = b.add((3 * len) as usize);
    let g = read(b, i);
    let m = read(h, 0) * read(b, len + i) + (1. - read(h, 0)) * g;
    let v = read(h, 1) * read(b, 2 * len + i) + (1. - read(h, 1)) * g * g;
    let root: f32;
    asm!("sqrt.rn.f32 {0}, {1};",out(reg32)root,in(reg32)(v/read(h,3)));
    let weight =
        read(weights, i) * read(h, 6) - read(h, 4) * (m / read(h, 2)) / (root + read(h, 5));
    store(out, i, weight);
    store(out, len + i, m);
    store(out, 2 * len + i, v);
}

// One stream orders the layer passes. The arena holds weights, moments,
// losses, step constants, targets, activations and deltas for the entire run.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn pack_dense(
    p: *const f32,
    packed: *mut u16,
    offset: u32,
    count: u32,
    bf: u32,
) {
    let i = _block_idx_x() * 256 + _thread_idx_x();
    if i >= count {
        return;
    }
    let x = read(p, offset + i);
    let bits: u16;
    if bf == 1 {
        let raw = x.to_bits();
        bits = (raw.wrapping_add(0x7fff + ((raw >> 16) & 1)) >> 16) as u16;
    } else {
        asm!("cvt.rn.f16.f32 {0}, {1};",out(reg16)bits,in(reg32)x);
    }
    *packed.add(i as usize) = bits;
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn dense_pass(
    p: *mut f32,
    mode: u32,
    batch: u32,
    k: u32,
    n: u32,
    w: u32,
    total: u32,
    x: u32,
    stride: u32,
    target: u32,
    loss: u32,
    h: u32,
    y: u32,
    rows: u32,
    scratch: u32,
) {
    if n == 0 || k == 0 {
        return;
    }
    let i = _block_idx_x() * 256 + _thread_idx_x();

    if mode == 0 || mode == 1 {
        if i >= batch * n {
            return;
        }
        let z = read(p, y + i);
        if mode == 0 {
            let e = exp2(-2. * z.abs() * core::f32::consts::LOG2_E);
            let t = (1. - e) / (1. + e);
            store(p, y + i, if z < 0. { -t } else { t });
        } else {
            let d = z - read(p, target + i);
            let size = (batch * n) as f32;
            store(p, y + stride + i, 2. * d / size);
            add(p.add(loss as usize), d * d / (rows * n) as f32);
        }
    } else if mode == 2 {
        if i >= batch * k {
            return;
        }
        let d = read(p, x + stride + i);
        let a = read(p, x + i);
        store(p, x + stride + i, d * (1. - a * a));
    } else {
        if i >= k * n {
            return;
        }
        let g = read(p, scratch + i);
        let idx = w + i;
        let c1 = read(p, h);
        let c2 = read(p, h + 1);
        let m = (1. - c1) * read(p, idx + total) + c1 * g;
        let v = (1. - c2) * read(p, idx + 2 * total) + c2 * g * g;
        let root: f32;
        asm!("sqrt.rn.f32 {0}, {1};",out(reg32)root,in(reg32)(v/read(p,h+3)));
        let next = read(p, idx) * read(p, h + 6)
            - read(p, h + 4) * (m / read(p, h + 2)) / (root + read(p, h + 5));
        store(p, idx, next);
        store(p, idx + total, m);
        store(p, idx + 2 * total, v);
    }
}
