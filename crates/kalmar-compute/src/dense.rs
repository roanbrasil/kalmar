use super::{cfg, Gpu, PushKernelArg, Result};
use cudarc::{
    cublas::{
        result,
        sys::{
            cublasComputeType_t::CUBLAS_COMPUTE_32F, cublasGemmAlgo_t::CUBLAS_GEMM_DFALT,
            cublasOperation_t::*, cudaDataType_t::*,
        },
        CudaBlas,
    },
    driver::{DevicePtr, DevicePtrMut},
};
use std::io::{Read, Write};

pub(super) fn serve() -> Result<()> {
    let mut args = std::env::args().skip(2);
    let id = args.next().ok_or("device")?.parse()?;
    let mut dim = |limit| -> Result<u32> {
        let n = args.next().ok_or("dimension")?.parse()?;
        if !(1..=limit).contains(&n) {
            return Err("invalid dense dimensions".into());
        }
        Ok(n)
    };
    let (rows, layers, epochs) = (dim(4096)?, dim(64)?, dim(1024)?);
    let mut input = std::io::stdin().lock();
    let mut word = || -> Result<u32> {
        let mut b = [0; 4];
        input.read_exact(&mut b)?;
        Ok(u32::from_le_bytes(b))
    };
    let mini = word()?;
    let precision = word()?;
    if mini == 0 || mini > rows || precision > 2 {
        return Err("invalid mini-batch or precision".into());
    }
    let steps = epochs * rows.div_ceil(mini);
    if steps > 65536 {
        return Err("too many optimizer steps".into());
    }
    let mut widths = Vec::new();
    for _ in 0..=layers {
        let n = word()?;
        if !(1..=4096).contains(&n) {
            return Err("invalid dense width".into());
        }
        widths.push(n);
    }
    let total = widths
        .windows(2)
        .map(|s| u64::from(s[0]) * u64::from(s[1]))
        .sum::<u64>();
    let stride = rows * widths.iter().sum::<u32>();
    let targets = rows * widths.last().unwrap();
    let gradient = widths.windows(2).map(|s| s[0] * s[1]).max().unwrap();
    let capacity = if precision == 0 {
        1
    } else {
        gradient.max(mini * widths.iter().max().unwrap())
    };
    let size =
        3 * total + u64::from(epochs + 7 * steps + targets + gradient) + 2 * u64::from(stride);
    if size + u64::from(capacity) > 64 * 1024 * 1024 {
        return Err("dense arena exceeds 256 MiB".into());
    }
    let total = total as u32;
    let constants = 3 * total + epochs;
    let target = constants + 7 * steps;
    let start = target + targets;
    let scratch = start + 2 * stride;
    let mut arena = vec![0f32; size as usize];
    for i in (0..3 * total).chain(constants..start + rows * widths[0]) {
        arena[i as usize] = f32::from_bits(word()?);
    }
    let gpu = Gpu::open(id)?;
    let f = gpu.module.load_function("dense_pass")?;
    let mut p = gpu.stream.clone_htod(&arena)?;
    drop(arena);
    let blas = CudaBlas::new(gpu.stream.clone())?;
    let pack = gpu.module.load_function("pack_dense")?;
    let mut left = gpu.stream.alloc_zeros::<u16>(capacity as usize)?;
    let mut right = gpu.stream.alloc_zeros::<u16>(capacity as usize)?;
    let mut step = 0;
    for epoch in 0..epochs {
        for first in (0..rows).step_by(mini as usize) {
            let batch = mini.min(rows - first);
            let mut launch = |mode: u32, k: u32, n: u32, w: u32, x: u32, y: u32| -> Result<()> {
                // Row-major C=A*B is column-major C^T=B^T*A^T.
                let (a, b, c, m, inner, cols, ta, tb) = match mode {
                    2 => (y + stride, w, x + stride, batch, n, k, false, true),
                    3 => (x, y + stride, scratch, k, batch, n, true, false),
                    _ => (x, w, y, batch, k, n, false, false),
                };
                let stream = &gpu.stream;
                if precision != 0 {
                    let bf = precision - 1;
                    for (offset, count, dst) in
                        [(a, m * inner, &mut left), (b, inner * cols, &mut right)]
                    {
                        let mut call = stream.launch_builder(&pack);
                        call.arg(&p).arg(dst).arg(&offset).arg(&count).arg(&bf);
                        // Both scratch arrays hold the largest operand.
                        unsafe {
                            call.launch(cfg((count.div_ceil(256), 1, 1), (256, 1, 1), 0))?;
                        }
                    }
                }
                {
                    let (base, _p) = p.device_ptr_mut(stream);
                    let (l, _l) = left.device_ptr(stream);
                    let (r, _r) = right.device_ptr(stream);
                    let addr = |offset: u32| base + u64::from(offset) * 4;
                    let (ap, bp, ty) = match precision {
                        1 => (l, r, CUDA_R_16F),
                        2 => (l, r, CUDA_R_16BF),
                        _ => (addr(a), addr(b), CUDA_R_32F),
                    };
                    let op = |trans| if trans { CUBLAS_OP_T } else { CUBLAS_OP_N };
                    let (alpha, beta) = (1f32, 0f32);
                    // Disjoint source and destination ranges in the checked arena.
                    // Weight gradients overwrite only the reusable scratch region.
                    unsafe {
                        result::gemm_ex(
                            *blas.handle(),
                            op(tb),
                            op(ta),
                            cols as i32,
                            m as i32,
                            inner as i32,
                            (&alpha as *const f32).cast(),
                            bp as *const _,
                            ty,
                            if tb { inner } else { cols } as i32,
                            ap as *const _,
                            ty,
                            if ta { m } else { inner } as i32,
                            (&beta as *const f32).cast(),
                            addr(c) as *mut _,
                            CUDA_R_32F,
                            cols as i32,
                            CUBLAS_COMPUTE_32F,
                            CUBLAS_GEMM_DFALT,
                        )
                    }?;
                }
                let args = [
                    mode,
                    batch,
                    k,
                    n,
                    w,
                    total,
                    x,
                    stride,
                    target + first * widths[layers as usize],
                    3 * total + epoch,
                    constants + 7 * step,
                    y,
                    rows,
                    scratch,
                ];
                let mut call = stream.launch_builder(&f);
                call.arg(&mut p);
                for arg in &args {
                    call.arg(arg);
                }
                // The postprocessing pass uses one thread per GEMM output.
                unsafe {
                    call.launch(cfg(((m * cols).div_ceil(256), 1, 1), (256, 1, 1), 0))?;
                }
                Ok(())
            };
            let (mut w, mut x) = (0, start);
            for (i, s) in widths.windows(2).enumerate() {
                let y = x + rows * s[0];
                launch(
                    u32::from(i + 1 == layers as usize),
                    s[0],
                    s[1],
                    w,
                    x + first * s[0],
                    y + first * s[1],
                )?;
                w += s[0] * s[1];
                x = y;
            }
            for (i, s) in widths.windows(2).enumerate().rev() {
                w -= s[0] * s[1];
                let y = x + first * s[1];
                x -= rows * s[0];
                if i > 0 {
                    launch(2, s[0], s[1], w, x + first * s[0], y)?;
                }
                launch(3, s[0], s[1], w, x + first * s[0], y)?;
            }
            step += 1;
        }
    }
    let result = gpu.stream.clone_dtoh(&p.slice(..constants as usize))?;
    let mut out = std::io::BufWriter::new(std::io::stdout().lock());
    for v in result {
        out.write_all(&v.to_le_bytes())?;
    }
    out.flush()?;
    Ok(())
}
