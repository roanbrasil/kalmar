use super::{cfg, Gpu, PushKernelArg, Result};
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
    let (batch, layers, epochs) = (dim(4096)?, dim(64)?, dim(1024)?);
    let mut input = std::io::stdin().lock();
    let mut word = || -> Result<u32> {
        let mut b = [0; 4];
        input.read_exact(&mut b)?;
        Ok(u32::from_le_bytes(b))
    };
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
    let stride = batch * widths.iter().sum::<u32>();
    let targets = batch * widths.last().unwrap();
    let size = 3 * total + u64::from(epochs * 8 + targets) + 2 * u64::from(stride);
    if size > 64 * 1024 * 1024 {
        return Err("dense arena exceeds 256 MiB".into());
    }
    let total = total as u32;
    let constants = 3 * total + epochs;
    let target = constants + 7 * epochs;
    let start = target + targets;
    let mut arena = vec![0f32; size as usize];
    for i in (0..3 * total).chain(constants..start + batch * widths[0]) {
        arena[i as usize] = f32::from_bits(word()?);
    }
    let gpu = Gpu::open(id)?;
    let f = gpu.module.load_function("dense_pass")?;
    let mut p = gpu.stream.clone_htod(&arena)?;
    drop(arena);
    for epoch in 0..epochs {
        let mut launch = |mode: u32, k: u32, n: u32, w: u32, x: u32| -> Result<()> {
            let count = match mode {
                2 => batch * k,
                3 => k * n,
                _ => batch * n,
            };
            let args = [
                mode,
                batch,
                k,
                n,
                w,
                total,
                x,
                stride,
                target,
                3 * total + epoch,
                constants + 7 * epoch,
            ];
            let mut call = gpu.stream.launch_builder(&f);
            call.arg(&mut p);
            for arg in &args {
                call.arg(arg);
            }
            // Widths and cumulative offsets are bounded by the validated arena.
            unsafe {
                call.launch(cfg((count.div_ceil(256), 1, 1), (256, 1, 1), 0))?;
            }
            Ok(())
        };
        let (mut w, mut x) = (0, start);
        for (i, s) in widths.windows(2).enumerate() {
            launch(u32::from(i + 1 == layers as usize), s[0], s[1], w, x)?;
            w += s[0] * s[1];
            x += batch * s[0];
        }
        for (i, s) in widths.windows(2).enumerate().rev() {
            w -= s[0] * s[1];
            x -= batch * s[0];
            // Propagate through the old weights before updating this layer.
            if i > 0 {
                launch(2, s[0], s[1], w, x)?;
            }
            launch(3, s[0], s[1], w, x)?;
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
