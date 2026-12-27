//! Single-shot sum or resident decoder rank. Compile on the target architecture with rustc.
#[allow(dead_code)]
mod decoder;
#[allow(dead_code)]
mod stream;
use std::{
    ffi::c_void,
    io::{Read, Write},
    ptr::null_mut,
};
#[repr(C)]
struct Id([u8; 128]);
#[link(name = "nccl")]
extern "C" {
    fn ncclGetUniqueId(id: *mut Id) -> i32;
    fn ncclCommInitRank(comm: *mut *mut c_void, size: i32, id: Id, rank: i32) -> i32;
    fn ncclAllReduce(
        src: *const c_void,
        dst: *mut c_void,
        count: usize,
        ty: i32,
        op: i32,
        comm: *mut c_void,
        stream: *mut c_void,
    ) -> i32;
    fn ncclCommDestroy(comm: *mut c_void) -> i32;
}
#[link(name = "cudart")]
extern "C" {
    fn cudaMalloc(dst: *mut *mut c_void, size: usize) -> i32;
    fn cudaMemcpy(dst: *mut c_void, src: *const c_void, size: usize, kind: i32) -> i32;
    fn cudaMemGetInfo(free: *mut usize, total: *mut usize) -> i32;
    fn cudaFree(p: *mut c_void) -> i32;
}
fn main() -> std::io::Result<()> {
    let mode = std::env::args().nth(1);
    if matches!(mode.as_deref(), Some("generate" | "stream")) {
        return unsafe { generate(mode.as_deref() == Some("stream")) };
    }
    let tensor = mode.as_deref() == Some("tensor");
    let long = std::env::args().nth(1).as_deref() == Some("decoder16");
    let training = long || std::env::args().nth(1).as_deref() == Some("decoder");
    let mut args = std::env::args()
        .skip(if training || tensor { 2 } else { 1 })
        .map(|s| s.parse::<i32>().expect("integer"));
    let (rank, size, count) = (
        args.next().unwrap(),
        args.next().unwrap(),
        args.next().unwrap(),
    );
    assert!(
        ((2..=64).contains(&size) || (training && size == 1))
            && (0..size).contains(&rank)
            && (1..=16777216).contains(&count)
    );
    let mut id = Id([0; 128]);
    let mut input = std::io::stdin().lock();
    let mut output = std::io::stdout().lock();
    let mut values = vec![0u8; count as usize * 4];
    // The communicator ID is sent over SSH, followed by exactly count FP32 values.
    unsafe {
        if rank == 0 {
            assert_eq!(ncclGetUniqueId(&mut id), 0);
            output.write_all(&id.0)?;
            output.flush()?;
        } else {
            input.read_exact(&mut id.0)?;
        }
        if tensor {
            assert!((2..=4).contains(&size) && count <= 128);
            return tensor_decode(input, output, id, rank, size, count as usize);
        }
        if !training {
            input.read_exact(&mut values)?;
        }
        let mut state = Vec::new();
        if training {
            assert!(count <= 128 && size <= 4);
            state.resize(decoder::CONFIG + 259 + count as usize, 0f32);
            let mut read = || -> std::io::Result<f32> {
                let mut b = [0; 4];
                input.read_exact(&mut b)?;
                Ok(f32::from_le_bytes(b))
            };
            let vocab = read()?;
            let heads = read()?;
            let bf = read()?;
            let start = read()?;
            assert!(
                (2.0..=288.).contains(&vocab)
                    && vocab.fract() == 0.
                    && [1., 2., 4.].contains(&heads)
                    && [0., 1.].contains(&bf)
                    && (0.0..=1000000.).contains(&start)
            );
            state[decoder::CONFIG..decoder::CONFIG + 3].copy_from_slice(&[vocab, heads, bf]);
            for v in &mut state[..decoder::STATE] {
                *v = read()?;
                assert!(v.is_finite());
            }
            let stride = if long { 17 } else { 5 };
            state[decoder::CONFIG - 1] = stride as f32;
            for v in &mut state[decoder::DATA..decoder::DATA + count as usize * stride] {
                *v = read()?;
                assert!((0.0..vocab).contains(v) && v.fract() == 0.);
            }
            for i in 0..count as usize {
                let t = start as i32 + i as i32 + 1;
                state[decoder::CONFIG + 3 + 2 * i] = 1. - 0.9f64.powi(t) as f32;
                state[decoder::CONFIG + 4 + 2 * i] = 1. - 0.999f64.powi(t) as f32;
            }
        }
        let mut comm = null_mut();
        if size > 1 {
            assert_eq!(ncclCommInitRank(&mut comm, size, id, rank), 0);
        }
        if training {
            assert!(count <= 128 && size <= 4);
            let report = run_decoder(comm, rank, size, count, state)?;
            if size > 1 {
                assert_eq!(ncclCommDestroy(comm), 0);
            }
            for v in report {
                output.write_all(&v.to_le_bytes())?;
            }
            return Ok(());
        }
        let mut device = null_mut();
        assert_eq!(cudaMalloc(&mut device, values.len()), 0);
        assert_eq!(
            cudaMemcpy(device, values.as_ptr().cast(), values.len(), 1),
            0
        );
        // ncclFloat32 = 7, ncclSum = 0, default CUDA stream.
        assert_eq!(
            ncclAllReduce(device, device, count as usize, 7, 0, comm, null_mut()),
            0
        );
        assert_eq!(
            cudaMemcpy(values.as_mut_ptr().cast(), device, values.len(), 2),
            0
        );
        assert_eq!(cudaFree(device), 0);
        if size > 1 {
            assert_eq!(ncclCommDestroy(comm), 0);
        }
    }
    output.write_all(&values)
}

type Handle = *mut c_void;
#[link(name = "cuda")]
extern "C" {
    fn cuModuleLoad(module: *mut Handle, path: *const i8) -> i32;
    fn cuModuleGetFunction(f: *mut Handle, module: Handle, name: *const i8) -> i32;
    fn cuLaunchKernel(
        f: Handle,
        gx: u32,
        gy: u32,
        gz: u32,
        bx: u32,
        by: u32,
        bz: u32,
        shared: u32,
        stream: Handle,
        args: *mut Handle,
        extra: *mut Handle,
    ) -> i32;
    fn cuModuleUnload(module: Handle) -> i32;
}

// One allocation per rank. Default-stream ordering guarantees that all-reduce
// completes before the update, and that updates precede the next gradient.
unsafe fn run_decoder(
    comm: Handle,
    mut rank: i32,
    mut size: i32,
    steps: i32,
    mut state: Vec<f32>,
) -> std::io::Result<Vec<f32>> {
    let mut p = null_mut();
    let bytes = state.len() * 4;
    assert_eq!(cudaMalloc(&mut p, bytes), 0);
    assert_eq!(cudaMemcpy(p, state.as_ptr().cast(), bytes, 1), 0);
    let mut module = null_mut();
    let mut f = null_mut();
    let path = std::env::current_exe()?.with_file_name("decoder.ptx");
    let path = std::ffi::CString::new(path.as_os_str().as_encoded_bytes()).unwrap();
    assert_eq!(cuModuleLoad(&mut module, path.as_ptr().cast()), 0);
    assert_eq!(
        cuModuleGetFunction(&mut f, module, c"train".as_ptr().cast()),
        0
    );
    for mut step in 0..steps {
        for mut update in 0..=1i32 {
            let mut args = [
                (&mut p as *mut Handle).cast(),
                (&mut rank as *mut i32).cast(),
                (&mut size as *mut i32).cast(),
                (&mut step as *mut i32).cast(),
                (&mut update as *mut i32).cast(),
            ];
            assert_eq!(
                cuLaunchKernel(
                    f,
                    (96 + 4 * state[decoder::CONFIG] as u32).div_ceil(128),
                    1,
                    1,
                    128,
                    1,
                    1,
                    0,
                    null_mut(),
                    args.as_mut_ptr(),
                    null_mut()
                ),
                0
            );
            if update == 0 && size > 1 {
                let grad = p.cast::<f32>().add(decoder::STATE).cast();
                assert_eq!(
                    ncclAllReduce(grad, grad, decoder::PARAMS + 1, 7, 0, comm, null_mut()),
                    0
                );
            }
        }
    }
    assert_eq!(cudaMemcpy(state.as_mut_ptr().cast(), p, bytes, 2), 0);
    assert_eq!(cudaFree(p), 0);
    assert_eq!(cuModuleUnload(module), 0);
    state.drain(decoder::STATE..decoder::CONFIG + 259);
    Ok(state)
}

// Keep the prompt projections in device memory for this SSH stream.
unsafe fn generate(compact: bool) -> std::io::Result<()> {
    let mut p = null_mut();
    let bytes = decoder::WORDS * 4;
    assert_eq!(cudaMalloc(&mut p, bytes), 0);
    let mut module = null_mut();
    let mut f = null_mut();
    let path = std::env::current_exe()?.with_file_name("decoder.ptx");
    let path = std::ffi::CString::new(path.as_os_str().as_encoded_bytes()).unwrap();
    assert_eq!(cuModuleLoad(&mut module, path.as_ptr().cast()), 0);
    assert_eq!(
        cuModuleGetFunction(&mut f, module, c"generate".as_ptr().cast()),
        0
    );

    let mut previous = Vec::new();
    let mut input = std::io::stdin().lock();
    let mut output = std::io::stdout().lock();
    loop {
        let Some(packet) = stream::read(&mut input, if compact { &previous } else { &[] })? else {
            break;
        };
        let data: Vec<_> = packet
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect();
        let cfg = &data[decoder::PARAMS..];
        let count = cfg[4] as usize;
        assert!(
            [1., 2., 4.].contains(&cfg[0])
                && (1.0..=288.).contains(&cfg[2])
                && (1.0..=4096.).contains(&cfg[3])
                && (1..=128).contains(&count)
        );
        assert!(cfg[5..].iter().all(|&x| x >= 0. && x < cfg[2]));
        // Output length does not affect the prefill.
        let key = (decoder::PARAMS + 4) * 4;
        let hit = !previous.is_empty()
            && previous[..key] == packet[..key]
            && previous[key + 4..] == packet[key + 4..];
        let flag = if hit { 1f32 } else { 0f32 };
        assert_eq!(cudaMemcpy(p, data.as_ptr().cast(), packet.len(), 1), 0);
        previous = packet;
        assert_eq!(
            cudaMemcpy(
                p.cast::<f32>().add(decoder::OUTPUT + 128).cast(),
                (&flag as *const f32).cast(),
                4,
                1
            ),
            0
        );
        let started = std::time::Instant::now();
        let mut args = [(&mut p as *mut Handle).cast()];
        assert_eq!(
            cuLaunchKernel(
                f,
                1,
                1,
                1,
                128,
                1,
                1,
                0,
                null_mut(),
                args.as_mut_ptr(),
                null_mut()
            ),
            0
        );
        let mut ids = vec![0f32; count];
        assert_eq!(
            cudaMemcpy(
                ids.as_mut_ptr().cast(),
                p.cast::<f32>().add(decoder::OUTPUT).cast(),
                count * 4,
                2
            ),
            0
        );

        let micros = started.elapsed().as_micros() as u64;
        let (mut free, mut total) = (0, 0);
        assert_eq!(cudaMemGetInfo(&mut free, &mut total), 0);
        let mut response = Vec::with_capacity(40 + count * 4);
        for value in [hit as u64, micros, free as u64, total as u64, bytes as u64] {
            response.extend(value.to_le_bytes());
        }
        for id in ids {
            response.extend((id as u32).to_le_bytes());
        }
        output.write_all(&response)?;
        output.flush()?;
    }
    assert_eq!(cuModuleUnload(module), 0);
    assert_eq!(cudaFree(p), 0);
    Ok(())
}

// Each collective and kernel uses the default stream. Each stage reduces
// disjoint activation channels. Model weights stay on their owning rank.
unsafe fn tensor_decode(
    mut input: impl Read,
    mut output: impl Write,
    id: Id,
    rank: i32,
    size: i32,
    count: usize,
) -> std::io::Result<()> {
    use decoder::tensor::*;
    let columns = range(4, rank as usize, size as usize);
    let row_start = rows(columns.len());
    let mut packet = Vec::new();
    input
        .by_ref()
        .take(((row_start + 4 * 288) * 4 + 1) as u64)
        .read_to_end(&mut packet)?;
    assert!(packet.len() >= row_start * 4 && packet.len() % 4 == 0);
    let data: Vec<_> = packet
        .as_chunks::<4>()
        .0
        .iter()
        .map(|v| f32::from_le_bytes(*v))
        .collect();
    assert!(data.iter().all(|v| v.is_finite()));
    let vocab = data[2] as usize;
    let len = data[3] as usize;
    assert!([1., 2., 4.].contains(&data[0]) && [0., 1.].contains(&data[1]));
    assert!((size as usize..=288).contains(&vocab) && (1..=4096).contains(&len));
    let owned = range(vocab, rank as usize, size as usize);
    assert_eq!(&data[6..8], &[columns.start as f32, columns.end as f32]);
    assert_eq!(&data[4..6], &[owned.start as f32, owned.end as f32]);
    assert_eq!(data.len(), row_start + 4 * owned.len());
    assert!(data[INPUT..WEIGHTS]
        .iter()
        .all(|&v| v >= 0. && v < vocab as f32 && v.fract() == 0.));
    let mut comm = null_mut();
    assert_eq!(ncclCommInitRank(&mut comm, size, id, rank), 0);
    let mut p = null_mut();
    assert_eq!(cudaMalloc(&mut p, (PACKET + data.len()) * 4), 0);
    let state = p.cast::<f32>();
    assert_eq!(
        cudaMemcpy(
            state.add(PACKET).cast(),
            data.as_ptr().cast(),
            packet.len(),
            1
        ),
        0
    );
    let mut module = null_mut();
    let path = std::env::current_exe()?.with_file_name("decoder.ptx");
    let path = std::ffi::CString::new(path.as_os_str().as_encoded_bytes()).unwrap();
    assert_eq!(cuModuleLoad(&mut module, path.as_ptr().cast()), 0);
    let mut kernels = [null_mut(); 8];
    for (f, name) in kernels.iter_mut().zip([
        c"tp_embed",
        c"tp_qkv",
        c"tp_attention",
        c"tp_dense",
        c"tp_dense",
        c"tp_dense",
        c"tp_scores",
        c"tp_pick",
    ]) {
        assert_eq!(cuModuleGetFunction(f, module, name.as_ptr().cast()), 0);
    }
    for step in 0..count as u32 {
        let n = if step == 0 { len.min(128) } else { 1 };
        for (i, f) in kernels.iter().enumerate() {
            let mut argument = if (3..=5).contains(&i) { i as u32 } else { step };
            let mut args = [
                (&mut p as *mut Handle).cast(),
                (&mut argument as *mut u32).cast(),
            ];
            assert_eq!(
                cuLaunchKernel(
                    *f,
                    1,
                    1,
                    1,
                    128,
                    1,
                    1,
                    0,
                    null_mut(),
                    args.as_mut_ptr(),
                    null_mut()
                ),
                0
            );
            if i < 7 {
                let (offset, words) = match i {
                    0 => (EMBED, 4 * n),
                    1 => (QKV, 12 * n),
                    2..=5 => (ATTENTION + 4 * (i - 2), 4),
                    _ => (SCORES, vocab),
                };
                let ptr = state.add(offset).cast();
                assert_eq!(ncclAllReduce(ptr, ptr, words, 7, 0, comm, null_mut()), 0);
            }
        }
    }
    let mut ids = vec![0f32; count];
    assert_eq!(
        cudaMemcpy(
            ids.as_mut_ptr().cast(),
            state.add(OUTPUT).cast(),
            count * 4,
            2
        ),
        0
    );
    assert_eq!(ncclCommDestroy(comm), 0);
    assert_eq!(cuModuleUnload(module), 0);
    assert_eq!(cudaFree(p), 0);
    for id in ids {
        assert!(id >= 0. && id < vocab as f32 && id.fract() == 0.);
        output.write_all(&(id as u32).to_le_bytes())?;
    }
    Ok(())
}
