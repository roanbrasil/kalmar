//! Verification harness. Never accept unchecked dimensions or device pointers.
mod dense;
mod protocol;
use cudarc::{
    driver::{
        sys::CUevent_flags, CudaContext, CudaModule, CudaStream, LaunchConfig, PushKernelArg,
    },
    nvrtc::Ptx,
};
use std::{error::Error, sync::Arc, time::Instant};
type Result<T> = std::result::Result<T, Box<dyn Error>>;
type Shape = (u32, u32, u32);
struct Gpu {
    benchmark: bool,
    stream: Arc<CudaStream>,
    module: Arc<CudaModule>,
}
fn check(name: &str, got: &[f32], want: &[f32]) {
    assert_eq!(got.len(), want.len());
    let mut err = 0f32;
    for (i, (&x, &y)) in got.iter().zip(want).enumerate() {
        let d = (x - y).abs();
        assert!(d <= 0.001 * (1. + y.abs()), "{name}[{i}] {x} != {y}");
        err = err.max(d);
    }
    println!("{name} · {} valores · erro máx. {err:.6}", got.len());
}
fn cfg(grid: Shape, block: Shape, bytes: u32) -> LaunchConfig {
    LaunchConfig {
        grid_dim: grid,
        block_dim: block,
        shared_mem_bytes: bytes,
    }
}
impl Gpu {
    fn open(id: usize) -> Result<Self> {
        let context = CudaContext::new(id)?;
        eprintln!("GPU {id} · {}", context.name()?);
        let module = context.load_module(Ptx::from_file(
            std::env::current_exe()?.with_file_name("kalmar.ptx"),
        ))?;
        Ok(Self {
            benchmark: true,
            stream: context.default_stream(),
            module,
        })
    }
    fn run(
        &self,
        kernel: &str,
        config: LaunchConfig,
        inputs: (&[f32], &[f32]),
        initial: &[f32],
        args: [u32; 4],
    ) -> Result<Vec<f32>> {
        let stream = &self.stream;
        let f = self.module.load_function(kernel)?;
        let upload = Instant::now();
        let a = stream.clone_htod(inputs.0)?;
        let b = stream.clone_htod(inputs.1)?;
        let mut c = stream.clone_htod(initial)?;
        stream.synchronize()?;
        let copy = upload.elapsed();
        let iterations = if self.benchmark && matches!(kernel, "gemm" | "tiled") {
            10
        } else {
            1
        };
        let start = stream.record_event(Some(CUevent_flags::CU_EVENT_DEFAULT))?;
        for _ in 0..iterations {
            let mut call = stream.launch_builder(&f);
            call.arg(&a).arg(&b).arg(&mut c);
            for x in &args {
                call.arg(x);
            }
            // All entry points take three device arrays and four u32 arguments.
            // Only the bounded workloads below choose the array layouts and launch geometry.
            unsafe { call.launch(config) }?;
        }
        let stop = stream.record_event(Some(CUevent_flags::CU_EVENT_DEFAULT))?;
        let ms = start.elapsed_ms(&stop)? / iterations as f32;
        let now = Instant::now();
        let result = stream.clone_dtoh(&c)?;
        stream.synchronize()?;
        if iterations > 1 {
            let [m, n, k, _] = args;
            let ops = 2. * m as f64 * n as f64 * k as f64 * config.grid_dim.2 as f64;
            let bytes = 4 * (inputs.0.len() + inputs.1.len() + initial.len());
            println!(
                "{kernel} · grid {:?}, bloco {:?}, memória compartilhada {} B",
                config.grid_dim, config.block_dim, config.shared_mem_bytes
            );
            println!("H→D + alocação {:?} | D→H {:?} | kernel {ms:.5} ms | {:.2} GFLOP/s | {:.2} GB/s úteis",copy,now.elapsed(),ops/(ms as f64*1e6),bytes as f64/(ms as f64*1e6));
        }
        Ok(result)
    }
    fn pattern(&self, a: &[f32], b: &[f32], c: &[f32], args: [u32; 4]) -> Result<Vec<f32>> {
        self.run(
            "patterns",
            cfg((args[0].div_ceil(256), 1, 1), (256, 1, 1), 0),
            (a, b),
            c,
            args,
        )
    }
    fn matrix(&self, m: usize, batch: usize) -> Result<()> {
        self.matrix_shard(m, batch, 0)
    }
    fn matrix_shard(&self, m: usize, batch: usize, first: usize) -> Result<()> {
        use cudarc::cublas::{sys::cublasOperation_t::CUBLAS_OP_N, CudaBlas, Gemm, GemmConfig};
        let n = m + 2;
        let k = m + 1;
        let values = |len: usize| {
            (0..len)
                .map(|i| ((i + first) % 9) as f32 - 4.)
                .collect::<Vec<_>>()
        };
        let a = values(m * k * batch);
        let b = values(k * n * batch);
        let mut reference = vec![0.; batch * m * n];
        for z in 0..batch {
            for i in 0..m {
                for h in 0..k {
                    let v = a[(z * m + i) * k + h];
                    for j in 0..n {
                        reference[(z * m + i) * n + j] += v * b[(z * k + h) * n + j];
                    }
                }
            }
        }
        let blank = vec![0.; reference.len()];
        for (name, width, smem) in [("gemm", 16, 0), ("tiled", 32, 3136)] {
            let grid = (
                n.div_ceil(width) as u32,
                m.div_ceil(16) as u32,
                batch as u32,
            );
            let out = self.run(
                name,
                cfg(grid, (16, 16, 1), smem),
                (&a, &b),
                &blank,
                [m as u32, n as u32, k as u32, 0],
            )?;
            check(name, &out, &reference);
        }
        let blas = CudaBlas::new(self.stream.clone())?;
        let ad = self.stream.clone_htod(&a[..m * k])?;
        let bd = self.stream.clone_htod(&b[..k * n])?;
        let mut cd = self.stream.alloc_zeros::<f32>(m * n)?;
        let config = GemmConfig {
            transa: CUBLAS_OP_N,
            transb: CUBLAS_OP_N,
            m: n as i32,
            n: m as i32,
            k: k as i32,
            lda: n as i32,
            ldb: k as i32,
            ldc: n as i32,
            alpha: 1.,
            beta: 0.,
        };
        // Row-major C = AB is column-major C^T = B^T A^T. Compare the first batch.
        unsafe { blas.gemm(config, &bd, &ad, &mut cd) }?;
        check(
            "cuBLAS SGEMM",
            &self.stream.clone_dtoh(&cd)?,
            &reference[..m * n],
        );
        Ok(())
    }
    fn scans(&self, n: usize) -> Result<()> {
        let x: Vec<_> = (0..n).map(|i| (i % 7) as f32 - 2.).collect();
        let mut sum = 0.;
        let prefix: Vec<_> = x
            .iter()
            .map(|a| {
                sum += a;
                sum
            })
            .collect();
        let block = cfg((1, 1, 1), (256, 1, 1), 2048);
        for (mode, name) in ["Kogge–Stone", "Double buffering", "Warp shuffle"]
            .iter()
            .enumerate()
        {
            let scan = self.run(
                "scan",
                block,
                (&x, &x),
                &vec![0.; n],
                [n as u32, mode as u32, 0, 0],
            )?;
            check(name, &scan, &prefix);
        }
        check(
            "Redução",
            &self.run("reduce", block, (&x, &x), &[0.], [n as u32, 0, 0, 0])?,
            &[sum],
        );
        let flags: Vec<_> = x.iter().map(|&v| if v > 0. { 1. } else { 0. }).collect();
        let positions = self.run(
            "scan",
            block,
            (&flags, &x),
            &vec![0.; n],
            [n as u32, 2, 0, 0],
        )?;
        let compact = self.pattern(&x, &positions, &vec![0.; n], [n as u32, 7, 0, 0])?;
        let filtered: Vec<_> = x.into_iter().filter(|v| *v > 0.).collect();
        check("Filtro estável", &compact[..filtered.len()], &filtered);
        Ok(())
    }
    fn sparse(&self) -> Result<()> {
        let x = [2., 3., 4.];
        let blank = [0.; 4];
        let coo = [0., 0., 2., 3., 3., 0., 2., 1., 0., 0., 2., 1., 4., 1., 2.];
        let csr = [0., 2., 2., 3., 5., 0., 2., 1., 0., 0., 2., 1., 4., 1., 2.];
        let expected = [8., 0., 12., 6.];
        check(
            "SpMV · COO + atomicAdd",
            &self.pattern(&coo, &x, &blank, [5, 1, 0, 0])?,
            &expected,
        );
        check(
            "SpMV · CSR",
            &self.pattern(&csr, &x, &blank, [4, 2, 5, 0])?,
            &expected,
        );
        Ok(())
    }
    fn algorithms(&self) -> Result<()> {
        let x = [3., 1., 0., 2., 1., 0., 3., 0.];
        let b = [0.];
        check(
            "Histograma",
            &self.pattern(&x, &b, &[0.; 4], [8, 0, 0, 0])?,
            &[3., 2., 1., 2.],
        );
        let mut y = x.to_vec();
        for k in [2, 4, 8] {
            let mut step = k / 2;
            while step > 0 {
                y = self.pattern(&x, &b, &y, [8, 5, k, step])?;
                step /= 2;
            }
        }
        let mut sorted = x;
        sorted.sort_by(f32::total_cmp);
        check("Bitonic sort", &y, &sorted);
        check(
            "Merge",
            &self.pattern(&[0., 1., 2., 3.], &[0., 0., 1., 3.], &[0.; 8], [8, 6, 4, 0])?,
            &sorted,
        );
        let mut frontier = vec![0., -1., -1., -1., -1.];
        let mut graph = vec![0.; 25];
        for (i, j) in [(0, 1), (0, 2), (1, 3), (2, 3), (3, 0)] {
            graph[5 * i + j] = 1.;
        }
        for d in 0..4 {
            frontier = self.pattern(&graph, &frontier, &[0.; 5], [5, 9, 0, d])?;
        }
        check(
            "BFS · ciclo e vértice isolado",
            &frontier,
            &[0., 1., 1., 2., -1.],
        );
        let mut lcs = vec![0.; 20];
        for d in 2..=7 {
            lcs = self.pattern(&[1., 2., 3., 4.], &[1., 3., 4.], &lcs, [4, 8, 3, d])?;
        }
        check("LCS · wavefront", &lcs[19..], &[3.]);
        Ok(())
    }
    fn fields(&self) -> Result<()> {
        check(
            "Convolução",
            &self.pattern(&[1., 2., 3., 4.], &[1., 2., 3.], &[0.; 4], [4, 3, 0, 0])?,
            &[4., 10., 16., 17.],
        );
        check(
            "Stencil 2D",
            &self.pattern(&[1.; 9], &[0.], &[0.; 9], [9, 4, 3, 0])?,
            &[-2., -1., -2., -1., 0., -1., -2., -1., -2.],
        );
        let expected: Vec<_> = (0..35)
            .map(|i| {
                let x = (i % 7) as f32;
                let y = (i / 7) as f32;
                1. / (x * x + y * y + 0.25).sqrt()
                    - 1. / ((x - 6.).powi(2) + (y - 4.).powi(2) + 0.25).sqrt()
            })
            .collect();
        let map = self.pattern(&[0., 0., 1., 6., 4., -1.], &[0.], &[0.; 35], [35, 10, 7, 2])?;
        check("Potencial eletrostático · z=0.5", &map, &expected);
        println!(
            "@heat {}",
            serde_json::to_string(&map.chunks(7).collect::<Vec<_>>())?
        );
        Ok(())
    }
    fn cnn(&self) -> Result<()> {
        use cudarc::cudnn::{
            sys::{
                cudnnConvolutionMode_t::CUDNN_CROSS_CORRELATION,
                cudnnTensorFormat_t::CUDNN_TENSOR_NCHW,
            },
            ConvForward, Cudnn,
        };
        let d = Cudnn::new(self.stream.clone())?;
        let conv = d.create_conv2d::<f32>([0; 2], [1; 2], [1; 2], CUDNN_CROSS_CORRELATION)?;
        let x = d.create_4d_tensor::<f32>(CUDNN_TENSOR_NCHW, [1, 1, 4, 4])?;
        let w = d.create_4d_filter::<f32>(CUDNN_TENSOR_NCHW, [1, 1, 3, 3])?;
        let y = d.create_4d_tensor::<f32>(CUDNN_TENSOR_NCHW, [1, 1, 2, 2])?;
        let op = ConvForward {
            conv: &conv,
            x: &x,
            w: &w,
            y: &y,
        };
        let algo = op.pick_algorithm()?;
        let mut ws = self
            .stream
            .alloc_zeros::<u8>(op.get_workspace_size(algo)?.max(1))?;
        let image: Vec<f32> = (0..16).map(|v| v as f32 - 7.).collect();
        let ad = self.stream.clone_htod(&image)?;
        let wd = self.stream.clone_htod(&[1f32; 9])?;
        let mut cd = self.stream.alloc_zeros::<f32>(4)?;
        // NCHW 1x1x4x4 convolved by a 1x1x3x3 filter gives 1x1x2x2.
        unsafe { op.launch(algo, Some(&mut ws), (1., 0.), &ad, &wd, &mut cd) }?;
        let out = self.stream.clone_dtoh(&cd)?;
        check("cuDNN · Conv2D", &out, &[-18., -9., 18., 27.]);
        println!(
            "ReLU + max pool: {}",
            out.iter().copied().fold(0f32, f32::max)
        );
        Ok(())
    }
}
fn main() -> Result<()> {
    let command = std::env::args().nth(1).unwrap_or_else(|| "all".into());
    if command == "dense-v2" {
        return dense::serve();
    }
    if command == "int8" {
        return protocol::serve_int8(int8_gemm);
    }
    if matches!(
        command.as_str(),
        "adam" | "tensor" | "flash" | "fp16" | "bf16"
    ) {
        return protocol::serve(|op, id, m, k, n, a, b| {
            let mut gpu = Gpu::open(id)?;
            gpu.benchmark = false;
            if op == "adam" {
                let len = m * k;
                return gpu.run(
                    "adam",
                    cfg((len.div_ceil(256), 1, 1), (256, 1, 1), 0),
                    (a, b),
                    &vec![0.; 3 * len as usize],
                    [len, 0, 0, 0],
                );
            }
            if op == "fp16" || op == "bf16" {
                return gpu.mixed(op, [m, k, n], a, b);
            }
            if op == "flash" {
                let d = k / n;
                gpu.run(
                    "flash",
                    cfg((m, n, 1), (32, 1, 1), 128),
                    (a, b),
                    &vec![0.; (m * k) as usize],
                    [m, d, n, (1. / (d as f32).sqrt()).to_bits()],
                )
            } else {
                gpu.run(
                    "gemm",
                    cfg((n.div_ceil(16), m.div_ceil(16), 1), (16, 16, 1), 0),
                    (a, b),
                    &vec![0.; (m * n) as usize],
                    [m, n, k, 0],
                )
            }
        });
    }
    let n = std::env::args()
        .nth(2)
        .unwrap_or_else(|| "37".into())
        .parse::<usize>()?;
    if !(1..=256).contains(&n) {
        return Err("Size must be 1..256".into());
    }
    let gpu = Gpu::open(0)?;
    match command.as_str() {
        "gemm" => gpu.matrix(n, 1)?,
        "batch" => gpu.matrix(n, 3)?,
        "scan" => gpu.scans(n)?,
        "sparse" => gpu.sparse()?,
        "algorithms" => gpu.algorithms()?,
        "fields" => gpu.fields()?,
        "cnn" => gpu.cnn()?,
        "multi" => {
            let count = CudaContext::device_count()?;
            if count < 2 {
                return Err("Two visible GPUs required".into());
            }
            let handles: Vec<_> = (0..count)
                .map(|id| {
                    std::thread::spawn(move || {
                        Gpu::open(id as usize)
                            .and_then(|device| device.matrix_shard(n, 2, id as usize * 2))
                            .map_err(|e| e.to_string())
                    })
                })
                .collect();
            for job in handles {
                job.join().map_err(|_| "worker failed")??;
            }
        }
        "all" => {
            gpu.matrix(n, 3)?;
            gpu.scans(n)?;
            gpu.sparse()?;
            gpu.algorithms()?;
            gpu.fields()?;
            gpu.cnn()?;
        }
        _ => return Err("Unknown workload".into()),
    }
    Ok(())
}

impl Gpu {
    fn mixed(&self, op: &str, [m, k, n]: [u32; 3], a: &[f32], b: &[f32]) -> Result<Vec<f32>> {
        use cudarc::{
            cublas::{
                result,
                sys::{
                    cublasComputeType_t::CUBLAS_COMPUTE_32F, cublasGemmAlgo_t::CUBLAS_GEMM_DFALT,
                    cublasOperation_t::CUBLAS_OP_N, cudaDataType_t::*,
                },
                CudaBlas,
            },
            driver::{DevicePtr, DevicePtrMut},
        };
        let stream = &self.stream;
        let blas = CudaBlas::new(stream.clone())?;
        let ty = if op == "fp16" {
            CUDA_R_16F
        } else {
            CUDA_R_16BF
        };
        let encode = |xs: &[f32]| {
            xs.iter()
                .map(|&x| {
                    if op == "fp16" {
                        half::f16::from_f32(x).to_bits()
                    } else {
                        half::bf16::from_f32(x).to_bits()
                    }
                })
                .collect::<Vec<u16>>()
        };
        let ad = stream.clone_htod(&encode(a))?;
        let bd = stream.clone_htod(&encode(b))?;
        let mut cd = stream.alloc_zeros::<f32>((m * n) as usize)?;
        let (m, k, n) = (m as i32, k as i32, n as i32);
        {
            let (ap, _a) = ad.device_ptr(stream);
            let (bp, _b) = bd.device_ptr(stream);
            let (cp, _c) = cd.device_ptr_mut(stream);
            let (alpha, beta) = (1f32, 0f32);
            // SAFETY: protocol checks exact sizes, buffers live through launch. Column-major
            // transpose view of row-major B and A gives C transpose, with FP32 output.
            unsafe {
                result::gemm_ex(
                    *blas.handle(),
                    CUBLAS_OP_N,
                    CUBLAS_OP_N,
                    n,
                    m,
                    k,
                    (&alpha as *const f32).cast(),
                    bp as *const _,
                    ty,
                    n,
                    ap as *const _,
                    ty,
                    k,
                    (&beta as *const f32).cast(),
                    cp as *mut _,
                    CUDA_R_32F,
                    n,
                    CUBLAS_COMPUTE_32F,
                    CUBLAS_GEMM_DFALT,
                )
            }?;
        }
        Ok(stream.clone_dtoh(&cd)?)
    }
}

fn int8_gemm(id: usize, [m, k, n]: [u32; 3], a: &[i8], b: &[i8]) -> Result<Vec<i32>> {
    use cudarc::{
        cublas::{
            result,
            sys::{
                cublasComputeType_t::CUBLAS_COMPUTE_32I, cublasGemmAlgo_t::CUBLAS_GEMM_DFALT,
                cublasOperation_t::CUBLAS_OP_N, cudaDataType_t::*,
            },
            CudaBlas,
        },
        driver::{DevicePtr, DevicePtrMut},
    };
    let context = CudaContext::new(id)?;
    let stream = context.default_stream();
    let blas = CudaBlas::new(stream.clone())?;
    // cuBLAS integer GEMM requires 4-byte aligned row strides in both inputs.
    let (kp, np) = (k.next_multiple_of(4), n.next_multiple_of(4));
    let pad = |input: &[i8], width: u32, rows: u32, stride: u32, height: u32| {
        let mut data = vec![0i8; (stride * height) as usize];
        for (src, dst) in input
            .chunks_exact(width as usize)
            .take(rows as usize)
            .zip(data.chunks_exact_mut(stride as usize))
        {
            dst[..src.len()].copy_from_slice(src);
        }
        data
    };
    let ad = stream.clone_htod(&pad(a, k, m, kp, m))?;
    let bd = stream.clone_htod(&pad(b, n, k, np, kp))?;
    let mut cd = stream.alloc_zeros::<i32>((m * np) as usize)?;
    {
        let (ap, _a) = ad.device_ptr(&stream);
        let (bp, _b) = bd.device_ptr(&stream);
        let (cp, _c) = cd.device_ptr_mut(&stream);
        let (alpha, beta) = (1i32, 0i32);
        // SAFETY: exact dimensions are bounded by the worker protocol. Padded device
        // buffers store B^T, A^T and C^T in column-major order on the same stream.
        unsafe {
            result::gemm_ex(
                *blas.handle(),
                CUBLAS_OP_N,
                CUBLAS_OP_N,
                np as i32,
                m as i32,
                kp as i32,
                (&alpha as *const i32).cast(),
                bp as *const _,
                CUDA_R_8I,
                np as i32,
                ap as *const _,
                CUDA_R_8I,
                kp as i32,
                (&beta as *const i32).cast(),
                cp as *mut _,
                CUDA_R_32I,
                np as i32,
                CUBLAS_COMPUTE_32I,
                CUBLAS_GEMM_DFALT,
            )
        }?;
    }
    let out = stream.clone_dtoh(&cd)?;
    Ok(out
        .chunks_exact(np as usize)
        .flat_map(|r| r[..n as usize].iter().copied())
        .collect())
}
