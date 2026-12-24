use kalmar_tensor::{
    autograd::Tape,
    execution::{distributed, Engine, Precision},
    nn::{softmax, Adam, Optimizer, Params},
    transformer::{flash, Decoder},
    Tensor,
};
fn data(m: usize, n: usize, s: usize) -> Tensor {
    Tensor::from_vec(
        vec![m, n],
        (0..m * n)
            .map(|i| ((i * s + 2) % 23) as f64 / 7. - 1.)
            .collect(),
    )
    .unwrap()
}
fn close(a: &Tensor, b: &Tensor, tol: f64) {
    assert_eq!(a.shape(), b.shape());
    for (&x, &y) in a.data().iter().zip(b.data()) {
        assert!((x - y).abs() < tol, "{x} / {y}")
    }
}
fn products(workers: &[Engine]) {
    let (a, b) = (data(7, 13, 7), data(13, 5, 3));
    for (p, tol) in [
        (Precision::F32, 1e-5),
        (Precision::F16, 0.02),
        (Precision::BF16, 0.12),
        (Precision::Int8, 0.25),
    ] {
        let y = distributed(&a, &b, p, workers).unwrap();
        close(&y, &a.matmul(&b).unwrap(), tol);
        if matches!(p, Precision::Int8) {
            assert_eq!(y.data(), Engine::Cpu.matmul(&a, &b, p).unwrap().data());
        }
        close(&y, &Engine::Cpu.matmul(&a, &b, p).unwrap(), 1e-5);
    }
}
#[test]
fn mixed() {
    products(&[Engine::Simd, Engine::Cpu, Engine::Simd]);
    assert_eq!(
        Tensor::zeros(vec![5])
            .pack(Precision::Int8)
            .unwrap()
            .unpack(),
        [0.; 5]
    );
    assert!(Engine::Cpu
        .matmul(&Tensor::scalar(1.), &Tensor::scalar(1.), Precision::F32)
        .is_err());
    assert!(Engine::Cpu
        .matmul(
            &Tensor::ones(vec![1, 1]).scale(1e8),
            &Tensor::ones(vec![1, 1]),
            Precision::F16
        )
        .is_err());
}
fn attention(engine: Engine) {
    for t in [1, 31, 32, 33, 67] {
        let (q, k, v) = (data(t, 12, 7), data(t, 12, 3), data(t, 12, 11));
        let y = engine.flash(&q, &k, &v, 3).unwrap();
        for i in 0..t {
            for h in 0..3 {
                let at = |r: usize, l: usize| r * 12 + 4 * h + l;
                let scores: Vec<_> = (0..=i)
                    .map(|j| {
                        (0..4)
                            .map(|l| q.data()[at(i, l)] * k.data()[at(j, l)])
                            .sum::<f64>()
                            / 2.
                    })
                    .collect();
                let p = softmax(&scores).unwrap();
                for l in 0..4 {
                    let expected: f64 = p
                        .iter()
                        .enumerate()
                        .map(|(j, w)| w * v.data()[at(j, l)])
                        .sum();
                    assert!((expected - y.data()[at(i, l)]).abs() < 1e-5);
                }
            }
        }
    }
}
#[test]
fn causal() {
    attention(Engine::Cpu)
}
#[test]
fn gradients() {
    let mut inputs = [data(4, 4, 2), data(4, 4, 3), data(4, 4, 5)];
    let mut t = Tape::new();
    let vars = inputs.clone().map(|x| t.var(x));
    let [q, k, v] = vars;
    let y = t.flash(q, k, v, 2).unwrap();
    let loss = t.sum(y);
    let g = t.backward(loss).unwrap();
    for i in 0..3 {
        for j in 0..16 {
            let mut f = |eps| {
                let mut x = inputs[i].data().to_vec();
                x[j] += eps;
                let old =
                    std::mem::replace(&mut inputs[i], Tensor::from_vec(vec![4, 4], x).unwrap());
                let y = flash(&inputs[0], &inputs[1], &inputs[2], 2).unwrap().sum();
                inputs[i] = old;
                y
            };
            assert!(((f(1e-5) - f(-1e-5)) / 2e-5 - g.get(vars[i]).unwrap().data()[j]).abs() < 1e-7);
        }
    }
}
#[test]
fn learn() {
    let mut p = Params::new(42);
    let model = Decoder::new(&mut p, 4, 8, 8, 2).unwrap();
    let mut opt = Optimizer::Adam(Adam::new(p.numel(), 0.02));
    let tokens = [0, 1, 2, 3, 0, 1, 2, 3, 0];
    let mut loss = 0.;
    for _ in 0..50 {
        loss = model.train(&mut p, &mut opt, &tokens).unwrap();
    }
    assert!(loss < 0.05, "{loss}");
    assert_eq!(model.next(&p, &tokens[..3]).unwrap(), 3);
}
#[test]
#[ignore = "requires NVIDIA worker"]
fn gpu() {
    products(&[Engine::Cuda(0)]);
    attention(Engine::Cuda(0));
}
#[test]
#[ignore = "requires two NVIDIA devices"]
fn multi() {
    products(&[Engine::Cuda(0), Engine::Cuda(1)]);
}
#[test]
#[ignore = "requires ARM worker over SSH"]
fn remote() {
    products(&[
        Engine::Simd,
        Engine::Ssh(std::env::var("KALMAR_HOST").unwrap()),
    ]);
}
#[test]
fn repeated_embedding() {
    let mut t = Tape::new();
    let w = t.var(Tensor::ones(vec![3, 2]));
    assert!(t.embedding(w, &[3]).is_err());
    let x = t.embedding(w, &[2, 0, 2]).unwrap();
    let loss = t.sum(x);
    assert_eq!(
        t.backward(loss).unwrap().get(w).unwrap().data(),
        [1., 1., 0., 0., 2., 2.]
    );
}

#[test]
#[ignore = "requires NVIDIA and SSH workers"]
fn hybrid() {
    products(&[
        Engine::Simd,
        Engine::Cuda(0),
        Engine::Ssh(std::env::var("KALMAR_HOST").unwrap()),
    ]);
}

#[test]
#[ignore = "requires a configured wgpu adapter"]
fn portable() {
    products(&[Engine::Wgpu(0)]);
}
#[test]
#[ignore = "requires two SSH CUDA workers"]
fn sparks() {
    let devices = ["KALMAR_SPARK1", "KALMAR_SPARK2"]
        .map(|key| Engine::SshCuda(std::env::var(key).unwrap(), 0));
    products(&devices);
    for device in &devices {
        attention(device.clone());
    }
    if std::env::var_os("KALMAR_COMPUTE").is_some() {
        products(&[devices[0].clone(), devices[1].clone(), Engine::Cuda(0)]);
    }
}

#[test]
fn int8_exact_sums_before_rescaling() {
    use kalmar_tensor::execution::Packed;
    let k = 4096;
    let a = Tensor::from_vec(
        vec![3, k],
        [vec![127.; k], vec![-127.; k], vec![0.; k]].concat(),
    )
    .unwrap();
    let b = Tensor::from_vec(vec![k, 1], vec![127.; k]).unwrap();
    // The exact sum exceeds f32's consecutive-integer range.
    let expected = (127 * 127 * k) as f64;
    for workers in [&[Engine::Cpu][..], &[Engine::Simd, Engine::Cpu][..]] {
        let y = distributed(&a, &b, Precision::Int8, workers).unwrap();
        assert_eq!(y.data(), &[expected, -expected, 0.]);
    }
    let a = data(7, 13, 7);
    let b = data(13, 5, 3);
    let Packed::Int8 {
        values: x,
        scale: sx,
    } = a.pack(Precision::Int8).unwrap()
    else {
        panic!()
    };
    let Packed::Int8 {
        values: y,
        scale: sy,
    } = b.pack(Precision::Int8).unwrap()
    else {
        panic!()
    };
    let out = distributed(
        &a,
        &b,
        Precision::Int8,
        &[Engine::Cpu, Engine::Simd, Engine::Cpu],
    )
    .unwrap();
    for i in 0..7 {
        for j in 0..5 {
            let raw: i64 = (0..13)
                .map(|l| i64::from(x[i * 13 + l]) * i64::from(y[l * 5 + j]))
                .sum();
            assert_eq!(
                out.data()[i * 5 + j],
                raw as f64 * (f64::from(sx) * f64::from(sy))
            );
        }
    }
}
