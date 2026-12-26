use kalmar_tensor::{
    execution::{Engine, Precision},
    nn::{fit::*, Params, TrainingState},
    Tensor,
};
fn sample() -> (TrainingState, Tensor, Tensor) {
    let mut p = Params::new(42);
    p.add_uniform(vec![2, 4], 0.4);
    p.add_uniform(vec![4, 1], 0.4);
    (
        TrainingState::resume(None, p, 0.01).unwrap(),
        Tensor::from_vec(vec![5, 2], vec![1., 0., 0., 1., 1., 1., 2., 1., 1., 2.]).unwrap(),
        Tensor::from_vec(vec![5, 1], vec![2., 1., 3., 5., 4.]).unwrap(),
    )
}
#[test]
fn controls() {
    let (mut model, x, y) = sample();
    let o = Options {
        epochs: 10,
        batch: 2,
        accumulate: 2,
        clip_norm: Some(0.1),
        initial_scale: 65536.,
        growth_interval: 2,
        precision: Precision::F16,
        schedule: Schedule::Step {
            initial: 0.01,
            every: 2,
            factor: 0.5,
        },
        early_stop: Some((2, 100.)),
    };
    let report = model
        .fit_dense(&Target::Local(Engine::Cpu), &x, &y, &o)
        .unwrap();
    assert_eq!(model.steps(), 6);
    assert_eq!(report.rates, [0.01, 0.01, 0.005]);
    assert!(report.stopped && report.retries > 0 && report.clipped == 6);
    let saved = model.checkpoint_hex().unwrap();
    assert!(model
        .fit_dense(
            &Target::Local(Engine::Cpu),
            &x,
            &y,
            &Options { batch: 0, ..o }
        )
        .is_err());
    assert_eq!(model.checkpoint_hex().unwrap(), saved);
}
fn compare(target: Target) {
    let (mut model, x, y) = sample();
    let mut cpu = model.clone();
    let o = Options {
        epochs: 2,
        batch: 3,
        accumulate: 2,
        schedule: Schedule::Cosine {
            initial: 0.01,
            minimum: 0.001,
            duration: 2,
        },
        ..Default::default()
    };
    let r = model.fit_dense(&target, &x, &y, &o).unwrap();
    cpu.fit_dense(
        &Target::Local(Engine::Cpu),
        &x,
        &y,
        &Options { batch: 5, ..o },
    )
    .unwrap();
    println!(
        "losses {:?} reference {:?} rates {:?}",
        model.losses(),
        cpu.losses(),
        r.rates
    );
    assert_eq!(model.steps(), 2);
    assert!((r.rates[1] - 0.0055).abs() < 1e-10);
    for (a, b) in model.losses().iter().zip(cpu.losses()) {
        assert!((a - b).abs() < 1e-5);
    }
}
#[test]
fn uneven_accumulation() {
    compare(Target::Local(Engine::Cpu));
}
#[test]
#[ignore = "two SSH CUDA hosts and NCCL rank helpers"]
fn nccl_sparks() {
    let nodes = (1..=2)
        .map(|i| {
            (
                std::env::var(format!("KALMAR_SPARK{i}")).unwrap(),
                std::env::var(format!("KALMAR_NIC{i}")).unwrap(),
            )
        })
        .collect();
    compare(Target::Nccl(nodes));
}

#[test]
#[ignore = "local CUDA compute worker"]
fn cuda_controls() {
    let (mut model, x, y) = sample();
    let options = Options {
        epochs: 2,
        batch: 5,
        precision: Precision::F16,
        initial_scale: 131072.,
        growth_interval: 2,
        clip_norm: Some(0.5),
        schedule: Schedule::Constant(0.01),
        ..Default::default()
    };
    let r = model
        .fit_dense(&Target::Local(Engine::Cuda(0)), &x, &y, &options)
        .unwrap();
    println!("{:?} {:?}", model.losses(), r);
    assert!(r.retries > 0 && r.clipped == 2 && model.losses()[1] < model.losses()[0]);
}
