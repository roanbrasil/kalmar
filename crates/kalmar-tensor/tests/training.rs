use kalmar_tensor::nn::{Mlp, Optimizer, Params, TrainingState};
use kalmar_tensor::{autograd::Tape, Tensor};

#[test]
fn exact_adamw_resume() {
    let mut params = Params::new(42);
    let net = Mlp::new(&mut params, &[2, 16, 2]).unwrap();
    let mut continuous = TrainingState::resume(None, params.clone(), 0.05).unwrap();
    if let Optimizer::Adam(a) = &mut continuous.optimizer {
        a.weight_decay = 0.01;
        a.beta1 = 0.8;
    }
    let train = |state: &mut TrainingState| {
        for _ in 0..10 {
            let mut tape = Tape::with_params(&state.params);
            let input = tape.constant(Tensor::ones(vec![1, 2]));
            let logits = net.forward(&mut tape, input).unwrap();
            let error = tape.cross_entropy(logits, &[0]).unwrap();
            let loss = tape.value(error).data()[0];
            let gradients = tape.backward(error).unwrap();
            state
                .optimizer
                .apply(&mut state.params, &gradients)
                .unwrap();
            state.finish_epoch(loss).unwrap();
        }
    };
    train(&mut continuous);
    let saved = continuous.checkpoint_hex().unwrap();
    let restore = || TrainingState::from_checkpoint_hex(&saved).unwrap();
    let mut resumed = TrainingState::resume(Some(restore()), params, 0.001).unwrap();
    train(&mut continuous);
    train(&mut resumed);
    assert_eq!(resumed.epochs(), 20);
    assert_eq!(
        resumed.checkpoint_hex().unwrap(),
        continuous.checkpoint_hex().unwrap()
    );
    assert!(TrainingState::resume(Some(restore()), Params::new(42), 0.05).is_err());
    assert!(TrainingState::from_checkpoint_hex(&saved[..saved.len() - 16]).is_err());
    assert!(TrainingState::from_checkpoint_hex(&(saved.clone() + "0")).is_err());
    let mut corrupt = saved;
    corrupt.replace_range(36..52, "ffffffffffffffff");
    assert!(TrainingState::from_checkpoint_hex(&corrupt).is_err());
}

#[test]
fn binary_large_linear_resume() {
    use kalmar_tensor::execution::Engine;
    let path = std::env::temp_dir().join(format!("kalmar-{}.adam", std::process::id()));
    let mut params = Params::new(42);
    params.add_uniform(vec![256, 256], 0.01);
    let mut state = TrainingState::resume(None, params, 0.001).unwrap();
    let x = Tensor::ones(vec![2, 256]);
    let y = x.clone();
    state.linear_epoch(Engine::Cpu, &x, &y).unwrap();
    assert!(state.checkpoint_hex().is_err());
    state.save_binary(&path).unwrap();
    let len = path.metadata().unwrap().len();
    assert!(len > 1024 * 1024);
    assert!(TrainingState::load_binary(&path, len - 1).is_err());
    let mut restored = TrainingState::load_binary(&path, len).unwrap();
    for s in [&mut state, &mut restored] {
        s.linear_epoch(Engine::Cpu, &x, &y).unwrap();
        s.save_binary(&path).unwrap();
    }
    assert_eq!(state.losses(), restored.losses());
    let bytes = std::fs::read(&path).unwrap();
    state.save_binary(&path).unwrap();
    assert_eq!(bytes, std::fs::read(&path).unwrap());
    std::fs::write(&path, &bytes[..bytes.len() - 1]).unwrap();
    assert!(TrainingState::load_binary(&path, len).is_err());
    std::fs::remove_file(path).unwrap();
}

#[test]
fn dense_epochs_learn_and_reject_mismatched_targets_atomically() {
    use kalmar_tensor::execution::Engine;
    let mut params = Params::new(42);
    params.add_uniform(vec![2, 16], 0.5);
    params.add_uniform(vec![16, 8], 0.5);
    params.add_uniform(vec![8, 1], 0.5);
    let mut state = TrainingState::resume(None, params, 0.03).unwrap();
    let x = Tensor::from_vec(vec![4, 2], vec![1., 0., 0., 1., 1., 1., 2., 1.]).unwrap();
    let y = Tensor::from_vec(vec![4, 1], vec![2., 1., 3., 5.]).unwrap();
    for _ in 0..50 {
        state.dense_epoch(Engine::Cpu, &x, &y).unwrap();
    }
    assert_eq!(state.steps(), 50);
    assert!(state.losses()[49] < state.losses()[0] * 0.05);
    let saved = state.checkpoint_hex().unwrap();
    assert!(state.dense_epoch(Engine::Cpu, &x, &x).is_err());
    assert_eq!(state.checkpoint_hex().unwrap(), saved);
}

#[test]
fn dense_block_matches_single_steps_and_rejects_bad_limits() {
    use kalmar_tensor::execution::Engine;
    let mut p = Params::new(42);
    p.add_uniform(vec![2, 8], 0.5);
    p.add_uniform(vec![8, 1], 0.5);
    let x = Tensor::ones(vec![4, 2]);
    let y = Tensor::ones(vec![4, 1]);
    let mut block = TrainingState::resume(None, p, 0.03).unwrap();
    let mut steps = block.clone();
    block.dense_epochs(Engine::Cpu, &x, &y, 5).unwrap();
    for _ in 0..5 {
        steps.dense_epoch(Engine::Cpu, &x, &y).unwrap();
    }
    let expected = steps.checkpoint_hex().unwrap();
    for n in [0, 1025] {
        assert!(block.dense_epochs(Engine::Cuda(0), &x, &y, n).is_err());
    }
    assert!(block.dense_epochs(Engine::Cuda(0), &x, &x, 1).is_err());
    assert_eq!(block.checkpoint_hex().unwrap(), expected);
}

#[test]
fn partial_batch_counts_steps_and_weights_loss() {
    use kalmar_tensor::execution::{Engine, Precision};
    let mut p = Params::new(42);
    p.add(Tensor::zeros(vec![1, 1]));
    let mut state = TrainingState::resume(None, p, 0.01).unwrap();
    let x = Tensor::zeros(vec![3, 1]);
    let y = Tensor::from_vec(vec![3, 1], vec![1., 1., 4.]).unwrap();
    state
        .dense_batches(Engine::Cpu, &x, &y, 2, 2, Precision::F32)
        .unwrap();
    assert_eq!(state.steps(), 4);
    assert_eq!(state.losses(), &[6., 6.]);
    let saved = state.checkpoint_hex().unwrap();
    for (batch, precision) in [
        (0, Precision::F32),
        (4, Precision::F32),
        (2, Precision::F16),
        (2, Precision::Int8),
    ] {
        assert!(state
            .dense_batches(Engine::Cpu, &x, &y, 1, batch, precision)
            .is_err());
    }
    assert_eq!(state.checkpoint_hex().unwrap(), saved);
}
