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
