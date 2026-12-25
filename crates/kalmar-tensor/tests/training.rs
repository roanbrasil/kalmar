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
