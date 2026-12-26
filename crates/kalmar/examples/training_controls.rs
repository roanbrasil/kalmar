//! Five rows, two mini-batches, one Adam update per epoch.
use kalmar::tensor::{
    execution::Engine,
    nn::{
        fit::{Options, Schedule, Target},
        Params, TrainingState,
    },
    Tensor,
};

fn main() -> kalmar::core::Result<()> {
    let mut params = Params::new(42);
    params.add_uniform(vec![2, 4], 0.4);
    params.add_uniform(vec![4, 1], 0.4);
    let x = Tensor::from_vec(vec![5, 2], vec![1., 0., 0., 1., 1., 1., 2., 1., 1., 2.])?;
    let y = Tensor::from_vec(vec![5, 1], vec![2., 1., 3., 5., 4.])?;
    let mut model = TrainingState::resume(None, params, 0.03)?;
    let options = Options {
        epochs: 20,
        batch: 3,
        accumulate: 2,
        clip_norm: Some(0.5),
        schedule: Schedule::Cosine {
            initial: 0.03,
            minimum: 0.001,
            duration: 19,
        },
        ..Options::default()
    };
    let report = model.fit_dense(&Target::Local(Engine::Cpu), &x, &y, &options)?;
    println!(
        "{} updates, {} clipped, MSE {:.5} to {:.5}",
        model.steps(),
        report.clipped,
        model.losses()[0],
        model.losses()[19]
    );
    assert_eq!(model.steps(), 20);
    assert!(model.losses()[19] < model.losses()[0]);
    Ok(())
}
