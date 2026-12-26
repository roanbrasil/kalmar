//! Run on a trusted coordinator with SSH access to the specified CUDA workers.
use kalmar_tensor::{
    nn::{
        fit::{Options, Schedule, Target},
        Params, TrainingState,
    },
    Tensor,
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let nodes = std::env::args()
        .skip(1)
        .map(|s| {
            let (host, nic) = s.split_once(':').ok_or("expected ssh-alias:interface")?;
            Ok::<_, &str>((host.to_owned(), nic.to_owned()))
        })
        .collect::<Result<Vec<_>, _>>()?;
    if nodes.len() < 2 {
        return Err("provide at least two ssh-alias:interface arguments".into());
    }
    let mut p = Params::new(42);
    p.add_uniform(vec![2, 4], 0.4);
    p.add_uniform(vec![4, 1], 0.4);
    let mut model = TrainingState::resume(None, p, 0.01)?;
    let x = Tensor::from_vec(vec![5, 2], vec![1., 0., 0., 1., 1., 1., 2., 1., 1., 2.])?;
    let y = Tensor::from_vec(vec![5, 1], vec![2., 1., 3., 5., 4.])?;
    let options = Options {
        epochs: 2,
        batch: 5,
        clip_norm: Some(1.),
        schedule: Schedule::Constant(0.01),
        ..Options::default()
    };
    println!("NCCL · {} ranks · {} epochs", nodes.len(), options.epochs);
    let report = model.fit_dense(&Target::Nccl(nodes), &x, &y, &options)?;
    println!(
        "MSE {:?} · {} steps · {:?}",
        model.losses(),
        model.steps(),
        report
    );
    Ok(())
}
