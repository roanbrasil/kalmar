//! Fits the model named in the first argument on fixed data. Prints the best CPU time in
//! milliseconds and the numbers that `compare.py` checks against the reference library.

use std::time::Duration;

use cpu_time::ProcessTime;
use kalmar_core::{Estimator, Matrix, Predictor, ProbabilisticPredictor, Result};
use kalmar_ml::ensemble::GradientBoostingRegressor;
use kalmar_ml::supervised::{GaussianNB, KnnClassifier, Ridge};
use kalmar_ml::trees::{DecisionTreeClassifier, DecisionTreeRegressor, RandomForestClassifier};
use kalmar_ml::{LinearRegression, LogisticRegression};
use kalmar_tensor::autograd::Tape;
use kalmar_tensor::nn::{Adam, Mlp, Optimizer, Params};
use kalmar_tensor::Tensor;

/// Runs `f` for about half a second if the model is the selected one. CPU time leaves out the
/// time that the system gives to other programs, and the fastest run is the least disturbed.
fn measure<T>(name: &str, summary: impl Fn(T) -> Vec<f64>, mut f: impl FnMut() -> T) {
    if std::env::args().nth(1).as_deref() != Some(name) {
        return;
    }
    let start = ProcessTime::now();
    let (mut best, mut runs, mut last) = (Duration::MAX, 0, None);
    while runs < 3 || start.elapsed().as_secs_f64() < 0.5 {
        let run = ProcessTime::now();
        let result = std::hint::black_box(f());
        best = best.min(run.elapsed());
        runs += 1;
        last = Some(result);
    }
    let numbers: Vec<String> = summary(last.expect("at least one run"))
        .iter()
        .map(f64::to_string)
        .collect();
    println!("{} {}", best.as_secs_f64() * 1e3, numbers.join(" "));
}

/// `compare.py` builds the same values from the same formula.
fn features(rows: usize, cols: usize, offset: usize) -> Matrix {
    let multipliers = [
        7919, 27_644, 31_337, 48_611, 15_485, 60_013, 21_001, 39_916, 52_361, 11_113,
    ];
    let data = (0..rows)
        .flat_map(|r| {
            let value = move |m: usize| ((r + offset + 1) * m % 65_521) as f64 / 65_521.0;
            multipliers[..cols].iter().map(move |&m| value(m))
        })
        .collect();
    Matrix::new(rows, cols, data).expect("matching length")
}

fn accuracy(predicted: &[usize], labels: &[usize]) -> f64 {
    let hits = predicted.iter().zip(labels).filter(|(p, l)| p == l).count();
    hits as f64 / labels.len() as f64
}

fn main() -> Result<()> {
    let x = features(20_000, 10, 0);
    let query = features(1_000, 10, 30_000);
    let small_query = features(3, 10, 30_000);
    let target: Vec<f64> = (0..x.rows)
        .map(|r| 3.0 * x.row(r)[0] * x.row(r)[1] - 2.0 * x.row(r)[2] + x.row(r)[3])
        .collect();
    let classes = |x: &Matrix| -> Vec<usize> {
        (0..x.rows)
            .map(|r| {
                let row = x.row(r);
                usize::from(row[0] + row[1] > 1.0) + usize::from(row[2] > 0.7)
            })
            .collect()
    };
    let labels = classes(&x);

    let numbers = |v: Result<Vec<f64>>| v.expect("fit and predict");
    measure("LinearRegression", numbers, || {
        LinearRegression.fit(&x, &target)?.predict(&small_query)
    });
    measure("Ridge", numbers, || {
        Ridge::default().fit(&x, &target)?.predict(&small_query)
    });
    measure("LogisticRegression", numbers, || {
        let model = LogisticRegression::default().fit(&x, &labels)?;
        Ok(model.predict_proba(&small_query)?.concat())
    });
    measure("GaussianNB", numbers, || {
        let model = GaussianNB::default().fit(&x, &labels)?;
        Ok(model.predict_proba(&small_query)?.concat())
    });
    measure("KNeighborsClassifier", numbers, || {
        let model = KnnClassifier { k: 5 }.fit(&x, &labels)?;
        let p = model.predict_proba(&query)?;
        Ok((0..3).map(|c| p.iter().map(|row| row[c]).sum()).collect())
    });
    measure("DecisionTreeClassifier", numbers, || {
        let model = DecisionTreeClassifier {
            max_depth: 5,
            ..Default::default()
        }
        .fit(&x, &labels)?;
        Ok(model.predict_proba(&small_query)?.concat())
    });
    measure("DecisionTreeRegressor", numbers, || {
        let model = DecisionTreeRegressor {
            max_depth: 8,
            ..Default::default()
        }
        .fit(&x, &target)?;
        model.predict(&small_query)
    });
    measure("GradientBoostingRegressor", numbers, || {
        let model = GradientBoostingRegressor {
            n_estimators: 20,
            ..Default::default()
        }
        .fit(&x, &target)?;
        model.predict(&small_query)
    });
    let query_labels = classes(&query);
    measure("RandomForestClassifier", numbers, || {
        let model = RandomForestClassifier {
            n_estimators: 20,
            ..Default::default()
        }
        .fit(&x, &labels)?;
        Ok(vec![accuracy(&model.predict(&query)?, &query_labels)])
    });

    // 20 training steps of a 784-128-10 network on batches of 64.
    let pixels: Vec<f64> = (0..64 * 784)
        .map(|i| (i * 7919 % 1009) as f64 / 1009.0)
        .collect();
    let batch = Tensor::from_vec(vec![64, 784], pixels)?;
    let digits: Vec<usize> = (0..64).map(|i| i % 10).collect();
    let mut initial = Params::new(0);
    let network = Mlp::new(&mut initial, &[784, 128, 10])?;
    for layer in &network.layers {
        for (id, seed) in [(layer.weight, 1), (layer.bias, 2)] {
            let shape = initial.get(id).shape().to_vec();
            let values = (0..shape.iter().product())
                .map(|i: usize| ((i * 7919 + seed) % 1009) as f64 / 1009.0 / 14.0 - 1.0 / 28.0)
                .collect();
            initial.set(id, Tensor::from_vec(shape, values)?)?;
        }
    }
    measure("MLP training (PyTorch)", numbers, || {
        let mut params = initial.clone();
        let mut optimizer = Optimizer::Adam(Adam::new(params.numel(), 1e-3));
        let mut losses = Vec::new();
        for _ in 0..20 {
            let mut tape = Tape::with_params(&params);
            let input = tape.constant(batch.clone());
            let logits = network.forward(&mut tape, input)?;
            let loss = tape.cross_entropy(logits, &digits)?;
            losses.push(tape.value(loss).data()[0]);
            let gradients = tape.backward(loss)?;
            optimizer.apply(&mut params, &gradients)?;
        }
        Ok(vec![losses[0], losses[10], losses[19]])
    });
    Ok(())
}
