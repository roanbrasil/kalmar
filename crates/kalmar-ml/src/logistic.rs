//! Logistic regression, binary and multinomial.

use kalmar_core::{Estimator, KalmarError, Matrix, Predictor, ProbabilisticPredictor, Result};

use crate::{check, labels};

/// Stop after a Newton step that lowers the loss by no more than this fraction. Convergence is
/// quadratic, so that last step already leaves an error near the precision of `f64`.
const TOLERANCE: f64 = 1e-10;
const MAX_NEWTON_STEPS: usize = 200;

/// L2-regularized logistic regression (`sklearn.linear_model.LogisticRegression`).
///
/// Two classes use one weight vector. Three or more use the multinomial (softmax) model.
#[derive(Debug, Clone, Copy)]
pub struct LogisticRegression {
    /// Inverse of the regularization strength. Smaller values shrink the weights more.
    pub c: f64,
}

impl Default for LogisticRegression {
    fn default() -> Self {
        Self { c: 1.0 }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct FittedLogisticRegression {
    /// Labels in the column order of `predict_proba`.
    pub classes: Vec<usize>,
    /// One row per class, or a single row for `classes[1]` when there are two classes.
    pub weights: Vec<Vec<f64>>,
    /// One value per row of `weights`.
    pub bias: Vec<f64>,
}

impl Estimator<Matrix, Vec<usize>> for LogisticRegression {
    type Fitted = FittedLogisticRegression;

    fn fit(self, x: &Matrix, y: &Vec<usize>) -> Result<Self::Fitted> {
        check::training_input(x, y.len())?;
        if !(self.c > 0.0 && self.c.is_finite()) {
            return Err(KalmarError::InvalidParameter {
                name: "c",
                reason: "must be finite and > 0".into(),
            });
        }
        let (classes, targets) = labels::encode(y);
        if classes.len() < 2 {
            return Err(KalmarError::InvalidParameter {
                name: "y",
                reason: "needs at least 2 classes".into(),
            });
        }

        // Centering does not change the weights, and it separates them from the bias.
        let mut means = vec![0.0; x.cols];
        for r in 0..x.rows {
            for (m, v) in means.iter_mut().zip(x.row(r)) {
                *m += v / x.rows as f64;
            }
        }
        let mut centered = x.clone();
        for row in centered.data.chunks_exact_mut(x.cols) {
            row.iter_mut().zip(&means).for_each(|(v, m)| *v -= m);
        }

        let problem = Problem {
            x: &centered,
            targets: &targets,
            outputs: if classes.len() == 2 { 1 } else { classes.len() },
            c: self.c,
        };
        let parameters = problem.minimize()?;

        let (mut weights, mut bias) = (Vec::new(), Vec::new());
        for output in parameters.chunks_exact(x.cols + 1) {
            let (w, b) = output.split_at(x.cols);
            bias.push(b[0] - dot(w, &means));
            weights.push(w.to_vec());
        }
        if bias.len() > 1 {
            // Adding a constant to every bias changes nothing, so report the centered ones.
            let shift = bias.iter().sum::<f64>() / bias.len() as f64;
            bias.iter_mut().for_each(|b| *b -= shift);
        }
        Ok(FittedLogisticRegression {
            classes,
            weights,
            bias,
        })
    }
}

impl ProbabilisticPredictor<Matrix> for FittedLogisticRegression {
    fn predict_proba(&self, x: &Matrix) -> Result<Vec<Vec<f64>>> {
        check::n_features(x, self.weights[0].len())?;
        Ok((0..x.rows)
            .map(|r| {
                let mut p: Vec<f64> = self
                    .weights
                    .iter()
                    .zip(&self.bias)
                    .map(|(w, b)| dot(w, x.row(r)) + b)
                    .collect();
                if p.len() == 1 {
                    p = vec![sigmoid(-p[0]), sigmoid(p[0])];
                } else {
                    labels::softmax(&mut p);
                }
                p
            })
            .collect())
    }
}

impl Predictor<Matrix> for FittedLogisticRegression {
    type Output = Vec<usize>;

    fn predict(&self, x: &Matrix) -> Result<Self::Output> {
        Ok(self
            .predict_proba(x)?
            .iter()
            .map(|p| labels::most_likely(&self.classes, p))
            .collect())
    }
}

/// `||W||^2 / 2 + c * sum(log loss)`. Parameters are the weights and then the bias of each output.
struct Problem<'a> {
    x: &'a Matrix,
    targets: &'a [usize],
    outputs: usize,
    c: f64,
}

impl Problem<'_> {
    /// Newton's method. Each step solves its linear system by conjugate gradients, which needs
    /// no Hessian matrix in memory.
    fn minimize(&self) -> Result<Vec<f64>> {
        let mut parameters = vec![0.0; self.outputs * (self.x.cols + 1)];
        let (mut loss, mut probabilities) = self.evaluate(&parameters);
        // Probabilities carry rounding errors of this size, so a smaller decrease is noise. It
        // matters when the classes separate perfectly and the loss itself is close to 0.
        let noise = 4.0 * f64::EPSILON * loss;
        for _ in 0..MAX_NEWTON_STEPS {
            let gradient = self.gradient(&parameters, &probabilities);
            let step = self.newton_step(&gradient, &probabilities);
            let decrease = dot(&gradient, &step);
            let converged = decrease <= noise.max(TOLERANCE * loss);

            let mut size = 1.0;
            loop {
                let candidate: Vec<f64> = parameters
                    .iter()
                    .zip(&step)
                    .map(|(p, s)| p - size * s)
                    .collect();
                let (new_loss, new_probabilities) = self.evaluate(&candidate);
                if new_loss <= loss - 1e-4 * size * decrease {
                    parameters = candidate;
                    loss = new_loss;
                    probabilities = new_probabilities;
                    break;
                }
                size *= 0.5;
                if size < 1e-10 {
                    if converged {
                        // The loss is already flat to the last digit.
                        break;
                    }
                    return Err(not_converged());
                }
            }
            if converged {
                return Ok(parameters);
            }
        }
        Err(not_converged())
    }

    /// Loss, and the probability of each output for each row.
    fn evaluate(&self, parameters: &[f64]) -> (f64, Vec<f64>) {
        let stride = self.x.cols + 1;
        let mut probabilities = Vec::with_capacity(self.x.rows * self.outputs);
        let mut log_loss = 0.0;
        for (r, &target) in self.targets.iter().enumerate() {
            let start = probabilities.len();
            for output in parameters.chunks_exact(stride) {
                let (w, b) = output.split_at(self.x.cols);
                probabilities.push(dot(w, self.x.row(r)) + b[0]);
            }
            let scores = &mut probabilities[start..];
            if let [z] = scores {
                let margin = if target == 1 { *z } else { -*z };
                log_loss += (-margin.abs()).exp().ln_1p() + (-margin).max(0.0);
                *z = sigmoid(*z);
            } else {
                let max = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let sum: f64 = scores.iter().map(|s| (s - max).exp()).sum();
                log_loss += max - scores[target] + sum.ln();
                labels::softmax(scores);
            }
        }
        let penalty: f64 = parameters
            .chunks_exact(stride)
            .map(|output| dot(&output[..self.x.cols], &output[..self.x.cols]))
            .sum();
        (0.5 * penalty + self.c * log_loss, probabilities)
    }

    fn gradient(&self, parameters: &[f64], probabilities: &[f64]) -> Vec<f64> {
        self.accumulate(parameters, |r, errors| {
            errors.copy_from_slice(&probabilities[r * self.outputs..][..self.outputs]);
            if self.outputs == 1 {
                errors[0] -= self.targets[r] as f64;
            } else {
                errors[self.targets[r]] -= 1.0;
            }
        })
    }

    fn hessian_times(&self, direction: &[f64], probabilities: &[f64]) -> Vec<f64> {
        self.accumulate(direction, |r, curvature| {
            let p = &probabilities[r * self.outputs..][..self.outputs];
            for (t, d) in curvature
                .iter_mut()
                .zip(direction.chunks_exact(self.x.cols + 1))
            {
                *t = dot(&d[..self.x.cols], self.x.row(r)) + d[self.x.cols];
            }
            if let [t] = curvature {
                *t *= p[0] * (1.0 - p[0]);
            } else {
                let mean = dot(p, curvature);
                curvature
                    .iter_mut()
                    .zip(p)
                    .for_each(|(t, p)| *t = p * (*t - mean));
            }
        })
    }

    /// Penalty term of `v` plus `c * sum(factor * row)`, where `factors` sets one factor per
    /// output for a given row.
    fn accumulate(&self, v: &[f64], factors: impl Fn(usize, &mut [f64])) -> Vec<f64> {
        let cols = self.x.cols;
        let mut total = v.to_vec();
        total.chunks_exact_mut(cols + 1).for_each(|o| o[cols] = 0.0);
        let mut factor = vec![0.0; self.outputs];
        for r in 0..self.x.rows {
            factors(r, &mut factor);
            for (output, f) in total.chunks_exact_mut(cols + 1).zip(&factor) {
                let f = self.c * f;
                output
                    .iter_mut()
                    .zip(self.x.row(r))
                    .for_each(|(o, v)| *o += f * v);
                output[cols] += f;
            }
        }
        total
    }

    /// Solves `Hessian * step = gradient`, preconditioned with the diagonal of the Hessian so
    /// that features on different scales converge equally fast.
    fn newton_step(&self, gradient: &[f64], probabilities: &[f64]) -> Vec<f64> {
        let cols = self.x.cols;
        let mut diagonal = vec![1.0; gradient.len()];
        diagonal
            .chunks_exact_mut(cols + 1)
            .for_each(|o| o[cols] = 1e-12);
        for (r, p) in probabilities.chunks_exact(self.outputs).enumerate() {
            for (output, p) in diagonal.chunks_exact_mut(cols + 1).zip(p) {
                let f = self.c * p * (1.0 - p);
                output
                    .iter_mut()
                    .zip(self.x.row(r))
                    .for_each(|(o, v)| *o += f * v * v);
                output[cols] += f;
            }
        }

        let mut step = vec![0.0; gradient.len()];
        let mut residual = gradient.to_vec();
        let mut direction: Vec<f64> = residual.iter().zip(&diagonal).map(|(r, d)| r / d).collect();
        let mut error = dot(&residual, &direction);
        let goal = 1e-16 * error;
        for _ in 0..10 * gradient.len() {
            if error <= goal {
                break;
            }
            let product = self.hessian_times(&direction, probabilities);
            let curvature = dot(&direction, &product);
            if curvature <= 0.0 {
                break;
            }
            let size = error / curvature;
            for i in 0..step.len() {
                step[i] += size * direction[i];
                residual[i] -= size * product[i];
            }
            let scaled: Vec<f64> = residual.iter().zip(&diagonal).map(|(r, d)| r / d).collect();
            let new_error = dot(&residual, &scaled);
            for (d, s) in direction.iter_mut().zip(&scaled) {
                *d = s + new_error / error * *d;
            }
            error = new_error;
        }
        step
    }
}

fn not_converged() -> KalmarError {
    KalmarError::InvalidParameter {
        name: "x",
        reason: "logistic regression did not converge; scale the features or lower `c`".into(),
    }
}

fn sigmoid(z: f64) -> f64 {
    1.0 / (1.0 + (-z).exp())
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fixtures::{assert_close, queries, samples, three_classes};

    #[test]
    fn binary_model_matches_scikit_learn() {
        let (x, _) = samples();
        let y: Vec<usize> = three_classes(&x)
            .iter()
            .map(|&c| usize::from(c > 0))
            .collect();
        let model = LogisticRegression::default().fit(&x, &y).unwrap();
        assert_close(
            &model.weights[0],
            &[3.239973385315507, 2.883801505339655, 2.8658920199332214],
        );
        assert_close(&model.bias, &[-3.53673910434164]);
        let positive: Vec<f64> = model
            .predict_proba(&queries())
            .unwrap()
            .iter()
            .map(|p| p[1])
            .collect();
        assert_close(
            &positive,
            &[0.5603166335836455, 0.8384958863773975, 0.8215369566584461],
        );
    }

    #[test]
    fn multinomial_model_matches_scikit_learn() {
        let (x, _) = samples();
        let y: Vec<usize> = three_classes(&x).iter().map(|c| c * 3 + 1).collect();
        let model = LogisticRegression::default().fit(&x, &y).unwrap();
        assert_eq!(model.classes, [1, 4, 7]);
        // scikit-learn's own solvers agree with each other to about 1e-7 here.
        let expected = [
            [0.46249922, 0.48588243, 0.05161834],
            [0.14369669, 0.79778566, 0.05851764],
            [0.16673871, 0.58894175, 0.24431953],
        ];
        for (p, e) in model
            .predict_proba(&queries())
            .unwrap()
            .iter()
            .zip(&expected)
        {
            for (p, e) in p.iter().zip(e) {
                assert!((p - e).abs() < 1e-7, "{p} != {e}");
            }
        }
        let predicted = model.predict(&x).unwrap();
        assert_eq!(
            predicted.iter().zip(&y).filter(|(a, b)| a == b).count(),
            146
        );
    }

    #[test]
    fn gradient_is_zero_at_the_solution() {
        let (x, _) = samples();
        let targets = three_classes(&x);
        let problem = Problem {
            x: &x,
            targets: &targets,
            outputs: 3,
            c: 1.0,
        };
        let solution = problem.minimize().unwrap();
        let (_, probabilities) = problem.evaluate(&solution);
        for g in problem.gradient(&solution, &probabilities) {
            assert!(g.abs() < 1e-8, "{g}");
        }
    }

    #[test]
    fn separable_and_badly_scaled_data_converges() {
        // Feature 0 separates the classes and spans millions; feature 1 is tiny noise.
        let mut data = Vec::new();
        for i in 0..40 {
            data.extend([1e9 + 1e6 * f64::from(i), 1e-6 * f64::from(i * 7 % 11)]);
        }
        let x = Matrix::new(40, 2, data).unwrap();
        for c in [1e-3, 1.0, 1e6] {
            for y in [
                (0..40).map(|i| usize::from(i >= 20)).collect::<Vec<_>>(),
                (0..40).map(|i| i / 14).collect(),
            ] {
                let model = LogisticRegression { c }.fit(&x, &y).unwrap();
                assert_eq!(model.predict(&x).unwrap(), y, "c = {c}");
            }
        }
    }

    #[test]
    fn invalid_input_is_rejected() {
        let x = Matrix::new(2, 1, vec![0.0, 1.0]).unwrap();
        assert!(LogisticRegression::default().fit(&x, &vec![1, 1]).is_err());
        assert!(LogisticRegression { c: 0.0 }.fit(&x, &vec![0, 1]).is_err());
    }
}
