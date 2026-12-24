//! Logistic regression, binary and multinomial.

use kalmar_core::linalg::{dot, multiply, MatrixView};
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
        let mut design = Vec::with_capacity(x.rows * (x.cols + 1));
        for row in x.data.chunks_exact(x.cols) {
            design.extend(row.iter().zip(&means).map(|(v, m)| v - m));
            design.push(1.0);
        }
        let squares: Vec<f64> = design.iter().map(|v| v * v).collect();

        let problem = Problem {
            design: MatrixView::new(&design, x.rows, x.cols + 1)?,
            squares: MatrixView::new(&squares, x.rows, x.cols + 1)?,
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
    /// Features and a last column of ones for the bias.
    design: MatrixView<'a>,
    /// `design` with every element squared.
    squares: MatrixView<'a>,
    targets: &'a [usize],
    outputs: usize,
    c: f64,
}

impl Problem<'_> {
    /// Newton's method. Each step solves its linear system by conjugate gradients, which needs
    /// no Hessian matrix in memory.
    fn minimize(&self) -> Result<Vec<f64>> {
        let mut parameters = vec![0.0; self.outputs * self.design.cols()];
        let (mut loss, mut probabilities) = self.evaluate(&parameters)?;
        // Probabilities carry rounding errors of this size, so a smaller decrease is noise. It
        // matters when the classes separate perfectly and the loss itself is close to 0.
        let noise = 4.0 * f64::EPSILON * loss;
        let mut first_error = None;
        for _ in 0..MAX_NEWTON_STEPS {
            let gradient = self.gradient(&parameters, &probabilities)?;
            let step = self.newton_step(&gradient, &probabilities, &mut first_error)?;
            let decrease = dot(&gradient, &step);
            let converged = decrease <= noise.max(TOLERANCE * loss);

            let mut size = 1.0;
            loop {
                let candidate: Vec<f64> = parameters
                    .iter()
                    .zip(&step)
                    .map(|(p, s)| p - size * s)
                    .collect();
                let (new_loss, new_probabilities) = self.evaluate(&candidate)?;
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

    /// Linear score of each output for each row.
    fn scores(&self, parameters: &[f64]) -> Result<Vec<f64>> {
        let parameters = MatrixView::new(parameters, self.outputs, self.design.cols())?;
        let mut scores = vec![0.0; self.design.rows() * self.outputs];
        multiply(self.design, parameters.transposed(), &mut scores)?;
        Ok(scores)
    }

    /// Loss, and the probability of each output for each row.
    fn evaluate(&self, parameters: &[f64]) -> Result<(f64, Vec<f64>)> {
        let mut probabilities = self.scores(parameters)?;
        let mut log_loss = 0.0;
        let rows = probabilities.chunks_exact_mut(self.outputs);
        for (scores, &target) in rows.zip(self.targets) {
            if let [z] = scores {
                let margin = if target == 1 { *z } else { -*z };
                log_loss += (-margin.abs()).exp().ln_1p() + (-margin).max(0.0);
                *z = sigmoid(*z);
            } else {
                let score = scores[target];
                log_loss += labels::softmax(scores) - score;
            }
        }
        let cols = self.design.cols();
        let penalty: f64 = parameters
            .chunks_exact(cols)
            .map(|output| dot(&output[..cols - 1], &output[..cols - 1]))
            .sum();
        Ok((0.5 * penalty + self.c * log_loss, probabilities))
    }

    fn gradient(&self, parameters: &[f64], probabilities: &[f64]) -> Result<Vec<f64>> {
        let mut errors = probabilities.to_vec();
        for (row, &target) in errors.chunks_exact_mut(self.outputs).zip(self.targets) {
            if let [error] = row {
                *error -= target as f64;
            } else {
                row[target] -= 1.0;
            }
        }
        self.pull_back(parameters, &errors)
    }

    fn hessian_times(&self, direction: &[f64], probabilities: &[f64]) -> Result<Vec<f64>> {
        let mut curvature = self.scores(direction)?;
        if self.outputs == 1 {
            for (t, p) in curvature.iter_mut().zip(probabilities) {
                *t *= p * (1.0 - p);
            }
        } else {
            let rows = curvature.chunks_exact_mut(self.outputs);
            for (row, p) in rows.zip(probabilities.chunks_exact(self.outputs)) {
                let mean: f64 = row.iter().zip(p).map(|(t, p)| t * p).sum();
                row.iter_mut()
                    .zip(p)
                    .for_each(|(t, p)| *t = p * (*t - mean));
            }
        }
        self.pull_back(direction, &curvature)
    }

    /// Penalty term of `v` plus `c * factors^T @ design`.
    fn pull_back(&self, v: &[f64], factors: &[f64]) -> Result<Vec<f64>> {
        let cols = self.design.cols();
        let factors = MatrixView::new(factors, self.design.rows(), self.outputs)?;
        let mut total = vec![0.0; v.len()];
        multiply(factors.transposed(), self.design, &mut total)?;
        for (i, (t, v)) in total.iter_mut().zip(v).enumerate() {
            let is_bias = i % cols == cols - 1;
            *t = self.c * *t + if is_bias { 0.0 } else { *v };
        }
        Ok(total)
    }

    /// Solves `Hessian * step = gradient`, preconditioned with the diagonal of the Hessian so
    /// that features on different scales converge equally fast.
    fn newton_step(
        &self,
        gradient: &[f64],
        probabilities: &[f64],
        first_error: &mut Option<f64>,
    ) -> Result<Vec<f64>> {
        let cols = self.design.cols();
        let variances: Vec<f64> = probabilities.iter().map(|p| p * (1.0 - p)).collect();
        let variances = MatrixView::new(&variances, self.design.rows(), self.outputs)?;
        let mut diagonal = vec![0.0; gradient.len()];
        multiply(variances.transposed(), self.squares, &mut diagonal)?;
        for (i, d) in diagonal.iter_mut().enumerate() {
            let is_bias = i % cols == cols - 1;
            *d = self.c * *d + if is_bias { 1e-12 } else { 1.0 };
        }

        let mut step = vec![0.0; gradient.len()];
        let mut residual = gradient.to_vec();
        let mut direction: Vec<f64> = residual.iter().zip(&diagonal).map(|(r, d)| r / d).collect();
        let mut error = dot(&residual, &direction);
        // Early steps are far from the solution and need no exact direction. Tightening the goal
        // with the gradient keeps the quadratic convergence of Newton's method.
        let first = *first_error.get_or_insert(error);
        let goal = error * (error / first).clamp(1e-16, 1e-2);
        for _ in 0..10 * gradient.len() {
            if error <= goal {
                break;
            }
            let product = self.hessian_times(&direction, probabilities)?;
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
        Ok(step)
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
        let design: Vec<f64> = (0..x.rows)
            .flat_map(|r| x.row(r).iter().copied().chain([1.0]))
            .collect();
        let squares: Vec<f64> = design.iter().map(|v| v * v).collect();
        let problem = Problem {
            design: MatrixView::new(&design, x.rows, x.cols + 1).unwrap(),
            squares: MatrixView::new(&squares, x.rows, x.cols + 1).unwrap(),
            targets: &targets,
            outputs: 3,
            c: 1.0,
        };
        let solution = problem.minimize().unwrap();
        let (_, probabilities) = problem.evaluate(&solution).unwrap();
        for g in problem.gradient(&solution, &probabilities).unwrap() {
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
