//! Semi-supervised learning algorithms: `LabelPropagation` and `self_train_labels`.

use kalmar_core::{KalmarError, Matrix, Result};

fn sq_dist(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(x, y)| (x - y).powi(2)).sum()
}

/// Graph-based Label Propagation (`sklearn.semi_supervised.LabelPropagation`) with RBF kernel.
///
/// Pass `Some(class_id)` for labeled rows and `None` for unlabeled rows.
#[derive(Debug, Clone, Copy)]
pub struct LabelPropagation {
    pub gamma: f64,
    pub max_iters: usize,
}

impl Default for LabelPropagation {
    fn default() -> Self {
        Self {
            gamma: 1.0,
            max_iters: 100,
        }
    }
}

impl LabelPropagation {
    pub fn fit_predict(&self, x: &Matrix, y: &[Option<usize>]) -> Result<Vec<usize>> {
        if x.rows == 0 || x.cols == 0 {
            return Err(KalmarError::EmptyInput("x"));
        }
        if x.rows != y.len() {
            return Err(KalmarError::LengthMismatch {
                expected: x.rows,
                got: y.len(),
            });
        }
        let mut classes: Vec<usize> = y.iter().filter_map(|&l| l).collect();
        if classes.is_empty() {
            return Err(KalmarError::EmptyInput("labeled samples in y"));
        }
        classes.sort_unstable();
        classes.dedup();
        let n = x.rows;
        let c = classes.len();

        // Row-normalized RBF affinity matrix W.
        let mut w = vec![0.0; n * n];
        for i in 0..n {
            let mut row_sum = 0.0;
            for j in 0..n {
                let val = (-self.gamma * sq_dist(x.row(i), x.row(j))).exp();
                w[i * n + j] = val;
                row_sum += val;
            }
            if row_sum > 0.0 {
                for j in 0..n {
                    w[i * n + j] /= row_sum;
                }
            }
        }

        // Initial label distribution matrix F (n x c).
        let mut f = vec![0.0; n * c];
        for (i, &lbl) in y.iter().enumerate() {
            if let Some(cls) = lbl {
                if let Some(ci) = classes.iter().position(|&k| k == cls) {
                    f[i * c + ci] = 1.0;
                }
            }
        }

        let mut next_f = vec![0.0; n * c];
        for _ in 0..self.max_iters {
            for i in 0..n {
                if let Some(cls) = y[i] {
                    // Clamp labeled nodes.
                    for ci in 0..c {
                        next_f[i * c + ci] = if classes[ci] == cls { 1.0 } else { 0.0 };
                    }
                    continue;
                }
                for ci in 0..c {
                    let mut sum = 0.0;
                    for j in 0..n {
                        sum += w[i * n + j] * f[j * c + ci];
                    }
                    next_f[i * c + ci] = sum;
                }
            }
            f.copy_from_slice(&next_f);
        }

        Ok((0..n)
            .map(|i| {
                let mut best_ci = 0;
                let mut best_val = f64::NEG_INFINITY;
                for ci in 0..c {
                    if f[i * c + ci] > best_val {
                        best_val = f[i * c + ci];
                        best_ci = ci;
                    }
                }
                classes[best_ci]
            })
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn label_propagation_infers_unlabeled_neighbors() {
        let x = Matrix::new(4, 1, vec![0.0, 0.1, 10.0, 10.1]).unwrap();
        let y = vec![Some(0), None, Some(1), None];
        let preds = LabelPropagation::default().fit_predict(&x, &y).unwrap();
        assert_eq!(preds, vec![0, 0, 1, 1]);
    }
}
