//! Linear least squares by Householder QR with column pivoting.

use kalmar_core::linalg::dot;
use kalmar_core::{KalmarError, Matrix, Result};

use crate::check;

/// Fits weights and an unpenalized bias that minimize `||y - Xw - b||^2 + alpha * ||w||^2`.
///
/// Columns that are constant or linear combinations of others get weight 0 when `alpha` is 0.
pub(crate) fn fit(x: &Matrix, y: &[f64], alpha: f64) -> Result<(Vec<f64>, f64)> {
    check::training_input(x, y.len())?;
    check::finite("y", y)?;

    let y_mean = mean(y.iter().copied(), y.len());
    let mut target: Vec<f64> = y.iter().map(|v| v - y_mean).collect();
    if alpha > 0.0 {
        target.resize(x.rows + x.cols, 0.0);
    }

    // Center every column and scale it to unit length, so that the units of a feature do not
    // affect which columns count as dependent.
    let (mut means, mut scales) = (Vec::new(), Vec::new());
    let mut columns = vec![Vec::with_capacity(target.len()); x.cols];
    for row in x.data.chunks_exact(x.cols) {
        for (column, &v) in columns.iter_mut().zip(row) {
            column.push(v);
        }
    }
    for (c, column) in columns.iter_mut().enumerate() {
        let m = mean(column.iter().copied(), x.rows);
        let mut largest = 0.0_f64;
        for v in column.iter_mut() {
            largest = largest.max(v.abs());
            *v -= m;
        }
        let mut scale = norm(column);
        // What is left of a constant column after centering is rounding error.
        if scale <= 8.0 * f64::EPSILON * largest * (x.rows as f64).sqrt() {
            scale = 0.0;
            column.fill(0.0);
        } else {
            column.iter_mut().for_each(|v| *v /= scale);
        }
        if alpha > 0.0 {
            // Ridge is ordinary least squares with one extra row per weight.
            column.resize(x.rows + x.cols, 0.0);
            if scale > 0.0 {
                column[x.rows + c] = alpha.sqrt() / scale;
            }
        }
        means.push(m);
        scales.push(scale);
    }

    let scaled = solve(columns, target);
    let weights: Vec<f64> = scaled
        .iter()
        .zip(&scales)
        .map(|(w, &s)| if s > 0.0 { w / s } else { 0.0 })
        .collect();
    let bias = y_mean - weights.iter().zip(&means).map(|(w, m)| w * m).sum::<f64>();
    if !bias.is_finite() || weights.iter().any(|w| !w.is_finite()) {
        return Err(KalmarError::InvalidParameter {
            name: "x",
            reason: "values are too large or too small to solve in f64".into(),
        });
    }
    Ok((weights, bias))
}

/// Least-squares solution of `A w = b`, with `A` given by columns.
fn solve(mut a: Vec<Vec<f64>>, mut b: Vec<f64>) -> Vec<f64> {
    let (rows, cols) = (b.len(), a.len());
    let mut order: Vec<usize> = (0..cols).collect();
    let mut diagonal = Vec::new();
    let mut tolerance = 0.0;

    for k in 0..rows.min(cols) {
        // Bring the column with the largest remaining part to position k.
        let (pivot, length) = (k..cols)
            .map(|c| (c, norm(&a[c][k..])))
            .fold((k, -1.0), |best, c| if c.1 > best.1 { c } else { best });
        if k == 0 {
            tolerance = length * f64::EPSILON * rows.max(cols) as f64;
        }
        if length <= tolerance {
            break;
        }
        a.swap(k, pivot);
        order.swap(k, pivot);

        let (head, tail) = a.split_at_mut(k + 1);
        let v = &mut head[k][k..];
        let r = if v[0] > 0.0 { -length } else { length };
        v[0] -= r;
        let half_square = length * (length + (v[0] + r).abs());
        let reflect = |column: &mut [f64]| {
            let factor = dot(v, column) / half_square;
            column
                .iter_mut()
                .zip(&*v)
                .for_each(|(t, u)| *t -= factor * u);
        };
        tail.iter_mut().for_each(|column| reflect(&mut column[k..]));
        reflect(&mut b[k..]);
        diagonal.push(r);
    }

    // Back substitution over the independent columns.
    let mut w = vec![0.0; cols];
    for k in (0..diagonal.len()).rev() {
        let known: f64 = (k + 1..diagonal.len()).map(|c| a[c][k] * w[order[c]]).sum();
        w[order[k]] = (b[k] - known) / diagonal[k];
    }
    w
}

fn mean(values: impl Iterator<Item = f64>, n: usize) -> f64 {
    // Dividing first avoids overflow of the sum.
    values.map(|v| v / n as f64).sum()
}

fn norm(v: &[f64]) -> f64 {
    dot(v, v).sqrt()
}
