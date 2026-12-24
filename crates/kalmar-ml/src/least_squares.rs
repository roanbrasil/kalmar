//! Linear least squares by Householder QR with column pivoting.

use kalmar_core::linalg::{add_scaled, dot, mean};
use kalmar_core::{KalmarError, Matrix, Result};

use crate::check;

/// Fits weights and an unpenalized bias that minimize `||y - Xw - b||^2 + alpha * ||w||^2`.
///
/// Columns that are constant or linear combinations of others get weight 0 when `alpha` is 0.
pub(crate) fn fit(x: &Matrix, y: &[f64], alpha: f64) -> Result<(Vec<f64>, f64)> {
    check::training_input(x, y.len())?;
    check::finite("y", y)?;

    let y_mean = mean(y);
    let mut target: Vec<f64> = y.iter().map(|v| v - y_mean).collect();

    let mut columns: Vec<Vec<f64>> = (0..x.cols).map(|_| Vec::with_capacity(x.rows)).collect();
    for block in x.data.chunks(256 * x.cols) {
        for (c, column) in columns.iter_mut().enumerate() {
            column.extend(block[c..].iter().step_by(x.cols));
        }
    }
    let mut means = Vec::new();
    for column in &mut columns {
        let m = mean(column);
        column.iter_mut().for_each(|v| *v -= m);
        means.push(m);
    }
    compress(&mut columns, &mut target);

    // Scale every column to unit length, so that the units of a feature do not affect which
    // columns count as dependent.
    let mut scales = Vec::new();
    for (column, m) in columns.iter_mut().zip(&means) {
        let scale = norm(column);
        // What is left of an almost constant column after centering is rounding error.
        if scale <= 8.0 * f64::EPSILON * m.abs() * (x.rows as f64).sqrt() {
            column.fill(0.0);
            scales.push(0.0);
        } else {
            column.iter_mut().for_each(|v| *v /= scale);
            scales.push(scale);
        }
    }
    if alpha > 0.0 {
        // Ridge is ordinary least squares with one extra row per weight.
        let rows = target.len();
        target.resize(rows + x.cols, 0.0);
        for (c, (column, &scale)) in columns.iter_mut().zip(&scales).enumerate() {
            column.resize(rows + x.cols, 0.0);
            if scale > 0.0 {
                column[rows + c] = alpha.sqrt() / scale;
            }
        }
    }
    let tolerance = f64::EPSILON * x.rows.max(x.cols) as f64;
    let scaled = solve(columns, target, tolerance);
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

/// Replaces the rows of `A w = b` with a few that have the same least-squares solution: the
/// triangular factor of a QR factorization. Works on blocks of rows that fit in the CPU cache.
fn compress(a: &mut [Vec<f64>], b: &mut Vec<f64>) {
    let (rows, cols) = (b.len(), a.len());
    let block_rows = (4 * cols).max(256);
    if rows <= 2 * block_rows {
        return;
    }
    // Each step stacks the factor so far, which takes `cols` rows, on the next block.
    let mut stacked = vec![vec![0.0; cols]; cols + 1];
    for start in (0..rows).step_by(block_rows) {
        let end = rows.min(start + block_rows);
        for (column, source) in stacked.iter_mut().zip(a.iter().chain([&*b])) {
            column.truncate(cols);
            column.extend_from_slice(&source[start..end]);
        }
        for k in 0..cols {
            let length = norm(&stacked[k][k..]);
            if length > 0.0 {
                let r = eliminate(&mut stacked[k..], k, length);
                stacked[k][k] = r;
            }
            stacked[k][k + 1..].fill(0.0);
        }
    }
    for (column, mut factor) in a.iter_mut().chain([b]).zip(stacked) {
        factor.truncate(cols);
        *column = factor;
    }
}

/// Applies the Householder reflection that zeroes the first column below row `k` to the other
/// columns, and returns the new value in row `k` of the first. `length` is the norm of the first
/// column from row `k` on.
fn eliminate(columns: &mut [Vec<f64>], k: usize, length: f64) -> f64 {
    let (first, others) = columns.split_first_mut().expect("at least one column");
    let v = &mut first[k..];
    let r = if v[0] > 0.0 { -length } else { length };
    v[0] -= r;
    let half_square = length * (length + (v[0] + r).abs());
    for column in others {
        let factor = dot(v, &column[k..]) / half_square;
        add_scaled(&mut column[k..], -factor, v);
    }
    r
}

/// Least-squares solution of `A w = b`, with `A` given by columns. A column counts as dependent
/// when what remains of it is at most `tolerance` times the longest column.
fn solve(mut a: Vec<Vec<f64>>, b: Vec<f64>, tolerance: f64) -> Vec<f64> {
    let (rows, cols) = (b.len(), a.len());
    let mut order: Vec<usize> = (0..cols).collect();
    let mut diagonal = Vec::new();
    let mut shortest = 0.0;
    a.push(b);

    for k in 0..rows.min(cols) {
        // Bring the column with the largest remaining part to position k.
        let (pivot, length) = (k..cols)
            .map(|c| (c, norm(&a[c][k..])))
            .fold((k, -1.0), |best, c| if c.1 > best.1 { c } else { best });
        if k == 0 {
            shortest = length * tolerance;
        }
        if length <= shortest {
            break;
        }
        a.swap(k, pivot);
        order.swap(k, pivot);

        diagonal.push(eliminate(&mut a[k..], k, length));
    }

    // Back substitution over the independent columns.
    let mut w = vec![0.0; cols];
    for k in (0..diagonal.len()).rev() {
        let known: f64 = (k + 1..diagonal.len()).map(|c| a[c][k] * w[order[c]]).sum();
        w[order[k]] = (a[cols][k] - known) / diagonal[k];
    }
    w
}

fn norm(v: &[f64]) -> f64 {
    dot(v, v).sqrt()
}
