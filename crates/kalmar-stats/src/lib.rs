//! Descriptive statistics, correlation, time series, and distribution drift detection.

pub mod distributions;
pub mod hypothesis;
pub mod math;
mod special;
pub mod timeseries;

pub use hypothesis::{
    anova, chi2_goodness_of_fit, chi2_independence, ks_2samp, mann_whitney_u, t_test_ind,
    t_test_paired, TestResult,
};
pub use timeseries::{exponential_smoothing, seasonal_decompose, SeasonalDecomposition};

use kalmar_core::{KalmarError, Result};

/// Arithmetic mean.
pub fn mean(xs: &[f64]) -> Result<f64> {
    if xs.is_empty() {
        return Err(KalmarError::EmptyInput("xs"));
    }
    Ok(xs.iter().sum::<f64>() / xs.len() as f64)
}

/// Sample variance (Bessel's correction, `n - 1`).
pub fn variance(xs: &[f64]) -> Result<f64> {
    if xs.len() < 2 {
        return Err(KalmarError::InvalidParameter {
            name: "xs",
            reason: "at least 2 values required for sample variance".into(),
        });
    }
    let m = mean(xs)?;
    let sum: f64 = xs.iter().map(|x| (x - m).powi(2)).sum();
    Ok(sum / (xs.len() - 1) as f64)
}

/// Sample standard deviation.
pub fn std_dev(xs: &[f64]) -> Result<f64> {
    Ok(variance(xs)?.sqrt())
}

/// Computes average ranks (1-based) with tie averaging.
fn average_ranks(xs: &[f64]) -> Vec<f64> {
    let mut idx: Vec<usize> = (0..xs.len()).collect();
    idx.sort_by(|&a, &b| xs[a].total_cmp(&xs[b]));
    let mut ranks = vec![0.0; xs.len()];
    let mut i = 0;
    while i < idx.len() {
        let mut j = i + 1;
        while j < idx.len() && (xs[idx[j]] - xs[idx[i]]).abs() == 0.0 {
            j += 1;
        }
        let avg = (i + 1 + j) as f64 / 2.0;
        for &k in &idx[i..j] {
            ranks[k] = avg;
        }
        i = j;
    }
    ranks
}

/// Pearson correlation coefficient in `[-1.0, 1.0]`.
pub fn pearson(x: &[f64], y: &[f64]) -> Result<f64> {
    if x.is_empty() {
        return Err(KalmarError::EmptyInput("x"));
    }
    if x.len() != y.len() {
        return Err(KalmarError::LengthMismatch {
            expected: x.len(),
            got: y.len(),
        });
    }
    let mx = mean(x)?;
    let my = mean(y)?;
    let mut num = 0.0;
    let mut dx2 = 0.0;
    let mut dy2 = 0.0;
    for (&xi, &yi) in x.iter().zip(y.iter()) {
        let dx = xi - mx;
        let dy = yi - my;
        num += dx * dy;
        dx2 += dx * dx;
        dy2 += dy * dy;
    }
    let denom = (dx2 * dy2).sqrt();
    Ok(if denom == 0.0 { 0.0 } else { num / denom })
}

/// Spearman rank correlation coefficient in `[-1.0, 1.0]`.
pub fn spearman(x: &[f64], y: &[f64]) -> Result<f64> {
    if x.is_empty() {
        return Err(KalmarError::EmptyInput("x"));
    }
    if x.len() != y.len() {
        return Err(KalmarError::LengthMismatch {
            expected: x.len(),
            got: y.len(),
        });
    }
    let rx = average_ranks(x);
    let ry = average_ranks(y);
    pearson(&rx, &ry)
}

/// Kendall rank correlation (tau-b, which corrects for ties) in `[-1.0, 1.0]`. Takes `O(n^2)` time.
pub fn kendall(x: &[f64], y: &[f64]) -> Result<f64> {
    if x.is_empty() {
        return Err(KalmarError::EmptyInput("x"));
    }
    if x.len() != y.len() {
        return Err(KalmarError::LengthMismatch {
            expected: x.len(),
            got: y.len(),
        });
    }
    let (mut score, mut untied_x, mut untied_y) = (0.0, 0.0, 0.0);
    for i in 1..x.len() {
        for j in 0..i {
            let (dx, dy) = (x[i] - x[j], y[i] - y[j]);
            if dx != 0.0 {
                untied_x += 1.0;
            }
            if dy != 0.0 {
                untied_y += 1.0;
            }
            if dx != 0.0 && dy != 0.0 {
                score += dx.signum() * dy.signum();
            }
        }
    }
    let denom: f64 = f64::sqrt(untied_x) * f64::sqrt(untied_y);
    Ok(if denom == 0.0 { 0.0 } else { score / denom })
}

/// Wasserstein-1 (earth mover's) distance between two samples, in the unit of the data.
pub fn wasserstein_1d(a: &[f64], b: &[f64]) -> Result<f64> {
    if a.is_empty() {
        return Err(KalmarError::EmptyInput("a"));
    }
    if b.is_empty() {
        return Err(KalmarError::EmptyInput("b"));
    }
    // Area between the two empirical distribution functions.
    let mut steps: Vec<(f64, f64)> = a
        .iter()
        .map(|&v| (v, 1.0 / a.len() as f64))
        .chain(b.iter().map(|&v| (v, -1.0 / b.len() as f64)))
        .collect();
    steps.sort_by(|p, q| p.0.total_cmp(&q.0));
    let (mut gap, mut area) = (0.0_f64, 0.0);
    for pair in steps.windows(2) {
        gap += pair[0].1;
        area += gap.abs() * (pair[1].0 - pair[0].0);
    }
    Ok(area)
}

/// Population Stability Index (PSI) between two discrete probability distributions.
pub fn psi(expected: &[f64], actual: &[f64]) -> Result<f64> {
    if expected.is_empty() {
        return Err(KalmarError::EmptyInput("expected"));
    }
    if expected.len() != actual.len() {
        return Err(KalmarError::LengthMismatch {
            expected: expected.len(),
            got: actual.len(),
        });
    }
    let eps = 1e-12;
    let score = expected
        .iter()
        .zip(actual.iter())
        .map(|(&e, &a)| {
            let e = e.max(eps);
            let a = a.max(eps);
            (a - e) * (a / e).ln()
        })
        .sum();
    Ok(score)
}

/// Jensen-Shannon divergence (natural log) between two discrete distributions.
pub fn js_divergence(p: &[f64], q: &[f64]) -> Result<f64> {
    if p.is_empty() {
        return Err(KalmarError::EmptyInput("p"));
    }
    if p.len() != q.len() {
        return Err(KalmarError::LengthMismatch {
            expected: p.len(),
            got: q.len(),
        });
    }
    let eps = 1e-12;
    let mut kl_pm = 0.0;
    let mut kl_qm = 0.0;
    for (&pi, &qi) in p.iter().zip(q.iter()) {
        let pi = pi.max(eps);
        let qi = qi.max(eps);
        let m = 0.5 * (pi + qi);
        kl_pm += pi * (pi / m).ln();
        kl_qm += qi * (qi / m).ln();
    }
    Ok(0.5 * (kl_pm + kl_qm))
}

/// Simple moving average over a sliding window of size `window`.
pub fn moving_average(xs: &[f64], window: usize) -> Result<Vec<f64>> {
    if window == 0 || window > xs.len() {
        return Err(KalmarError::InvalidParameter {
            name: "window",
            reason: "must be in 1..=xs.len()".into(),
        });
    }
    let mut out = Vec::with_capacity(xs.len() - window + 1);
    let mut sum: f64 = xs[..window].iter().sum();
    out.push(sum / window as f64);
    for i in window..xs.len() {
        sum += xs[i] - xs[i - window];
        out.push(sum / window as f64);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn descriptive_and_correlation() {
        let x = [1.0, 2.0, 3.0, 4.0];
        let y = [2.0, 4.0, 6.0, 8.0];
        assert!((mean(&x).unwrap() - 2.5).abs() < 1e-12);
        assert!((pearson(&x, &y).unwrap() - 1.0).abs() < 1e-12);
        assert!((spearman(&x, &[10.0, 20.0, 50.0, 100.0]).unwrap() - 1.0).abs() < 1e-12);
    }

    #[test]
    fn drift_metrics() {
        let expected = [0.5, 0.3, 0.2];
        let actual = [0.1, 0.2, 0.7];
        assert!(psi(&expected, &expected).unwrap().abs() < 1e-12);
        assert!(psi(&expected, &actual).unwrap() > 0.2);
        assert!(js_divergence(&expected, &expected).unwrap().abs() < 1e-12);
        assert!(js_divergence(&expected, &actual).unwrap() > 0.0);
    }

    #[test]
    fn moving_average_basics() {
        let ma = moving_average(&[1.0, 2.0, 3.0, 4.0], 2).unwrap();
        assert_eq!(ma, vec![1.5, 2.5, 3.5]);
    }

    #[test]
    fn kendall_and_wasserstein_match_scipy() {
        let x = [1.0, 2.0, 2.0, 3.0, 4.0, 5.0];
        let y = [2.0, 1.0, 3.0, 3.0, 5.0, 4.0];
        assert!((kendall(&x, &y).unwrap() - 0.6428571428571429).abs() < 1e-12);

        let a = [5.1, 4.9, 6.2, 5.8, 6.0, 5.5, 5.3, 6.7];
        let b = [5.0, 5.2, 5.9, 6.4, 5.7];
        assert!((wasserstein_1d(&a, &b).unwrap() - 0.1575).abs() < 1e-12);
        assert!(wasserstein_1d(&a, &a).unwrap().abs() < 1e-12);
        assert!(wasserstein_1d(&a, &[]).is_err());
    }
}
