//! Core math, distance, robust statistics, and hypothesis testing helpers.

use kalmar_core::{KalmarError, Result};

use crate::{mean, variance};

fn check_same_non_empty(a: &[f64], b: &[f64]) -> Result<()> {
    if a.is_empty() {
        return Err(KalmarError::EmptyInput("a"));
    }
    if a.len() != b.len() {
        return Err(KalmarError::LengthMismatch {
            expected: a.len(),
            got: b.len(),
        });
    }
    Ok(())
}

/// Vector dot product.
pub fn dot(a: &[f64], b: &[f64]) -> Result<f64> {
    check_same_non_empty(a, b)?;
    Ok(a.iter().zip(b.iter()).map(|(x, y)| x * y).sum())
}

/// Euclidean (L2) norm of a vector.
pub fn l2_norm(v: &[f64]) -> Result<f64> {
    if v.is_empty() {
        return Err(KalmarError::EmptyInput("v"));
    }
    Ok(v.iter().map(|x| x * x).sum::<f64>().sqrt())
}

/// Cosine similarity in `[-1.0, 1.0]`.
pub fn cosine_similarity(a: &[f64], b: &[f64]) -> Result<f64> {
    let d = dot(a, b)?;
    let na = l2_norm(a)?;
    let nb = l2_norm(b)?;
    let denom = na * nb;
    Ok(if denom == 0.0 { 0.0 } else { d / denom })
}

/// Euclidean distance between two vectors.
pub fn euclidean_distance(a: &[f64], b: &[f64]) -> Result<f64> {
    check_same_non_empty(a, b)?;
    Ok(a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).powi(2))
        .sum::<f64>()
        .sqrt())
}

/// Numerically stable `log(sum(exp(xs)))`.
pub fn log_sum_exp(xs: &[f64]) -> Result<f64> {
    if xs.is_empty() {
        return Err(KalmarError::EmptyInput("xs"));
    }
    let max = xs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let sum: f64 = xs.iter().map(|&x| (x - max).exp()).sum();
    Ok(max + sum.ln())
}

/// Linearly interpolated quantile for `q` in `[0.0, 1.0]`.
pub fn quantile(xs: &[f64], q: f64) -> Result<f64> {
    if xs.is_empty() {
        return Err(KalmarError::EmptyInput("xs"));
    }
    if !(0.0..=1.0).contains(&q) {
        return Err(KalmarError::InvalidParameter {
            name: "q",
            reason: "must be in 0.0..=1.0".into(),
        });
    }
    let mut sorted = xs.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let pos = q * (sorted.len() - 1) as f64;
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    let frac = pos - lo as f64;
    Ok(sorted[lo] + frac * (sorted[hi] - sorted[lo]))
}

/// Median (50th percentile).
pub fn median(xs: &[f64]) -> Result<f64> {
    quantile(xs, 0.5)
}

/// Interquartile range (`Q3 - Q1`).
pub fn iqr(xs: &[f64]) -> Result<f64> {
    Ok(quantile(xs, 0.75)? - quantile(xs, 0.25)?)
}

/// Sample z-scores `(x - mean) / std_dev`.
pub fn z_scores(xs: &[f64]) -> Result<Vec<f64>> {
    let m = mean(xs)?;
    let s = variance(xs)?.sqrt();
    if s == 0.0 {
        return Ok(vec![0.0; xs.len()]);
    }
    Ok(xs.iter().map(|&x| (x - m) / s).collect())
}

/// 1D Wasserstein distance (Earth Mover's Distance) between equal-length sample vectors.
pub fn wasserstein_1d(a: &[f64], b: &[f64]) -> Result<f64> {
    check_same_non_empty(a, b)?;
    let mut sa = a.to_vec();
    let mut sb = b.to_vec();
    sa.sort_by(|x, y| x.total_cmp(y));
    sb.sort_by(|x, y| x.total_cmp(y));
    let sum: f64 = sa.iter().zip(sb.iter()).map(|(x, y)| (x - y).abs()).sum();
    Ok(sum / sa.len() as f64)
}

/// Welch's two-sample t-test statistic `(mean(a) - mean(b)) / sqrt(var(a)/n_a + var(b)/n_b)`.
pub fn welch_t_stat(a: &[f64], b: &[f64]) -> Result<f64> {
    let ma = mean(a)?;
    let mb = mean(b)?;
    let va = variance(a)?;
    let vb = variance(b)?;
    let denom = (va / a.len() as f64 + vb / b.len() as f64).sqrt();
    Ok(if denom == 0.0 { 0.0 } else { (ma - mb) / denom })
}

/// Harmonic mean of positive values.
pub fn harmonic_mean(xs: &[f64]) -> Result<f64> {
    if xs.is_empty() {
        return Err(KalmarError::EmptyInput("xs"));
    }
    if xs.iter().any(|&v| v <= 0.0) {
        return Err(KalmarError::InvalidParameter {
            name: "xs",
            reason: "harmonic mean requires strictly positive values".into(),
        });
    }
    let denom: f64 = xs.iter().map(|&v| 1.0 / v).sum();
    Ok(xs.len() as f64 / denom)
}

/// Geometric mean of positive values computed in log space.
pub fn geometric_mean(xs: &[f64]) -> Result<f64> {
    if xs.is_empty() {
        return Err(KalmarError::EmptyInput("xs"));
    }
    if xs.iter().any(|&v| v <= 0.0) {
        return Err(KalmarError::InvalidParameter {
            name: "xs",
            reason: "geometric mean requires strictly positive values".into(),
        });
    }
    let log_mean = xs.iter().map(|&v| v.ln()).sum::<f64>() / xs.len() as f64;
    Ok(log_mean.exp())
}

/// Sample covariance between two equal-length slices (Bessel's correction `n - 1`).
pub fn covariance(x: &[f64], y: &[f64]) -> Result<f64> {
    check_same_non_empty(x, y)?;
    if x.len() < 2 {
        return Err(KalmarError::InvalidParameter {
            name: "x/y",
            reason: "covariance requires at least 2 observations".into(),
        });
    }
    let mx = mean(x)?;
    let my = mean(y)?;
    let sum: f64 = x.iter().zip(y).map(|(&a, &b)| (a - mx) * (b - my)).sum();
    Ok(sum / (x.len() - 1) as f64)
}

/// Manhattan (L1) distance between two vectors.
pub fn manhattan_distance(a: &[f64], b: &[f64]) -> Result<f64> {
    check_same_non_empty(a, b)?;
    Ok(a.iter().zip(b).map(|(x, y)| (x - y).abs()).sum())
}

/// Chebyshev (L-infinity) distance between two vectors.
pub fn chebyshev_distance(a: &[f64], b: &[f64]) -> Result<f64> {
    check_same_non_empty(a, b)?;
    Ok(a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f64::max))
}

/// Minkowski distance of order `p > 0` between two vectors.
pub fn minkowski_distance(a: &[f64], b: &[f64], p: f64) -> Result<f64> {
    check_same_non_empty(a, b)?;
    if p <= 0.0 || !p.is_finite() {
        return Err(KalmarError::InvalidParameter {
            name: "p",
            reason: "must be finite and > 0".into(),
        });
    }
    let sum: f64 = a.iter().zip(b).map(|(x, y)| (x - y).abs().powf(p)).sum();
    Ok(sum.powf(1.0 / p))
}

/// Population skewness (3rd standardized moment).
pub fn skewness(xs: &[f64]) -> Result<f64> {
    if xs.is_empty() {
        return Err(KalmarError::EmptyInput("xs"));
    }
    let m = mean(xs)?;
    let var = xs.iter().map(|&x| (x - m).powi(2)).sum::<f64>() / xs.len() as f64;
    let std = var.sqrt();
    if std == 0.0 {
        return Ok(0.0);
    }
    let m3 = xs.iter().map(|&x| ((x - m) / std).powi(3)).sum::<f64>() / xs.len() as f64;
    Ok(m3)
}

/// Excess kurtosis (4th standardized moment minus 3).
pub fn kurtosis(xs: &[f64]) -> Result<f64> {
    if xs.is_empty() {
        return Err(KalmarError::EmptyInput("xs"));
    }
    let m = mean(xs)?;
    let var = xs.iter().map(|&x| (x - m).powi(2)).sum::<f64>() / xs.len() as f64;
    let std = var.sqrt();
    if std == 0.0 {
        return Ok(0.0);
    }
    let m4 = xs.iter().map(|&x| ((x - m) / std).powi(4)).sum::<f64>() / xs.len() as f64;
    Ok(m4 - 3.0)
}

/// Pearson correlation coefficient between two equal-length slices.
///
/// # Examples
/// ```
/// use kalmar_stats::math::pearson_corr;
/// let r = pearson_corr(&[1.0, 2.0, 3.0], &[2.0, 4.0, 6.0]).unwrap();
/// assert!((r - 1.0).abs() < 1e-12);
/// ```
pub fn pearson_corr(x: &[f64], y: &[f64]) -> Result<f64> {
    check_same_non_empty(x, y)?;
    if x.len() < 2 {
        return Err(KalmarError::InvalidParameter {
            name: "x/y",
            reason: "pearson correlation requires at least 2 observations".into(),
        });
    }
    let mx = mean(x)?;
    let my = mean(y)?;
    let mut num = 0.0;
    let mut dx2 = 0.0;
    let mut dy2 = 0.0;
    for (&a, &b) in x.iter().zip(y.iter()) {
        let da = a - mx;
        let db = b - my;
        num += da * db;
        dx2 += da * da;
        dy2 += db * db;
    }
    let denom = (dx2 * dy2).sqrt();
    if denom == 0.0 {
        return Ok(0.0);
    }
    Ok(num / denom)
}

/// Scales values linearly into `[0, 1]`. Returns all zeros if `min == max`.
pub fn minmax_normalize(xs: &[f64]) -> Result<Vec<f64>> {
    if xs.is_empty() {
        return Err(KalmarError::EmptyInput("xs"));
    }
    let min = xs.iter().copied().fold(f64::INFINITY, f64::min);
    let max = xs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let span = max - min;
    if span == 0.0 {
        return Ok(vec![0.0; xs.len()]);
    }
    Ok(xs.iter().map(|&v| (v - min) / span).collect())
}

/// Standardizes values to zero mean and unit population standard deviation.
/// Returns all zeros if the standard deviation is zero.
///
/// # Examples
/// ```
/// use kalmar_stats::math::z_normalize;
/// let z = z_normalize(&[1.0, 2.0, 3.0]).unwrap();
/// assert!((z[1]).abs() < 1e-12);
/// assert!((z[0] + z[2]).abs() < 1e-12);
/// ```
pub fn z_normalize(xs: &[f64]) -> Result<Vec<f64>> {
    if xs.is_empty() {
        return Err(KalmarError::EmptyInput("xs"));
    }
    let m = mean(xs)?;
    let var = xs.iter().map(|&v| (v - m).powi(2)).sum::<f64>() / xs.len() as f64;
    let std = var.sqrt();
    if std == 0.0 {
        return Ok(vec![0.0; xs.len()]);
    }
    Ok(xs.iter().map(|&v| (v - m) / std).collect())
}

/// Computes Spearman's rank correlation coefficient (average ranks for ties).
///
/// # Examples
/// ```
/// use kalmar_stats::math::spearman_corr;
/// let r = spearman_corr(&[1.0, 2.0, 10.0], &[3.0, 5.0, 99.0]).unwrap();
/// assert!((r - 1.0).abs() < 1e-12);
/// ```
pub fn spearman_corr(x: &[f64], y: &[f64]) -> Result<f64> {
    check_same_non_empty(x, y)?;
    let rx = average_ranks(x);
    let ry = average_ranks(y);
    pearson_corr(&rx, &ry)
}

fn average_ranks(xs: &[f64]) -> Vec<f64> {
    let n = xs.len();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| xs[a].total_cmp(&xs[b]));
    let mut ranks = vec![0.0; n];
    let mut i = 0;
    while i < n {
        let mut j = i + 1;
        while j < n && (xs[order[j]] - xs[order[i]]).abs() == 0.0 {
            j += 1;
        }
        let avg = (i + 1 + j) as f64 / 2.0;
        for &idx in &order[i..j] {
            ranks[idx] = avg;
        }
        i = j;
    }
    ranks
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vector_math_basics() {
        let a = [1.0, 2.0, 3.0];
        let b = [2.0, 4.0, 6.0];
        assert!((dot(&a, &b).unwrap() - 28.0).abs() < 1e-12);
        assert!((cosine_similarity(&a, &b).unwrap() - 1.0).abs() < 1e-12);
        assert!((euclidean_distance(&[0.0, 0.0], &[3.0, 4.0]).unwrap() - 5.0).abs() < 1e-12);
    }

    #[test]
    fn robust_stats_and_welch() {
        let xs = [1.0, 2.0, 3.0, 4.0, 5.0];
        assert!((median(&xs).unwrap() - 3.0).abs() < 1e-12);
        assert!((iqr(&xs).unwrap() - 2.0).abs() < 1e-12);
        assert!(log_sum_exp(&[0.0, 0.0]).unwrap() > 0.69);
        assert!(welch_t_stat(&[10.0, 11.0, 12.0], &[1.0, 2.0, 3.0]).unwrap() > 5.0);
    }

    #[test]
    fn means_distances_covariance_and_moments() {
        assert!((harmonic_mean(&[1.0, 4.0, 4.0]).unwrap() - 2.0).abs() < 1e-12);
        assert!((geometric_mean(&[1.0, 9.0]).unwrap() - 3.0).abs() < 1e-12);
        assert!((covariance(&[1.0, 2.0, 3.0], &[2.0, 4.0, 6.0]).unwrap() - 2.0).abs() < 1e-12);
        assert!((manhattan_distance(&[0.0, 0.0], &[3.0, 4.0]).unwrap() - 7.0).abs() < 1e-12);
        assert!((chebyshev_distance(&[0.0, 0.0], &[3.0, 4.0]).unwrap() - 4.0).abs() < 1e-12);
        assert!((minkowski_distance(&[0.0, 0.0], &[3.0, 4.0], 2.0).unwrap() - 5.0).abs() < 1e-12);
        assert!(skewness(&[1.0, 2.0, 3.0, 4.0, 5.0]).unwrap().abs() < 1e-12);
        assert!(kurtosis(&[1.0, 2.0, 3.0, 4.0, 5.0]).unwrap() < 0.0);
    }

    #[test]
    fn pearson_and_minmax() {
        assert!((pearson_corr(&[1.0, 2.0, 3.0], &[2.0, 4.0, 6.0]).unwrap() - 1.0).abs() < 1e-12);
        assert!((pearson_corr(&[1.0, 2.0, 3.0], &[6.0, 4.0, 2.0]).unwrap() + 1.0).abs() < 1e-12);
        let mm = minmax_normalize(&[2.0, 4.0, 6.0]).unwrap();
        assert_eq!(mm, vec![0.0, 0.5, 1.0]);
    }
}
