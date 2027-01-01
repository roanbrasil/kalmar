//! Evaluation metrics for classification, regression, and ranking / RAG.

use kalmar_core::{KalmarError, Matrix, Result};

fn check_same_non_empty<T, U>(y_true: &[T], y_pred: &[U]) -> Result<()> {
    if y_true.is_empty() {
        return Err(KalmarError::EmptyInput("y_true"));
    }
    if y_true.len() != y_pred.len() {
        return Err(KalmarError::LengthMismatch {
            expected: y_true.len(),
            got: y_pred.len(),
        });
    }
    Ok(())
}

/// Classification accuracy in `[0.0, 1.0]`.
pub fn accuracy<T: PartialEq>(y_true: &[T], y_pred: &[T]) -> Result<f64> {
    check_same_non_empty(y_true, y_pred)?;
    let correct = y_true
        .iter()
        .zip(y_pred.iter())
        .filter(|(a, b)| a == b)
        .count();
    Ok(correct as f64 / y_true.len() as f64)
}

/// Binary confusion matrix counts `(tp, fp, tn, fn)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BinaryConfusion {
    pub tp: usize,
    pub fp: usize,
    pub tn: usize,
    pub fn_: usize,
}

pub fn binary_confusion(y_true: &[bool], y_pred: &[bool]) -> Result<BinaryConfusion> {
    check_same_non_empty(y_true, y_pred)?;
    let (mut tp, mut fp, mut tn, mut fn_) = (0, 0, 0, 0);
    for (&t, &p) in y_true.iter().zip(y_pred.iter()) {
        match (t, p) {
            (true, true) => tp += 1,
            (false, true) => fp += 1,
            (false, false) => tn += 1,
            (true, false) => fn_ += 1,
        }
    }
    Ok(BinaryConfusion { tp, fp, tn, fn_ })
}

pub fn precision(y_true: &[bool], y_pred: &[bool]) -> Result<f64> {
    let c = binary_confusion(y_true, y_pred)?;
    let denom = c.tp + c.fp;
    Ok(if denom == 0 {
        0.0
    } else {
        c.tp as f64 / denom as f64
    })
}

pub fn recall(y_true: &[bool], y_pred: &[bool]) -> Result<f64> {
    let c = binary_confusion(y_true, y_pred)?;
    let denom = c.tp + c.fn_;
    Ok(if denom == 0 {
        0.0
    } else {
        c.tp as f64 / denom as f64
    })
}

pub fn f1_score(y_true: &[bool], y_pred: &[bool]) -> Result<f64> {
    let p = precision(y_true, y_pred)?;
    let r = recall(y_true, y_pred)?;
    Ok(if p + r == 0.0 {
        0.0
    } else {
        2.0 * p * r / (p + r)
    })
}

/// True negative rate (`TN / (TN + FP)`).
pub fn specificity(y_true: &[bool], y_pred: &[bool]) -> Result<f64> {
    let c = binary_confusion(y_true, y_pred)?;
    let denom = c.tn + c.fp;
    Ok(if denom == 0 {
        0.0
    } else {
        c.tn as f64 / denom as f64
    })
}

/// Balanced accuracy: mean of recall (TPR) and specificity (TNR).
pub fn balanced_accuracy(y_true: &[bool], y_pred: &[bool]) -> Result<f64> {
    Ok(0.5 * (recall(y_true, y_pred)? + specificity(y_true, y_pred)?))
}

/// Matthews correlation coefficient (MCC) in `[-1.0, 1.0]`.
pub fn matthews_corrcoef(y_true: &[bool], y_pred: &[bool]) -> Result<f64> {
    let c = binary_confusion(y_true, y_pred)?;
    let tp = c.tp as f64;
    let fp = c.fp as f64;
    let tn = c.tn as f64;
    let fn_ = c.fn_ as f64;
    let denom = ((tp + fp) * (tp + fn_) * (tn + fp) * (tn + fn_)).sqrt();
    Ok(if denom == 0.0 {
        0.0
    } else {
        (tp * tn - fp * fn_) / denom
    })
}

/// Mean Absolute Percentage Error (MAPE), skipping zero ground-truth entries via `eps` guard.
pub fn mape(y_true: &[f64], y_pred: &[f64], eps: f64) -> Result<f64> {
    check_same_non_empty(y_true, y_pred)?;
    let sum: f64 = y_true
        .iter()
        .zip(y_pred)
        .map(|(&t, &p)| (t - p).abs() / t.abs().max(eps))
        .sum();
    Ok(sum / y_true.len() as f64)
}

/// Symmetric Mean Absolute Percentage Error (sMAPE) in `[0.0, 2.0]`.
pub fn smape(y_true: &[f64], y_pred: &[f64], eps: f64) -> Result<f64> {
    check_same_non_empty(y_true, y_pred)?;
    let sum: f64 = y_true
        .iter()
        .zip(y_pred)
        .map(|(&t, &p)| 2.0 * (t - p).abs() / (t.abs() + p.abs()).max(eps))
        .sum();
    Ok(sum / y_true.len() as f64)
}

/// Explained variance score: `1 - var(y_true - y_pred) / var(y_true)`.
pub fn explained_variance(y_true: &[f64], y_pred: &[f64]) -> Result<f64> {
    check_same_non_empty(y_true, y_pred)?;
    let n = y_true.len() as f64;
    let yt_mean = y_true.iter().sum::<f64>() / n;
    let var_y = y_true.iter().map(|&y| (y - yt_mean).powi(2)).sum::<f64>() / n;
    if var_y == 0.0 {
        return Ok(0.0);
    }
    let res: Vec<f64> = y_true.iter().zip(y_pred).map(|(&t, &p)| t - p).collect();
    let res_mean = res.iter().sum::<f64>() / n;
    let var_res = res.iter().map(|&r| (r - res_mean).powi(2)).sum::<f64>() / n;
    Ok(1.0 - var_res / var_y)
}

fn validate_probabilities(y_true: &[bool], y_prob: &[f64]) -> Result<()> {
    check_same_non_empty(y_true, y_prob)?;
    if y_prob.iter().any(|p| !(0.0..=1.0).contains(p)) {
        return Err(KalmarError::InvalidParameter {
            name: "y_prob",
            reason: "probabilities must be in 0.0..=1.0".into(),
        });
    }
    Ok(())
}

fn validate_scores(y_true: &[bool], y_score: &[f64]) -> Result<()> {
    check_same_non_empty(y_true, y_score)?;
    if y_score.iter().any(|s| !s.is_finite()) {
        return Err(KalmarError::InvalidParameter {
            name: "y_score",
            reason: "ranking scores must be finite".into(),
        });
    }
    Ok(())
}

/// Binary cross-entropy / log-loss with probability clipping.
pub fn log_loss(y_true: &[bool], y_prob: &[f64]) -> Result<f64> {
    validate_probabilities(y_true, y_prob)?;
    let eps = 1e-15;
    let total: f64 = y_true
        .iter()
        .zip(y_prob.iter())
        .map(|(&t, &p)| {
            let p = p.clamp(eps, 1.0 - eps);
            if t {
                -p.ln()
            } else {
                -(1.0 - p).ln()
            }
        })
        .sum();
    Ok(total / y_true.len() as f64)
}

/// Brier score for binary probability calibration (lower is better).
pub fn brier_score(y_true: &[bool], y_prob: &[f64]) -> Result<f64> {
    validate_probabilities(y_true, y_prob)?;
    let total: f64 = y_true
        .iter()
        .zip(y_prob.iter())
        .map(|(&t, &p)| {
            let y = if t { 1.0 } else { 0.0 };
            (p - y).powi(2)
        })
        .sum();
    Ok(total / y_true.len() as f64)
}

/// Binary ROC-AUC computed via rank-based Mann-Whitney U statistic.
pub fn roc_auc(y_true: &[bool], y_score: &[f64]) -> Result<f64> {
    validate_scores(y_true, y_score)?;
    let mut pairs: Vec<(f64, bool)> = y_score
        .iter()
        .copied()
        .zip(y_true.iter().copied())
        .collect();
    pairs.sort_by(|a, b| a.0.total_cmp(&b.0));

    let n_pos = y_true.iter().filter(|&&t| t).count();
    let n_neg = y_true.len() - n_pos;
    if n_pos == 0 || n_neg == 0 {
        return Err(KalmarError::InvalidParameter {
            name: "y_true",
            reason: "must contain at least one positive and one negative sample".into(),
        });
    }

    let mut pos_rank_sum = 0.0;
    let mut i = 0;
    while i < pairs.len() {
        let mut j = i + 1;
        while j < pairs.len() && (pairs[j].0 - pairs[i].0).abs() == 0.0 {
            j += 1;
        }
        let avg_rank = (i + 1 + j) as f64 / 2.0;
        for &(_, is_pos) in &pairs[i..j] {
            if is_pos {
                pos_rank_sum += avg_rank;
            }
        }
        i = j;
    }

    let u = pos_rank_sum - (n_pos * (n_pos + 1)) as f64 / 2.0;
    Ok(u / (n_pos * n_neg) as f64)
}

/// Average precision, the step-wise area under the precision-recall curve.
///
/// Unlike trapezoidal PR-AUC, it does not interpolate between points, which would be optimistic.
pub fn average_precision(y_true: &[bool], y_score: &[f64]) -> Result<f64> {
    validate_scores(y_true, y_score)?;
    let n_pos = y_true.iter().filter(|&&t| t).count();
    if n_pos == 0 {
        return Err(KalmarError::InvalidParameter {
            name: "y_true",
            reason: "must contain at least one positive sample".into(),
        });
    }
    let mut pairs: Vec<(f64, bool)> = y_score
        .iter()
        .copied()
        .zip(y_true.iter().copied())
        .collect();
    pairs.sort_by(|a, b| b.0.total_cmp(&a.0));
    let (mut tp, mut seen, mut ap) = (0usize, 0usize, 0.0);
    // Equal scores share one threshold, so they enter the curve together.
    for group in pairs.chunk_by(|a, b| a.0 == b.0) {
        let hits = group.iter().filter(|(_, pos)| *pos).count();
        tp += hits;
        seen += group.len();
        ap += (hits as f64 / n_pos as f64) * (tp as f64 / seen as f64);
    }
    Ok(ap)
}

/// Expected Calibration Error with `n_bins` equal-width bins over the positive-class probability.
pub fn expected_calibration_error(y_true: &[bool], y_prob: &[f64], n_bins: usize) -> Result<f64> {
    validate_probabilities(y_true, y_prob)?;
    if n_bins == 0 {
        return Err(KalmarError::InvalidParameter {
            name: "n_bins",
            reason: "must be >= 1".into(),
        });
    }
    // Sum of (outcome - probability) per bin; the bin sizes cancel out in the weighted average.
    let mut gaps = vec![0.0; n_bins];
    for (&t, &p) in y_true.iter().zip(y_prob) {
        let bin = ((p * n_bins as f64) as usize).min(n_bins - 1);
        gaps[bin] += f64::from(u8::from(t)) - p;
    }
    Ok(gaps.iter().map(|g| g.abs()).sum::<f64>() / y_true.len() as f64)
}

/// Mean Squared Error (MSE).
pub fn mse(y_true: &[f64], y_pred: &[f64]) -> Result<f64> {
    check_same_non_empty(y_true, y_pred)?;
    let sum: f64 = y_true
        .iter()
        .zip(y_pred.iter())
        .map(|(a, b)| (a - b).powi(2))
        .sum();
    Ok(sum / y_true.len() as f64)
}

/// Root Mean Squared Error (RMSE).
pub fn rmse(y_true: &[f64], y_pred: &[f64]) -> Result<f64> {
    Ok(mse(y_true, y_pred)?.sqrt())
}

/// Mean Absolute Error (MAE).
pub fn mae(y_true: &[f64], y_pred: &[f64]) -> Result<f64> {
    check_same_non_empty(y_true, y_pred)?;
    let sum: f64 = y_true
        .iter()
        .zip(y_pred.iter())
        .map(|(a, b)| (a - b).abs())
        .sum();
    Ok(sum / y_true.len() as f64)
}

/// Coefficient of determination (R²).
pub fn r2_score(y_true: &[f64], y_pred: &[f64]) -> Result<f64> {
    check_same_non_empty(y_true, y_pred)?;
    let mean = y_true.iter().sum::<f64>() / y_true.len() as f64;
    let ss_res: f64 = y_true
        .iter()
        .zip(y_pred.iter())
        .map(|(a, b)| (a - b).powi(2))
        .sum();
    let ss_tot: f64 = y_true.iter().map(|a| (a - mean).powi(2)).sum();
    Ok(if ss_tot == 0.0 {
        0.0
    } else {
        1.0 - ss_res / ss_tot
    })
}

/// Mean Reciprocal Rank (MRR) across queries for ranking / RAG evaluation.
pub fn mrr(ranked_relevances: &[&[bool]]) -> Result<f64> {
    if ranked_relevances.is_empty() {
        return Err(KalmarError::EmptyInput("ranked_relevances"));
    }
    let total: f64 = ranked_relevances
        .iter()
        .map(|rels| {
            rels.iter()
                .position(|&r| r)
                .map(|idx| 1.0 / (idx + 1) as f64)
                .unwrap_or(0.0)
        })
        .sum();
    Ok(total / ranked_relevances.len() as f64)
}

fn hits_at_k(relevances: &[bool], k: usize) -> Result<usize> {
    if k == 0 {
        return Err(KalmarError::InvalidParameter {
            name: "k",
            reason: "must be >= 1".into(),
        });
    }
    Ok(relevances.iter().take(k).filter(|&&r| r).count())
}

/// Fraction of the first `k` results that are relevant. Missing results count as misses.
pub fn precision_at_k(relevances: &[bool], k: usize) -> Result<f64> {
    Ok(hits_at_k(relevances, k)? as f64 / k as f64)
}

/// Fraction of all `total_relevant` items found in the first `k` results. Pass the number of
/// relevant items in the whole corpus, not only among the retrieved ones.
pub fn recall_at_k(relevances: &[bool], k: usize, total_relevant: usize) -> Result<f64> {
    let hits = hits_at_k(relevances, k)?;
    if total_relevant < relevances.iter().filter(|&&r| r).count() || total_relevant == 0 {
        return Err(KalmarError::InvalidParameter {
            name: "total_relevant",
            reason: "must be >= 1 and cover every relevant result in the list".into(),
        });
    }
    Ok(hits as f64 / total_relevant as f64)
}

fn distance(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).powi(2))
        .sum::<f64>()
        .sqrt()
}

/// Maps labels to `0..k` and returns them with the size of each cluster.
fn cluster_sizes(x: &Matrix, labels: &[usize]) -> Result<(Vec<usize>, Vec<usize>)> {
    if x.rows != labels.len() {
        return Err(KalmarError::LengthMismatch {
            expected: x.rows,
            got: labels.len(),
        });
    }
    let mut distinct = labels.to_vec();
    distinct.sort_unstable();
    distinct.dedup();
    if distinct.len() < 2 || distinct.len() >= x.rows {
        return Err(KalmarError::InvalidParameter {
            name: "labels",
            reason: "needs at least 2 clusters and fewer clusters than samples".into(),
        });
    }
    let mut sizes = vec![0; distinct.len()];
    let dense = labels
        .iter()
        .map(|l| {
            let c = distinct.partition_point(|d| d < l);
            sizes[c] += 1;
            c
        })
        .collect();
    Ok((dense, sizes))
}

/// Mean silhouette coefficient in `[-1.0, 1.0]` with Euclidean distance; higher is better. A
/// cluster with one sample scores 0. Takes `O(n^2)` time.
pub fn silhouette_score(x: &Matrix, labels: &[usize]) -> Result<f64> {
    let (labels, sizes) = cluster_sizes(x, labels)?;
    let mut total = 0.0;
    for (i, &own) in labels.iter().enumerate() {
        if sizes[own] == 1 {
            continue;
        }
        let mut sums = vec![0.0; sizes.len()];
        for (j, &c) in labels.iter().enumerate() {
            sums[c] += distance(x.row(i), x.row(j));
        }
        let a = sums[own] / (sizes[own] - 1) as f64;
        let b = (0..sizes.len())
            .filter(|&c| c != own)
            .map(|c| sums[c] / sizes[c] as f64)
            .fold(f64::INFINITY, f64::min);
        let scale = a.max(b);
        if scale > 0.0 {
            total += (b - a) / scale;
        }
    }
    Ok(total / labels.len() as f64)
}

/// Davies-Bouldin index: average similarity of each cluster to its closest one. Lower is better.
/// It is infinite when two clusters share a centroid.
pub fn davies_bouldin_score(x: &Matrix, labels: &[usize]) -> Result<f64> {
    let (labels, sizes) = cluster_sizes(x, labels)?;
    let k = sizes.len();
    let mut centroids = vec![vec![0.0; x.cols]; k];
    for (i, &c) in labels.iter().enumerate() {
        for (m, v) in centroids[c].iter_mut().zip(x.row(i)) {
            *m += v / sizes[c] as f64;
        }
    }
    let mut spread = vec![0.0; k];
    for (i, &c) in labels.iter().enumerate() {
        spread[c] += distance(x.row(i), &centroids[c]) / sizes[c] as f64;
    }
    let mut total = 0.0;
    for a in 0..k {
        let mut worst = 0.0_f64;
        for b in (0..k).filter(|&b| b != a) {
            let separation = distance(&centroids[a], &centroids[b]);
            worst = worst.max(if separation == 0.0 {
                f64::INFINITY
            } else {
                (spread[a] + spread[b]) / separation
            });
        }
        total += worst;
    }
    Ok(total / k as f64)
}

/// Normalized Discounted Cumulative Gain at cutoff `k` (`NDCG@k`).
pub fn ndcg_at_k(relevances: &[f64], k: usize) -> Result<f64> {
    if relevances.is_empty() {
        return Err(KalmarError::EmptyInput("relevances"));
    }
    if k == 0 {
        return Err(KalmarError::InvalidParameter {
            name: "k",
            reason: "must be >= 1".into(),
        });
    }
    if relevances.iter().any(|r| !r.is_finite() || *r < 0.0) {
        return Err(KalmarError::InvalidParameter {
            name: "relevances",
            reason: "grades must be finite and nonnegative".into(),
        });
    }
    // Scale both gains by 2^(-max) to avoid overflow without changing their ratio.
    let max_grade = relevances.iter().copied().fold(0.0, f64::max);
    let dcg = |vals: &[f64]| -> f64 {
        vals.iter()
            .take(k)
            .enumerate()
            .map(|(i, &rel)| {
                ((rel - max_grade).exp2() * -(-rel * std::f64::consts::LN_2).exp_m1())
                    / (i as f64 + 2.0).log2()
            })
            .sum()
    };
    let actual = dcg(relevances);
    let mut ideal_vals = relevances.to_vec();
    ideal_vals.sort_by(|a, b| b.total_cmp(a));
    let ideal = dcg(&ideal_vals);
    Ok(if ideal == 0.0 { 0.0 } else { actual / ideal })
}

/// Mean Reciprocal Rank (MRR) across a batch of binary relevance lists.
pub fn mean_reciprocal_rank(queries: &[&[bool]]) -> Result<f64> {
    if queries.is_empty() {
        return Err(KalmarError::EmptyInput("queries"));
    }
    let total: f64 = queries
        .iter()
        .map(|hits| {
            hits.iter()
                .position(|&h| h)
                .map_or(0.0, |idx| 1.0 / (idx + 1) as f64)
        })
        .sum();
    Ok(total / queries.len() as f64)
}

/// Fraction of queries that have at least one relevant item in the top `k`.
pub fn hit_rate_at_k(queries: &[&[bool]], k: usize) -> Result<f64> {
    if queries.is_empty() {
        return Err(KalmarError::EmptyInput("queries"));
    }
    if k == 0 {
        return Err(KalmarError::InvalidParameter {
            name: "k",
            reason: "must be >= 1".into(),
        });
    }
    let hits = queries
        .iter()
        .filter(|q| q.iter().take(k).any(|&h| h))
        .count();
    Ok(hits as f64 / queries.len() as f64)
}

/// Adjusted R² accounting for `n_features` predictors (`1 - (1 - r2) * (n - 1) / (n - p - 1)`).
///
/// # Examples
/// ```
/// use kalmar_metrics::adjusted_r2;
/// let ar2 = adjusted_r2(&[1.0, 2.0, 3.0, 4.0], &[1.0, 2.0, 3.0, 4.0], 1).unwrap();
/// assert!((ar2 - 1.0).abs() < 1e-12);
/// ```
pub fn adjusted_r2(y_true: &[f64], y_pred: &[f64], n_features: usize) -> Result<f64> {
    let n = y_true.len();
    if n <= n_features + 1 {
        return Err(KalmarError::InvalidParameter {
            name: "n_features",
            reason: "requires y_true.len() > n_features + 1".into(),
        });
    }
    let r2_val = r2_score(y_true, y_pred)?;
    let num = (1.0 - r2_val) * (n - 1) as f64;
    let den = (n - n_features - 1) as f64;
    Ok(1.0 - num / den)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn probability_and_ranking_domains() {
        let labels = [false, true];
        for p in [
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
            -0.1,
            2.0,
            0.0,
            1.0,
        ] {
            let scores = [0.0, p];
            let valid = (0.0..=1.0).contains(&p);
            assert_eq!(log_loss(&labels, &scores).is_ok(), valid);
            assert_eq!(brier_score(&labels, &scores).is_ok(), valid);
            assert_eq!(
                expected_calibration_error(&labels, &scores, 2).is_ok(),
                valid
            );
            assert_eq!(roc_auc(&labels, &scores).is_ok(), p.is_finite());
            assert_eq!(average_precision(&labels, &scores).is_ok(), p.is_finite());
        }
    }

    #[test]
    fn ndcg_handles_extreme_grades() {
        for grade in [1024.0, f64::MAX, 3.0] {
            assert_eq!(ndcg_at_k(&[grade], 1).unwrap(), 1.0);
        }
        for grade in [f64::NAN, f64::INFINITY, -1.0] {
            assert!(ndcg_at_k(&[grade], 1).is_err());
        }
        assert_eq!(ndcg_at_k(&[0.0], 1).unwrap(), 0.0);
    }

    #[test]
    fn classification_basics() {
        let yt = [true, true, false, false];
        let yp = [true, false, false, true];
        assert!((accuracy(&yt, &yp).unwrap() - 0.5).abs() < 1e-12);
        assert!((precision(&yt, &yp).unwrap() - 0.5).abs() < 1e-12);
        assert!((recall(&yt, &yp).unwrap() - 0.5).abs() < 1e-12);
        assert!((f1_score(&yt, &yp).unwrap() - 0.5).abs() < 1e-12);
    }

    #[test]
    fn probabilistic_metrics() {
        let yt = [true, false, true, false];
        let ys = [0.9, 0.1, 0.8, 0.2];
        assert!((roc_auc(&yt, &ys).unwrap() - 1.0).abs() < 1e-12);
        assert!(brier_score(&yt, &ys).unwrap() < 0.05);
        assert!(log_loss(&yt, &ys).unwrap() < 0.25);
    }

    #[test]
    fn regression_basics() {
        let yt = [1.0, 2.0, 3.0];
        let yp = [1.0, 2.0, 3.0];
        assert!(mse(&yt, &yp).unwrap().abs() < 1e-12);
        assert!(rmse(&yt, &yp).unwrap().abs() < 1e-12);
        assert!(mae(&yt, &yp).unwrap().abs() < 1e-12);
        assert!((r2_score(&yt, &yp).unwrap() - 1.0).abs() < 1e-12);
    }

    #[test]
    fn ranking_metrics() {
        let q1 = [false, true, false];
        let q2 = [true, false, false];
        assert!((mrr(&[&q1, &q2]).unwrap() - 0.75).abs() < 1e-12);
        assert!((ndcg_at_k(&[3.0, 2.0, 1.0], 3).unwrap() - 1.0).abs() < 1e-12);
    }

    #[test]
    fn average_precision_matches_scikit_learn_with_ties() {
        let y = [false, false, true, true, false, true, false, true];
        let s = [0.1, 0.4, 0.35, 0.8, 0.4, 0.4, 0.2, 0.9];
        assert!((average_precision(&y, &s).unwrap() - 0.8166666666666667).abs() < 1e-12);
        assert!(average_precision(&[false], &[0.5]).is_err());
    }

    #[test]
    fn calibration_error_averages_bin_gaps() {
        // Bin [0, 0.5): mean probability 0.2, no positives. Bin [0.5, 1]: 0.9 against 0.5.
        let y = [false, false, true, false];
        let p = [0.1, 0.3, 0.8, 1.0];
        assert!((expected_calibration_error(&y, &p, 2).unwrap() - 0.3).abs() < 1e-12);
        assert!(expected_calibration_error(&y, &[0.1, 0.3, 0.8, 1.1], 2).is_err());
    }

    #[test]
    fn retrieval_metrics_at_k() {
        let hits = [true, false, true];
        assert!((precision_at_k(&hits, 2).unwrap() - 0.5).abs() < 1e-12);
        assert!((precision_at_k(&hits, 4).unwrap() - 0.5).abs() < 1e-12);
        assert!((recall_at_k(&hits, 3, 4).unwrap() - 0.5).abs() < 1e-12);
        assert!(recall_at_k(&hits, 3, 1).is_err());
        assert!(precision_at_k(&hits, 0).is_err());
    }

    #[test]
    fn clustering_scores_match_scikit_learn() {
        #[rustfmt::skip]
        let data = vec![
            0.0, 0.0, 0.0, 1.0, 1.0, 0.0,
            8.0, 8.0, 8.0, 9.0, 9.0, 8.0,
            4.0, 4.0,
        ];
        let x = Matrix::new(7, 2, data).unwrap();
        let labels = [7, 7, 7, 2, 2, 2, 5];
        assert!((silhouette_score(&x, &labels).unwrap() - 0.6837952975562581).abs() < 1e-12);
        assert!((davies_bouldin_score(&x, &labels).unwrap() - 0.1226260253416609).abs() < 1e-12);
        assert!(silhouette_score(&x, &[1; 7]).is_err());
        assert!(davies_bouldin_score(&x, &[1, 2]).is_err());
    }

    #[test]
    fn extended_classification_and_regression_metrics() {
        let yt = [true, true, false, false];
        let yp = [true, true, false, true];
        assert!((specificity(&yt, &yp).unwrap() - 0.5).abs() < 1e-12);
        assert!((balanced_accuracy(&yt, &yp).unwrap() - 0.75).abs() < 1e-12);
        assert!(matthews_corrcoef(&yt, &yp).unwrap() > 0.5);

        let y = [1.0, 2.0, 4.0];
        let p = [1.0, 2.0, 4.0];
        assert!(mape(&y, &p, 1e-12).unwrap().abs() < 1e-12);
        assert!(smape(&y, &p, 1e-12).unwrap().abs() < 1e-12);
        assert!((explained_variance(&y, &p).unwrap() - 1.0).abs() < 1e-12);
    }

    #[test]
    fn mrr_and_hit_rate() {
        let q1: &[bool] = &[false, true, false];
        let q2: &[bool] = &[true, false, false];
        let q3: &[bool] = &[false, false, false];
        let mrr = mean_reciprocal_rank(&[q1, q2, q3]).unwrap();
        assert!((mrr - 0.5).abs() < 1e-12);
        let hr1 = hit_rate_at_k(&[q1, q2, q3], 1).unwrap();
        assert!((hr1 - (1.0 / 3.0)).abs() < 1e-12);
        let hr2 = hit_rate_at_k(&[q1, q2, q3], 2).unwrap();
        assert!((hr2 - (2.0 / 3.0)).abs() < 1e-12);
    }
}
