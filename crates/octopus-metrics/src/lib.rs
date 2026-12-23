//! Evaluation metrics for classification, regression, and ranking / RAG.

use octopus_core::{OctopusError, Result};

fn check_same_non_empty<T, U>(y_true: &[T], y_pred: &[U]) -> Result<()> {
    if y_true.is_empty() {
        return Err(OctopusError::EmptyInput("y_true"));
    }
    if y_true.len() != y_pred.len() {
        return Err(OctopusError::LengthMismatch {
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

/// Binary cross-entropy / log-loss with probability clipping.
pub fn log_loss(y_true: &[bool], y_prob: &[f64]) -> Result<f64> {
    check_same_non_empty(y_true, y_prob)?;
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
    check_same_non_empty(y_true, y_prob)?;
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
    check_same_non_empty(y_true, y_score)?;
    let mut pairs: Vec<(f64, bool)> = y_score
        .iter()
        .copied()
        .zip(y_true.iter().copied())
        .collect();
    pairs.sort_by(|a, b| a.0.total_cmp(&b.0));

    let n_pos = y_true.iter().filter(|&&t| t).count();
    let n_neg = y_true.len() - n_pos;
    if n_pos == 0 || n_neg == 0 {
        return Err(OctopusError::InvalidParameter {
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
        return Err(OctopusError::EmptyInput("ranked_relevances"));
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

/// Normalized Discounted Cumulative Gain at cutoff `k` (`NDCG@k`).
pub fn ndcg_at_k(relevances: &[f64], k: usize) -> Result<f64> {
    if relevances.is_empty() {
        return Err(OctopusError::EmptyInput("relevances"));
    }
    if k == 0 {
        return Err(OctopusError::InvalidParameter {
            name: "k",
            reason: "must be >= 1".into(),
        });
    }
    let dcg = |vals: &[f64]| -> f64 {
        vals.iter()
            .take(k)
            .enumerate()
            .map(|(i, &rel)| (2.0_f64.powf(rel) - 1.0) / (i as f64 + 2.0).log2())
            .sum()
    };
    let actual = dcg(relevances);
    let mut ideal_vals = relevances.to_vec();
    ideal_vals.sort_by(|a, b| b.total_cmp(a));
    let ideal = dcg(&ideal_vals);
    Ok(if ideal == 0.0 { 0.0 } else { actual / ideal })
}

#[cfg(test)]
mod tests {
    use super::*;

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
}
