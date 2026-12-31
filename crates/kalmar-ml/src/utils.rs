//! General ML utilities: balanced class weights, row normalization, and vector scaling.

use std::collections::BTreeMap;

/// Computes balanced class weights: `n_samples / (n_classes * count(c))`.
pub fn class_weights_balanced(labels: &[usize]) -> BTreeMap<usize, f64> {
    let mut counts: BTreeMap<usize, usize> = BTreeMap::new();
    for &lbl in labels {
        *counts.entry(lbl).or_insert(0) += 1;
    }
    let n = labels.len() as f64;
    let k = counts.len() as f64;
    counts
        .into_iter()
        .map(|(c, cnt)| (c, n / (k * cnt as f64)))
        .collect()
}

/// Converts class indices into binary one-vs-rest indicators for `positive_class`.
pub fn label_binarize(labels: &[usize], positive_class: usize) -> Vec<bool> {
    labels.iter().map(|&l| l == positive_class).collect()
}

/// Standardizes a slice in-place to zero mean and unit variance (returns a new `Vec`).
pub fn standardize_slice(xs: &[f64]) -> Vec<f64> {
    if xs.is_empty() {
        return Vec::new();
    }
    let n = xs.len() as f64;
    let mean = xs.iter().sum::<f64>() / n;
    let var = xs.iter().map(|&v| (v - mean).powi(2)).sum::<f64>() / n;
    let std = var.sqrt();
    if std == 0.0 {
        return vec![0.0; xs.len()];
    }
    xs.iter().map(|&v| (v - mean) / std).collect()
}

/// Fraction of exact matches between `y_true` and `y_pred`.
pub fn accuracy_ratio<T: PartialEq>(y_true: &[T], y_pred: &[T]) -> f64 {
    if y_true.is_empty() || y_true.len() != y_pred.len() {
        return 0.0;
    }
    let ok = y_true.iter().zip(y_pred).filter(|(a, b)| a == b).count();
    ok as f64 / y_true.len() as f64
}

/// Misclassification error rate (`1.0 - accuracy_ratio`).
pub fn error_rate<T: PartialEq>(y_true: &[T], y_pred: &[T]) -> f64 {
    1.0 - accuracy_ratio(y_true, y_pred)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ml_utils_work_as_expected() {
        let w = class_weights_balanced(&[0, 0, 0, 1]);
        assert!((w[&1] - 2.0).abs() < 1e-12);
        assert!((w[&0] - (4.0 / 6.0)).abs() < 1e-12);
        assert_eq!(label_binarize(&[0, 1, 2], 1), vec![false, true, false]);
        let s = standardize_slice(&[1.0, 2.0, 3.0]);
        assert!(s.iter().sum::<f64>().abs() < 1e-12);
        assert!((accuracy_ratio(&[1, 2, 3], &[1, 2, 0]) - (2.0 / 3.0)).abs() < 1e-12);
        assert!((error_rate(&[1, 2, 3], &[1, 2, 0]) - (1.0 / 3.0)).abs() < 1e-12);
    }
}
