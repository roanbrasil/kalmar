//! Class label handling shared by the classifiers.

/// Sorted distinct labels, and each label as an index into them.
pub(crate) fn encode(y: &[usize]) -> (Vec<usize>, Vec<usize>) {
    let mut classes = y.to_vec();
    classes.sort_unstable();
    classes.dedup();
    let encoded = y
        .iter()
        .map(|label| classes.partition_point(|c| c < label))
        .collect();
    (classes, encoded)
}

/// Label with the highest probability. Ties go to the smaller label.
pub(crate) fn most_likely(classes: &[usize], probabilities: &[f64]) -> usize {
    let mut best = 0;
    for (i, p) in probabilities.iter().enumerate() {
        if *p > probabilities[best] {
            best = i;
        }
    }
    classes[best]
}

/// Turns log scores into probabilities without overflow, and returns the log of the sum of their
/// exponentials.
pub(crate) fn softmax(scores: &mut [f64]) -> f64 {
    let max = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mut total = 0.0;
    for s in scores.iter_mut() {
        *s = (*s - max).exp();
        total += *s;
    }
    scores.iter_mut().for_each(|s| *s /= total);
    max + total.ln()
}
