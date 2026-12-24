//! Tree-based classifiers: `DecisionTreeClassifier` (CART/Gini) and `RandomForestClassifier`.

use std::collections::HashMap;

use kalmar_core::{Estimator, KalmarError, Matrix, Predictor, Result};

fn majority_label(labels: &[usize], idxs: &[usize]) -> usize {
    let mut counts: HashMap<usize, usize> = HashMap::new();
    for &i in idxs {
        *counts.entry(labels[i]).or_insert(0) += 1;
    }
    counts
        .into_iter()
        .max_by(|a, b| a.1.cmp(&b.1).then_with(|| b.0.cmp(&a.0)))
        .map(|(l, _)| l)
        .unwrap_or(0)
}

fn gini_impurity(labels: &[usize], idxs: &[usize]) -> f64 {
    if idxs.is_empty() {
        return 0.0;
    }
    let mut counts: HashMap<usize, usize> = HashMap::new();
    for &i in idxs {
        *counts.entry(labels[i]).or_insert(0) += 1;
    }
    let n = idxs.len() as f64;
    1.0 - counts.values().map(|&c| (c as f64 / n).powi(2)).sum::<f64>()
}

#[derive(Debug, Clone)]
enum TreeNode {
    Leaf(usize),
    Split {
        feature: usize,
        threshold: f64,
        left: Box<TreeNode>,
        right: Box<TreeNode>,
    },
}

impl TreeNode {
    fn predict_row(&self, row: &[f64]) -> usize {
        match self {
            TreeNode::Leaf(label) => *label,
            TreeNode::Split {
                feature,
                threshold,
                left,
                right,
            } => {
                if row[*feature] <= *threshold {
                    left.predict_row(row)
                } else {
                    right.predict_row(row)
                }
            }
        }
    }
}

fn build_tree(
    x: &Matrix,
    y: &[usize],
    idxs: &[usize],
    depth: usize,
    max_depth: usize,
    min_samples_split: usize,
    features: &[usize],
) -> TreeNode {
    let default_label = majority_label(y, idxs);
    let current_gini = gini_impurity(y, idxs);
    if depth >= max_depth || idxs.len() < min_samples_split || current_gini == 0.0 {
        return TreeNode::Leaf(default_label);
    }

    let mut best_gain = 0.0;
    let mut best_split: Option<(usize, f64, Vec<usize>, Vec<usize>)> = None;
    let n = idxs.len() as f64;

    for &f in features {
        let mut vals: Vec<f64> = idxs.iter().map(|&i| x.row(i)[f]).collect();
        vals.sort_by(|a, b| a.total_cmp(b));
        vals.dedup();
        if vals.len() < 2 {
            continue;
        }
        for w in vals.windows(2) {
            let threshold = 0.5 * (w[0] + w[1]);
            let mut left = Vec::new();
            let mut right = Vec::new();
            for &i in idxs {
                if x.row(i)[f] <= threshold {
                    left.push(i);
                } else {
                    right.push(i);
                }
            }
            if left.is_empty() || right.is_empty() {
                continue;
            }
            let weighted = (left.len() as f64 / n) * gini_impurity(y, &left)
                + (right.len() as f64 / n) * gini_impurity(y, &right);
            let gain = current_gini - weighted;
            if gain > best_gain {
                best_gain = gain;
                best_split = Some((f, threshold, left, right));
            }
        }
    }

    match best_split {
        Some((feature, threshold, left, right)) => TreeNode::Split {
            feature,
            threshold,
            left: Box::new(build_tree(
                x,
                y,
                &left,
                depth + 1,
                max_depth,
                min_samples_split,
                features,
            )),
            right: Box::new(build_tree(
                x,
                y,
                &right,
                depth + 1,
                max_depth,
                min_samples_split,
                features,
            )),
        },
        None => TreeNode::Leaf(default_label),
    }
}

/// CART Decision Tree classifier (`sklearn.tree.DecisionTreeClassifier`) using Gini impurity.
#[derive(Debug, Clone, Copy)]
pub struct DecisionTreeClassifier {
    pub max_depth: usize,
    pub min_samples_split: usize,
}

impl Default for DecisionTreeClassifier {
    fn default() -> Self {
        Self {
            max_depth: 5,
            min_samples_split: 2,
        }
    }
}

#[derive(Debug, Clone)]
pub struct FittedDecisionTree {
    root: TreeNode,
    n_features: usize,
}

impl Estimator<Matrix, Vec<usize>> for DecisionTreeClassifier {
    type Fitted = FittedDecisionTree;

    fn fit(self, x: &Matrix, y: &Vec<usize>) -> Result<Self::Fitted> {
        if x.rows == 0 || x.cols == 0 {
            return Err(KalmarError::EmptyInput("x"));
        }
        if x.rows != y.len() {
            return Err(KalmarError::LengthMismatch {
                expected: x.rows,
                got: y.len(),
            });
        }
        let idxs: Vec<usize> = (0..x.rows).collect();
        let features: Vec<usize> = (0..x.cols).collect();
        let root = build_tree(
            x,
            y,
            &idxs,
            0,
            self.max_depth,
            self.min_samples_split.max(2),
            &features,
        );
        Ok(FittedDecisionTree {
            root,
            n_features: x.cols,
        })
    }
}

impl Predictor<Matrix> for FittedDecisionTree {
    type Output = Vec<usize>;

    fn predict(&self, x: &Matrix) -> Result<Self::Output> {
        if x.cols != self.n_features {
            return Err(KalmarError::LengthMismatch {
                expected: self.n_features,
                got: x.cols,
            });
        }
        Ok((0..x.rows).map(|r| self.root.predict_row(x.row(r))).collect())
    }
}

/// Deterministic LCG for zero-dependency bootstrap sampling.
struct Lcg(u64);

impl Lcg {
    fn next_usize(&mut self, upper: usize) -> usize {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((self.0 >> 32) as usize) % upper
    }
}

/// Random Forest classifier (`sklearn.ensemble.RandomForestClassifier`) using bootstrap bagging.
#[derive(Debug, Clone, Copy)]
pub struct RandomForestClassifier {
    pub n_estimators: usize,
    pub max_depth: usize,
    pub min_samples_split: usize,
    pub seed: u64,
}

impl Default for RandomForestClassifier {
    fn default() -> Self {
        Self {
            n_estimators: 10,
            max_depth: 5,
            min_samples_split: 2,
            seed: 42,
        }
    }
}

#[derive(Debug, Clone)]
pub struct FittedRandomForest {
    trees: Vec<TreeNode>,
    n_features: usize,
}

impl Estimator<Matrix, Vec<usize>> for RandomForestClassifier {
    type Fitted = FittedRandomForest;

    fn fit(self, x: &Matrix, y: &Vec<usize>) -> Result<Self::Fitted> {
        if x.rows == 0 || x.cols == 0 {
            return Err(KalmarError::EmptyInput("x"));
        }
        if x.rows != y.len() {
            return Err(KalmarError::LengthMismatch {
                expected: x.rows,
                got: y.len(),
            });
        }
        if self.n_estimators == 0 {
            return Err(KalmarError::InvalidParameter {
                name: "n_estimators",
                reason: "must be >= 1".into(),
            });
        }
        let mut rng = Lcg(self.seed);
        let features: Vec<usize> = (0..x.cols).collect();
        let mut trees = Vec::with_capacity(self.n_estimators);
        for _ in 0..self.n_estimators {
            let boot: Vec<usize> = (0..x.rows).map(|_| rng.next_usize(x.rows)).collect();
            trees.push(build_tree(
                x,
                y,
                &boot,
                0,
                self.max_depth,
                self.min_samples_split.max(2),
                &features,
            ));
        }
        Ok(FittedRandomForest {
            trees,
            n_features: x.cols,
        })
    }
}

impl Predictor<Matrix> for FittedRandomForest {
    type Output = Vec<usize>;

    fn predict(&self, x: &Matrix) -> Result<Self::Output> {
        if x.cols != self.n_features {
            return Err(KalmarError::LengthMismatch {
                expected: self.n_features,
                got: x.cols,
            });
        }
        Ok((0..x.rows)
            .map(|r| {
                let row = x.row(r);
                let mut votes: HashMap<usize, usize> = HashMap::new();
                for tree in &self.trees {
                    *votes.entry(tree.predict_row(row)).or_insert(0) += 1;
                }
                votes
                    .into_iter()
                    .max_by(|a, b| a.1.cmp(&b.1).then_with(|| b.0.cmp(&a.0)))
                    .map(|(l, _)| l)
                    .unwrap_or(0)
            })
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decision_tree_separates_or_gate() {
        let x = Matrix::new(
            4,
            2,
            vec![0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0],
        )
        .unwrap();
        let y = vec![0, 1, 1, 1];
        let model = DecisionTreeClassifier {
            max_depth: 3,
            min_samples_split: 2,
        }
        .fit(&x, &y)
        .unwrap();
        assert_eq!(model.predict(&x).unwrap(), y);
    }

    #[test]
    fn random_forest_classifies_linearly_separable_data() {
        let x = Matrix::new(
            6,
            1,
            vec![0.0, 1.0, 2.0, 10.0, 11.0, 12.0],
        )
        .unwrap();
        let y = vec![0, 0, 0, 1, 1, 1];
        let model = RandomForestClassifier {
            n_estimators: 15,
            max_depth: 3,
            min_samples_split: 2,
            seed: 7,
        }
        .fit(&x, &y)
        .unwrap();
        assert_eq!(model.predict(&x).unwrap(), y);
    }
}
