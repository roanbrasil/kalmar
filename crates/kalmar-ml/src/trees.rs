//! CART decision trees and random forests.
//!
//! Split candidates come from feature columns that are sorted once per tree, so each level of a
//! tree costs `O(rows * features)`.

use kalmar_core::{Estimator, KalmarError, Matrix, Predictor, ProbabilisticPredictor, Result};

use crate::check;
use crate::rng::Lcg;

/// Limits on tree growth.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Growth {
    pub max_depth: usize,
    pub min_samples_split: usize,
    pub min_samples_leaf: usize,
}

/// Training matrix by columns, with the row order that sorts each column.
pub(crate) struct SortedColumns {
    values: Vec<Vec<f64>>,
    order: Vec<Vec<usize>>,
}

impl SortedColumns {
    /// Uses the given rows of `x`, which may repeat.
    pub fn new(x: &Matrix, rows: &[usize]) -> Self {
        let values: Vec<Vec<f64>> = (0..x.cols)
            .map(|c| rows.iter().map(|&r| x.data[r * x.cols + c]).collect())
            .collect();
        let order = values
            .iter()
            .map(|column: &Vec<f64>| {
                let mut order: Vec<usize> = (0..rows.len()).collect();
                order.sort_by(|&a, &b| column[a].total_cmp(&column[b]));
                order
            })
            .collect();
        Self { values, order }
    }
}

#[derive(Debug, Clone, Copy)]
enum Node {
    /// Index into [`Tree::leaves`].
    Leaf(usize),
    Split {
        feature: usize,
        threshold: f64,
        left: usize,
        right: usize,
    },
}

/// Tree whose leaves hold a mean target or the share of each class.
#[derive(Debug, Clone)]
pub(crate) struct Tree<L> {
    nodes: Vec<Node>,
    leaves: Vec<L>,
}

impl<L> Tree<L> {
    pub fn leaf(&self, row: &[f64]) -> &L {
        let mut node = 0;
        loop {
            match self.nodes[node] {
                Node::Leaf(leaf) => return &self.leaves[leaf],
                Node::Split {
                    feature,
                    threshold,
                    left,
                    right,
                } => {
                    node = if row[feature] <= threshold {
                        left
                    } else {
                        right
                    }
                }
            }
        }
    }
}

/// Running statistics of the targets on both sides of a candidate split.
pub(crate) trait Target {
    type Leaf;
    type Stats: Clone;

    fn stats(&self, rows: &[usize]) -> Self::Stats;
    /// Moves one row from the right side to the left side.
    fn shift(&self, row: usize, left: &mut Self::Stats, right: &mut Self::Stats);
    fn empty(&self, node: &Self::Stats) -> Self::Stats;
    /// Larger is better. Only comparable between splits of one node.
    fn score(&self, stats: &Self::Stats, n: usize) -> f64;
    fn is_pure(&self, rows: &[usize]) -> bool;
    fn leaf(&self, stats: &Self::Stats, n: usize) -> Self::Leaf;
}

/// Regression target, split by reduction of the squared error.
pub(crate) struct Mean<'a>(pub &'a [f64]);

/// Sum of the targets around `center`. Working around the node mean keeps small differences
/// between large targets.
#[derive(Clone)]
pub(crate) struct CenteredSum {
    center: f64,
    sum: f64,
}

impl Target for Mean<'_> {
    type Leaf = f64;
    type Stats = CenteredSum;

    fn stats(&self, rows: &[usize]) -> CenteredSum {
        let center = rows.iter().map(|&r| self.0[r]).sum::<f64>() / rows.len() as f64;
        let sum = rows.iter().map(|&r| self.0[r] - center).sum();
        CenteredSum { center, sum }
    }

    fn shift(&self, row: usize, left: &mut CenteredSum, right: &mut CenteredSum) {
        let delta = self.0[row] - left.center;
        left.sum += delta;
        right.sum -= delta;
    }

    fn empty(&self, node: &CenteredSum) -> CenteredSum {
        CenteredSum {
            center: node.center,
            sum: 0.0,
        }
    }

    fn score(&self, stats: &CenteredSum, n: usize) -> f64 {
        stats.sum * stats.sum / n as f64
    }

    fn is_pure(&self, rows: &[usize]) -> bool {
        rows.iter().all(|&r| self.0[r] == self.0[rows[0]])
    }

    fn leaf(&self, stats: &CenteredSum, n: usize) -> f64 {
        stats.center + stats.sum / n as f64
    }
}

/// Classification target with labels in `0..n_classes`, split by Gini impurity.
struct Gini<'a> {
    labels: &'a [usize],
    n_classes: usize,
}

#[derive(Clone)]
struct ClassCounts {
    counts: Vec<usize>,
    sum_of_squares: usize,
}

impl Target for Gini<'_> {
    type Leaf = Vec<f64>;
    type Stats = ClassCounts;

    fn stats(&self, rows: &[usize]) -> ClassCounts {
        let mut counts = vec![0; self.n_classes];
        rows.iter().for_each(|&r| counts[self.labels[r]] += 1);
        ClassCounts {
            sum_of_squares: counts.iter().map(|c| c * c).sum(),
            counts,
        }
    }

    fn shift(&self, row: usize, left: &mut ClassCounts, right: &mut ClassCounts) {
        let class = self.labels[row];
        left.sum_of_squares += 2 * left.counts[class] + 1;
        left.counts[class] += 1;
        right.sum_of_squares -= 2 * right.counts[class] - 1;
        right.counts[class] -= 1;
    }

    fn empty(&self, _node: &ClassCounts) -> ClassCounts {
        ClassCounts {
            counts: vec![0; self.n_classes],
            sum_of_squares: 0,
        }
    }

    fn score(&self, stats: &ClassCounts, n: usize) -> f64 {
        stats.sum_of_squares as f64 / n as f64
    }

    fn is_pure(&self, rows: &[usize]) -> bool {
        rows.iter().all(|&r| self.labels[r] == self.labels[rows[0]])
    }

    fn leaf(&self, stats: &ClassCounts, n: usize) -> Vec<f64> {
        stats.counts.iter().map(|&c| c as f64 / n as f64).collect()
    }
}

/// Random subset of features to try at each split.
struct FeatureSampler<'a> {
    rng: &'a mut Lcg,
    per_split: usize,
}

/// Grows a tree. Every node owns the same `start..end` range in the sorted order of each feature.
fn grow<T: Target>(
    data: &SortedColumns,
    target: &T,
    growth: Growth,
    mut sampler: Option<FeatureSampler>,
) -> Tree<T::Leaf> {
    let mut order = data.order.clone();
    let mut features: Vec<usize> = (0..order.len()).collect();
    let n_rows = order[0].len();
    let mut goes_left = vec![false; n_rows];
    let mut spill = Vec::with_capacity(n_rows);

    let mut tree = Tree {
        nodes: vec![Node::Leaf(0)],
        leaves: Vec::new(),
    };
    let mut pending = vec![(0, 0, n_rows, 0)];
    while let Some((node, start, end, depth)) = pending.pop() {
        let rows = &order[0][start..end];
        let stats = target.stats(rows);
        let can_split = depth < growth.max_depth
            && rows.len() >= growth.min_samples_split.max(2)
            && !target.is_pure(rows);

        let mut best: Option<Candidate> = None;
        if can_split {
            for tried in 0..features.len() {
                if let Some(s) = &mut sampler {
                    // Like scikit-learn, go past the sample size until some split is possible.
                    if tried >= s.per_split && best.is_some() {
                        break;
                    }
                    let pick = tried + s.rng.next_usize(features.len() - tried);
                    features.swap(tried, pick);
                }
                let feature = features[tried];
                let candidate = best_split(
                    &data.values[feature],
                    &order[feature][start..end],
                    target,
                    &stats,
                    growth.min_samples_leaf.max(1),
                );
                if let Some((score, threshold, n_left)) = candidate {
                    if best.as_ref().is_none_or(|b| score > b.score) {
                        best = Some(Candidate {
                            score,
                            feature,
                            threshold,
                            n_left,
                        });
                    }
                }
            }
        }

        let Some(split) = best else {
            tree.nodes[node] = Node::Leaf(tree.leaves.len());
            tree.leaves.push(target.leaf(&stats, end - start));
            continue;
        };

        let middle = start + split.n_left;
        for (i, &row) in order[split.feature][start..end].iter().enumerate() {
            goes_left[row] = i < split.n_left;
        }
        for column in &mut order {
            partition(&mut column[start..end], &goes_left, &mut spill);
        }
        let left = tree.nodes.len();
        tree.nodes.extend([Node::Leaf(0), Node::Leaf(0)]);
        tree.nodes[node] = Node::Split {
            feature: split.feature,
            threshold: split.threshold,
            left,
            right: left + 1,
        };
        pending.push((left + 1, middle, end, depth + 1));
        pending.push((left, start, middle, depth + 1));
    }
    tree
}

struct Candidate {
    score: f64,
    feature: usize,
    threshold: f64,
    n_left: usize,
}

/// Best `(score, threshold, rows on the left)` for one feature.
fn best_split<T: Target>(
    values: &[f64],
    rows: &[usize],
    target: &T,
    node: &T::Stats,
    min_leaf: usize,
) -> Option<(f64, f64, usize)> {
    let mut best: Option<(f64, f64, usize)> = None;
    let (mut left, mut right) = (target.empty(node), node.clone());
    for n_left in 1..rows.len() {
        target.shift(rows[n_left - 1], &mut left, &mut right);
        let n_right = rows.len() - n_left;
        if n_right < min_leaf {
            break;
        }
        let (low, high) = (values[rows[n_left - 1]], values[rows[n_left]]);
        if n_left < min_leaf || low >= high {
            continue;
        }
        let score = target.score(&left, n_left) + target.score(&right, n_right);
        if best.is_none_or(|b| score > b.0) {
            let middle = 0.5 * low + 0.5 * high;
            // The midpoint of two neighboring floats can round up to the higher one.
            let threshold = if middle < high { middle } else { low };
            best = Some((score, threshold, n_left));
        }
    }
    best
}

/// Moves the rows that go left to the front and keeps the order within both sides.
fn partition(rows: &mut [usize], goes_left: &[bool], spill: &mut Vec<usize>) {
    spill.clear();
    let mut next = 0;
    for i in 0..rows.len() {
        let row = rows[i];
        if goes_left[row] {
            rows[next] = row;
            next += 1;
        } else {
            spill.push(row);
        }
    }
    rows[next..].copy_from_slice(spill);
}

pub(crate) fn grow_regression(data: &SortedColumns, y: &[f64], growth: Growth) -> Tree<f64> {
    grow(data, &Mean(y), growth, None)
}

/// Sorted distinct labels, and each label as an index into them.
fn encode_labels(y: &[usize]) -> (Vec<usize>, Vec<usize>) {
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
fn most_likely(classes: &[usize], probabilities: &[f64]) -> usize {
    let mut best = 0;
    for (i, p) in probabilities.iter().enumerate() {
        if *p > probabilities[best] {
            best = i;
        }
    }
    classes[best]
}

/// CART classifier using Gini impurity (`sklearn.tree.DecisionTreeClassifier`).
#[derive(Debug, Clone, Copy)]
pub struct DecisionTreeClassifier {
    pub max_depth: usize,
    pub min_samples_split: usize,
    pub min_samples_leaf: usize,
}

impl Default for DecisionTreeClassifier {
    fn default() -> Self {
        Self {
            max_depth: 5,
            min_samples_split: 2,
            min_samples_leaf: 1,
        }
    }
}

#[derive(Debug, Clone)]
pub struct FittedDecisionTree {
    tree: Tree<Vec<f64>>,
    classes: Vec<usize>,
    n_features: usize,
}

impl FittedDecisionTree {
    /// Labels in the column order of `predict_proba`.
    pub fn classes(&self) -> &[usize] {
        &self.classes
    }
}

impl Estimator<Matrix, Vec<usize>> for DecisionTreeClassifier {
    type Fitted = FittedDecisionTree;

    fn fit(self, x: &Matrix, y: &Vec<usize>) -> Result<Self::Fitted> {
        check::training_input(x, y.len())?;
        let (classes, labels) = encode_labels(y);
        let rows: Vec<usize> = (0..x.rows).collect();
        let target = Gini {
            labels: &labels,
            n_classes: classes.len(),
        };
        let growth = Growth {
            max_depth: self.max_depth,
            min_samples_split: self.min_samples_split,
            min_samples_leaf: self.min_samples_leaf,
        };
        Ok(FittedDecisionTree {
            tree: grow(&SortedColumns::new(x, &rows), &target, growth, None),
            classes,
            n_features: x.cols,
        })
    }
}

impl ProbabilisticPredictor<Matrix> for FittedDecisionTree {
    fn predict_proba(&self, x: &Matrix) -> Result<Vec<Vec<f64>>> {
        check::n_features(x, self.n_features)?;
        Ok((0..x.rows)
            .map(|r| self.tree.leaf(x.row(r)).clone())
            .collect())
    }
}

impl Predictor<Matrix> for FittedDecisionTree {
    type Output = Vec<usize>;

    fn predict(&self, x: &Matrix) -> Result<Self::Output> {
        check::n_features(x, self.n_features)?;
        Ok((0..x.rows)
            .map(|r| most_likely(&self.classes, self.tree.leaf(x.row(r))))
            .collect())
    }
}

/// CART regressor using squared error (`sklearn.tree.DecisionTreeRegressor`).
#[derive(Debug, Clone, Copy)]
pub struct DecisionTreeRegressor {
    pub max_depth: usize,
    pub min_samples_split: usize,
    pub min_samples_leaf: usize,
}

impl Default for DecisionTreeRegressor {
    fn default() -> Self {
        Self {
            max_depth: 5,
            min_samples_split: 2,
            min_samples_leaf: 1,
        }
    }
}

#[derive(Debug, Clone)]
pub struct FittedDecisionTreeRegressor {
    tree: Tree<f64>,
    n_features: usize,
}

impl Estimator<Matrix, Vec<f64>> for DecisionTreeRegressor {
    type Fitted = FittedDecisionTreeRegressor;

    fn fit(self, x: &Matrix, y: &Vec<f64>) -> Result<Self::Fitted> {
        check::training_input(x, y.len())?;
        check::finite("y", y)?;
        let rows: Vec<usize> = (0..x.rows).collect();
        let growth = Growth {
            max_depth: self.max_depth,
            min_samples_split: self.min_samples_split,
            min_samples_leaf: self.min_samples_leaf,
        };
        Ok(FittedDecisionTreeRegressor {
            tree: grow_regression(&SortedColumns::new(x, &rows), y, growth),
            n_features: x.cols,
        })
    }
}

impl Predictor<Matrix> for FittedDecisionTreeRegressor {
    type Output = Vec<f64>;

    fn predict(&self, x: &Matrix) -> Result<Self::Output> {
        check::n_features(x, self.n_features)?;
        Ok((0..x.rows).map(|r| *self.tree.leaf(x.row(r))).collect())
    }
}

/// Random forest (`sklearn.ensemble.RandomForestClassifier`): trees grown on bootstrap samples
/// that try a random subset of the features at each split.
#[derive(Debug, Clone, Copy)]
pub struct RandomForestClassifier {
    pub n_estimators: usize,
    pub max_depth: usize,
    pub min_samples_split: usize,
    pub min_samples_leaf: usize,
    /// Features to try at each split. `None` uses the square root of the number of features.
    pub max_features: Option<usize>,
    pub seed: u64,
}

impl Default for RandomForestClassifier {
    fn default() -> Self {
        Self {
            n_estimators: 100,
            max_depth: usize::MAX,
            min_samples_split: 2,
            min_samples_leaf: 1,
            max_features: None,
            seed: 42,
        }
    }
}

#[derive(Debug, Clone)]
pub struct FittedRandomForest {
    trees: Vec<Tree<Vec<f64>>>,
    classes: Vec<usize>,
    n_features: usize,
}

impl FittedRandomForest {
    /// Labels in the column order of `predict_proba`.
    pub fn classes(&self) -> &[usize] {
        &self.classes
    }
}

impl Estimator<Matrix, Vec<usize>> for RandomForestClassifier {
    type Fitted = FittedRandomForest;

    fn fit(self, x: &Matrix, y: &Vec<usize>) -> Result<Self::Fitted> {
        check::training_input(x, y.len())?;
        if self.n_estimators == 0 {
            return Err(KalmarError::InvalidParameter {
                name: "n_estimators",
                reason: "must be >= 1".into(),
            });
        }
        let per_split = self
            .max_features
            .unwrap_or_else(|| (x.cols as f64).sqrt() as usize);
        if per_split == 0 || per_split > x.cols {
            return Err(KalmarError::InvalidParameter {
                name: "max_features",
                reason: "must be in 1..=x.cols".into(),
            });
        }
        let growth = Growth {
            max_depth: self.max_depth,
            min_samples_split: self.min_samples_split,
            min_samples_leaf: self.min_samples_leaf,
        };
        let (classes, labels) = encode_labels(y);
        let mut rng = Lcg(self.seed);
        let trees = (0..self.n_estimators)
            .map(|_| {
                let rows: Vec<usize> = (0..x.rows).map(|_| rng.next_usize(x.rows)).collect();
                let labels: Vec<usize> = rows.iter().map(|&r| labels[r]).collect();
                let target = Gini {
                    labels: &labels,
                    n_classes: classes.len(),
                };
                let sampler = FeatureSampler {
                    rng: &mut rng,
                    per_split,
                };
                grow(
                    &SortedColumns::new(x, &rows),
                    &target,
                    growth,
                    Some(sampler),
                )
            })
            .collect();
        Ok(FittedRandomForest {
            trees,
            classes,
            n_features: x.cols,
        })
    }
}

impl ProbabilisticPredictor<Matrix> for FittedRandomForest {
    fn predict_proba(&self, x: &Matrix) -> Result<Vec<Vec<f64>>> {
        check::n_features(x, self.n_features)?;
        Ok((0..x.rows)
            .map(|r| {
                let mut mean = vec![0.0; self.classes.len()];
                for tree in &self.trees {
                    for (m, p) in mean.iter_mut().zip(tree.leaf(x.row(r))) {
                        *m += p / self.trees.len() as f64;
                    }
                }
                mean
            })
            .collect())
    }
}

impl Predictor<Matrix> for FittedRandomForest {
    type Output = Vec<usize>;

    fn predict(&self, x: &Matrix) -> Result<Self::Output> {
        Ok(self
            .predict_proba(x)?
            .iter()
            .map(|p| most_likely(&self.classes, p))
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fixtures::{assert_close, queries, samples};

    fn three_classes(x: &Matrix) -> Vec<usize> {
        (0..x.rows)
            .map(|r| {
                let row = x.row(r);
                usize::from(row[0] + row[1] > 1.0) + usize::from(row[2] > 0.7)
            })
            .collect()
    }

    #[test]
    fn regression_tree_matches_scikit_learn() {
        let (x, y) = samples();
        let model = DecisionTreeRegressor {
            max_depth: 4,
            min_samples_leaf: 3,
            ..Default::default()
        }
        .fit(&x, &y)
        .unwrap();
        assert_close(
            &model.predict(&queries()).unwrap(),
            &[-0.2764031243395852, 2.833415022969685, -0.0770323448396215],
        );
        let sum: f64 = model.predict(&x).unwrap().iter().map(|p| p * p).sum();
        assert_close(&[sum], &[252.89164076234843]);
    }

    #[test]
    fn classification_tree_matches_scikit_learn() {
        let (x, _) = samples();
        // Labels need not start at 0 or be contiguous.
        let y: Vec<usize> = three_classes(&x).iter().map(|c| 10 * c + 5).collect();
        let model = DecisionTreeClassifier {
            max_depth: 3,
            ..Default::default()
        }
        .fit(&x, &y)
        .unwrap();
        assert_eq!(model.classes(), [5, 15, 25]);
        assert_eq!(
            model.predict_proba(&queries()).unwrap(),
            [[0.3, 0.7, 0.0], [0.0, 1.0, 0.0], [0.0, 1.0, 0.0]]
        );
        let predicted = model.predict(&x).unwrap();
        assert_eq!(
            predicted.iter().zip(&y).filter(|(a, b)| a == b).count(),
            179
        );
        assert_eq!(model.tree.nodes.len(), 15);
    }

    #[test]
    fn tree_learns_xor_although_the_first_split_gains_nothing() {
        let x = Matrix::new(4, 2, vec![0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0]).unwrap();
        let y = vec![0, 1, 1, 0];
        let model = DecisionTreeClassifier::default().fit(&x, &y).unwrap();
        assert_eq!(model.predict(&x).unwrap(), y);
    }

    #[test]
    fn unlimited_depth_on_a_chain_shaped_tree_does_not_overflow_the_stack() {
        let n = 3000;
        let x = Matrix::new(n, 1, (0..n).map(|i| i as f64).collect()).unwrap();
        let y: Vec<f64> = (0..n).map(|i| 1.5_f64.powi(i as i32 / 5)).collect();
        let model = DecisionTreeRegressor {
            max_depth: usize::MAX,
            ..Default::default()
        }
        .fit(&x, &y)
        .unwrap();
        assert_eq!(model.predict(&x).unwrap(), y);
    }

    #[test]
    fn forest_samples_features_and_generalizes() {
        let (x, _) = samples();
        let y = three_classes(&x);
        let (n_train, cols) = (150, x.cols);
        let train = Matrix::new(n_train, cols, x.data[..n_train * cols].to_vec()).unwrap();
        let test = Matrix::new(50, cols, x.data[n_train * cols..].to_vec()).unwrap();
        let model = RandomForestClassifier::default()
            .fit(&train, &y[..n_train].to_vec())
            .unwrap();
        let hits = model
            .predict(&test)
            .unwrap()
            .iter()
            .zip(&y[n_train..])
            .filter(|(a, b)| a == b)
            .count();
        assert!(hits >= 40, "{hits} of 50");
        for p in model.predict_proba(&test).unwrap() {
            assert!((p.iter().sum::<f64>() - 1.0).abs() < 1e-12);
        }
        // With one random feature per split, the root cannot always be the strongest feature.
        let roots: std::collections::BTreeSet<usize> = model
            .trees
            .iter()
            .filter_map(|t| match t.nodes[0] {
                Node::Split { feature, .. } => Some(feature),
                Node::Leaf(_) => None,
            })
            .collect();
        assert_eq!(roots.len(), 3);
    }

    #[test]
    fn invalid_input_is_rejected() {
        let x = Matrix::new(2, 1, vec![f64::NAN, 1.0]).unwrap();
        assert!(DecisionTreeClassifier::default()
            .fit(&x, &vec![0, 1])
            .is_err());
        let x = Matrix::new(2, 1, vec![0.0, 1.0]).unwrap();
        let forest = RandomForestClassifier {
            max_features: Some(2),
            ..Default::default()
        };
        assert!(forest.fit(&x, &vec![0, 1]).is_err());
    }
}
