//! Model-agnostic explainability utilities for Kalmar:
//! - [`permutation_importance`]: feature importance by score drop under shuffling
//! - [`partial_dependence`]: Partial Dependence (PDP) and Individual Conditional
//!   Expectation (ICE) curves

/// Result of permutation importance for a single feature.
#[derive(Debug, Clone, PartialEq)]
pub struct FeatureImportance {
    pub feature_index: usize,
    pub mean_drop: f64,
    pub std_drop: f64,
}

/// Result of Partial Dependence (PDP) and ICE computation for a single feature.
#[derive(Debug, Clone, PartialEq)]
pub struct PartialDependenceResult {
    pub feature_index: usize,
    pub grid: Vec<f64>,
    /// Mean prediction across all rows for each grid point (PDP).
    pub pdp: Vec<f64>,
    /// Per-row predictions across the grid: `ice[row_idx][grid_idx]`.
    pub ice: Vec<Vec<f64>>,
}

/// Minimal deterministic xorshift64 PRNG for reproducible shuffles.
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(if seed == 0 {
            0x9e37_79b9_7f4a_7c15
        } else {
            seed
        })
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn shuffle<T>(&mut self, slice: &mut [T]) {
        for i in (1..slice.len()).rev() {
            let j = (self.next_u64() as usize) % (i + 1);
            slice.swap(i, j);
        }
    }
}

/// Compute permutation importance for each feature column in `x`.
///
/// Higher `score_fn` is assumed to be better (e.g., R², accuracy, negative log-loss).
/// `mean_drop = baseline_score - permuted_score`.
pub fn permutation_importance<P, S>(
    x: &[Vec<f64>],
    y: &[f64],
    predict_fn: P,
    score_fn: S,
    n_repeats: usize,
    seed: u64,
) -> Vec<FeatureImportance>
where
    P: Fn(&[Vec<f64>]) -> Vec<f64>,
    S: Fn(&[f64], &[f64]) -> f64,
{
    if x.is_empty() || x[0].is_empty() || n_repeats == 0 {
        return Vec::new();
    }
    let n_rows = x.len();
    let n_features = x[0].len();

    let baseline_preds = predict_fn(x);
    let baseline = score_fn(y, &baseline_preds);

    let mut rng = Rng::new(seed);
    let mut results = Vec::with_capacity(n_features);

    for feat in 0..n_features {
        let mut col: Vec<f64> = x.iter().map(|row| row[feat]).collect();
        let mut drops = Vec::with_capacity(n_repeats);

        for _ in 0..n_repeats {
            rng.shuffle(&mut col);
            let mut x_perm = x.to_vec();
            for r in 0..n_rows {
                x_perm[r][feat] = col[r];
            }
            let preds = predict_fn(&x_perm);
            drops.push(baseline - score_fn(y, &preds));
        }

        let mean = drops.iter().sum::<f64>() / (n_repeats as f64);
        let var = drops.iter().map(|d| (d - mean) * (d - mean)).sum::<f64>() / (n_repeats as f64);

        results.push(FeatureImportance {
            feature_index: feat,
            mean_drop: mean,
            std_drop: var.sqrt(),
        });
    }

    results
}

/// Compute Partial Dependence (PDP) and ICE curves for `feature_index` over `grid`.
pub fn partial_dependence<P>(
    x: &[Vec<f64>],
    feature_index: usize,
    grid: &[f64],
    predict_fn: P,
) -> PartialDependenceResult
where
    P: Fn(&[Vec<f64>]) -> Vec<f64>,
{
    let n_rows = x.len();
    let n_grid = grid.len();
    let mut ice = vec![vec![0.0; n_grid]; n_rows];
    let mut pdp = vec![0.0; n_grid];

    if n_rows == 0 || n_grid == 0 {
        return PartialDependenceResult {
            feature_index,
            grid: grid.to_vec(),
            pdp,
            ice,
        };
    }

    for (g_idx, &val) in grid.iter().enumerate() {
        let mut x_mod = x.to_vec();
        for row in &mut x_mod {
            row[feature_index] = val;
        }
        let preds = predict_fn(&x_mod);
        let mut sum = 0.0;
        for (r_idx, &p) in preds.iter().enumerate() {
            ice[r_idx][g_idx] = p;
            sum += p;
        }
        pdp[g_idx] = sum / (n_rows as f64);
    }

    PartialDependenceResult {
        feature_index,
        grid: grid.to_vec(),
        pdp,
        ice,
    }
}

/// Computes single-feature marginal attributions (KernelSHAP-style baseline ablation)
/// for `instance` relative to `baseline`: `phi[i] = f(baseline with x_i) - f(baseline)`.
pub fn baseline_attributions<P>(baseline: &[f64], instance: &[f64], predict_fn: P) -> Vec<f64>
where
    P: Fn(&[Vec<f64>]) -> Vec<f64>,
{
    if baseline.is_empty() || baseline.len() != instance.len() {
        return Vec::new();
    }
    let base_pred = predict_fn(&[baseline.to_vec()])[0];
    (0..baseline.len())
        .map(|i| {
            let mut row = baseline.to_vec();
            row[i] = instance[i];
            predict_fn(&[row])[0] - base_pred
        })
        .collect()
}

/// Computes exact Shapley values for an `instance` against a `baseline` reference vector.
///
/// Intended for small feature counts (`m <= 12`, since it evaluates `2^m` coalitions).
/// For each feature `i`, returns its marginal contribution averaged over all subsets.
///
/// # Examples
/// ```
/// use kalmar_xai::kernel_shap;
/// let phi = kernel_shap(&[2.0, 3.0], &[0.0, 0.0], |rows| {
///     rows.iter().map(|r| 2.0 * r[0] + 5.0 * r[1]).collect()
/// });
/// assert!((phi[0] - 4.0).abs() < 1e-10);
/// assert!((phi[1] - 15.0).abs() < 1e-10);
/// ```
pub fn kernel_shap<P>(instance: &[f64], baseline: &[f64], predict_fn: P) -> Vec<f64>
where
    P: Fn(&[Vec<f64>]) -> Vec<f64>,
{
    let m = instance.len();
    if m == 0 || baseline.len() != m {
        return Vec::new();
    }
    let n_masks = 1usize << m;
    let mut coalitions = Vec::with_capacity(n_masks);
    for mask in 0..n_masks {
        let mut row = Vec::with_capacity(m);
        for i in 0..m {
            if (mask & (1 << i)) != 0 {
                row.push(instance[i]);
            } else {
                row.push(baseline[i]);
            }
        }
        coalitions.push(row);
    }
    let preds = predict_fn(&coalitions);

    let mut fact = vec![1.0_f64; m + 1];
    for i in 1..=m {
        fact[i] = fact[i - 1] * i as f64;
    }

    let mut phi = vec![0.0_f64; m];
    for (i, phi_i) in phi.iter_mut().enumerate().take(m) {
        let bit = 1usize << i;
        for mask in 0..n_masks {
            if (mask & bit) != 0 {
                continue;
            }
            let s = mask.count_ones() as usize;
            let weight = fact[s] * fact[m - s - 1] / fact[m];
            *phi_i += weight * (preds[mask | bit] - preds[mask]);
        }
    }
    phi
}

/// Approximates Shapley values using deterministic random permutation sampling.
///
/// Scales linearly with `n_samples * m`, making it practical when `m > 12`
/// (where exact [`kernel_shap`] becomes intractable).
///
/// # Examples
/// ```
/// use kalmar_xai::kernel_shap_sampled;
/// let phi = kernel_shap_sampled(&[2.0, 3.0], &[0.0, 0.0], 64, 42, |rows| {
///     rows.iter().map(|r| 2.0 * r[0] + 5.0 * r[1]).collect()
/// });
/// assert!((phi[0] - 4.0).abs() < 1e-10);
/// assert!((phi[1] - 15.0).abs() < 1e-10);
/// ```
pub fn kernel_shap_sampled<P>(
    instance: &[f64],
    baseline: &[f64],
    n_samples: usize,
    seed: u64,
    predict_fn: P,
) -> Vec<f64>
where
    P: Fn(&[Vec<f64>]) -> Vec<f64>,
{
    let m = instance.len();
    if m == 0 || baseline.len() != m || n_samples == 0 {
        return Vec::new();
    }
    let mut rng = Rng::new(seed);
    let mut order: Vec<usize> = (0..m).collect();
    let mut phi = vec![0.0_f64; m];

    for _ in 0..n_samples {
        rng.shuffle(&mut order);
        let mut batch = Vec::with_capacity(m + 1);
        let mut current = baseline.to_vec();
        batch.push(current.clone());
        for &feat in &order {
            current[feat] = instance[feat];
            batch.push(current.clone());
        }
        let preds = predict_fn(&batch);
        for (step, &feat) in order.iter().enumerate() {
            phi[feat] += preds[step + 1] - preds[step];
        }
    }
    for v in &mut phi {
        *v /= n_samples as f64;
    }
    phi
}

#[cfg(test)]
mod tests {
    use super::*;

    fn neg_mse(y: &[f64], preds: &[f64]) -> f64 {
        let mse: f64 = y
            .iter()
            .zip(preds.iter())
            .map(|(a, b)| (a - b) * (a - b))
            .sum::<f64>()
            / (y.len() as f64);
        -mse
    }

    #[test]
    fn permutation_importance_ranks_stronger_feature_higher() {
        // y = 10 * x0 + 0 * x1
        let x = vec![
            vec![0.0, 1.0],
            vec![1.0, 2.0],
            vec![2.0, 3.0],
            vec![3.0, 4.0],
            vec![4.0, 5.0],
        ];
        let y: Vec<f64> = x.iter().map(|r| 10.0 * r[0]).collect();
        let predict = |rows: &[Vec<f64>]| rows.iter().map(|r| 10.0 * r[0]).collect();

        let imp = permutation_importance(&x, &y, predict, neg_mse, 5, 42);
        assert_eq!(imp.len(), 2);
        assert!(imp[0].mean_drop > 1.0);
        assert!((imp[1].mean_drop).abs() < 1e-12);
    }

    #[test]
    fn partial_dependence_linear_model() {
        let x = vec![vec![0.0, 2.0], vec![1.0, 4.0]];
        let predict = |rows: &[Vec<f64>]| rows.iter().map(|r| 3.0 * r[0] + r[1]).collect();
        let grid = vec![0.0, 1.0, 2.0];

        let res = partial_dependence(&x, 0, &grid, predict);
        assert_eq!(res.grid, grid);
        // Mean of x1 is 3.0, so PDP(x0) = 3*x0 + 3
        assert!((res.pdp[0] - 3.0).abs() < 1e-12);
        assert!((res.pdp[1] - 6.0).abs() < 1e-12);
        assert!((res.pdp[2] - 9.0).abs() < 1e-12);
        // Row 0 ICE: 3*x0 + 2
        assert!((res.ice[0][2] - 8.0).abs() < 1e-12);
    }

    #[test]
    fn kernel_shap_exact_for_linear_additive_model() {
        // f(x) = 2*x0 + 5*x1, baseline = [0, 0], instance = [3, 4] -> f = 26
        let predict = |rows: &[Vec<f64>]| rows.iter().map(|r| 2.0 * r[0] + 5.0 * r[1]).collect();
        let phi = kernel_shap(&[3.0, 4.0], &[0.0, 0.0], predict);
        assert_eq!(phi.len(), 2);
        assert!((phi[0] - 6.0).abs() < 1e-10);
        assert!((phi[1] - 20.0).abs() < 1e-10);
    }
}
