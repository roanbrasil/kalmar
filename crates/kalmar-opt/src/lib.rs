//! Hyperparameter optimization utilities for Kalmar:
//! - [`grid_search`]: exhaustive search over discrete parameter grids
//! - [`random_search`]: deterministic random search over continuous/discrete spaces

/// Search space specification for a single hyperparameter.
#[derive(Debug, Clone, PartialEq)]
pub enum ParamSpace {
    /// Finite set of candidate values.
    Discrete(Vec<f64>),
    /// Uniform continuous range `[low, high]`.
    Uniform { low: f64, high: f64 },
    /// Log-uniform continuous range `[low, high]` (`low > 0`).
    LogUniform { low: f64, high: f64 },
}

/// Evaluation outcome of a single hyperparameter trial.
#[derive(Debug, Clone, PartialEq)]
pub struct TrialResult {
    pub params: Vec<f64>,
    pub score: f64,
}

/// Summary of an optimization study.
#[derive(Debug, Clone, PartialEq)]
pub struct StudyResult {
    pub best: Option<TrialResult>,
    pub trials: Vec<TrialResult>,
}

/// Minimal deterministic xorshift64 PRNG.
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

    fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) / ((1u64 << 53) as f64)
    }
}

fn cartesian(grids: &[Vec<f64>]) -> Vec<Vec<f64>> {
    if grids.is_empty() {
        return Vec::new();
    }
    let mut acc = vec![Vec::new()];
    for g in grids {
        if g.is_empty() {
            return Vec::new();
        }
        let mut next = Vec::with_capacity(acc.len() * g.len());
        for prefix in &acc {
            for &val in g {
                let mut row = prefix.clone();
                row.push(val);
                next.push(row);
            }
        }
        acc = next;
    }
    acc
}

/// Whether `score` beats the best trial so far. A NaN score never becomes the best trial.
fn improves(best: &Option<TrialResult>, score: f64) -> bool {
    !score.is_nan() && best.as_ref().is_none_or(|b| score > b.score)
}

/// Exhaustive grid search maximizing `objective`.
pub fn grid_search<F>(grids: &[Vec<f64>], objective: F) -> StudyResult
where
    F: Fn(&[f64]) -> f64,
{
    let combos = cartesian(grids);
    let mut trials = Vec::with_capacity(combos.len());
    let mut best: Option<TrialResult> = None;

    for params in combos {
        let score = objective(&params);
        let trial = TrialResult { params, score };
        if improves(&best, trial.score) {
            best = Some(trial.clone());
        }
        trials.push(trial);
    }

    StudyResult { best, trials }
}

/// Deterministic random search maximizing `objective`.
pub fn random_search<F>(
    spaces: &[ParamSpace],
    n_trials: usize,
    seed: u64,
    objective: F,
) -> StudyResult
where
    F: Fn(&[f64]) -> f64,
{
    let has_empty_space = spaces
        .iter()
        .any(|s| matches!(s, ParamSpace::Discrete(v) if v.is_empty()));
    if spaces.is_empty() || has_empty_space || n_trials == 0 {
        return StudyResult {
            best: None,
            trials: Vec::new(),
        };
    }

    let mut rng = Rng::new(seed);
    let mut trials = Vec::with_capacity(n_trials);
    let mut best: Option<TrialResult> = None;

    for _ in 0..n_trials {
        let mut params = Vec::with_capacity(spaces.len());
        for space in spaces {
            let val = match space {
                ParamSpace::Discrete(vals) => {
                    let idx = (rng.next_u64() as usize) % vals.len();
                    vals[idx]
                }
                ParamSpace::Uniform { low, high } => low + (high - low) * rng.next_f64(),
                ParamSpace::LogUniform { low, high } => {
                    let ln_low = low.ln();
                    let ln_high = high.ln();
                    (ln_low + (ln_high - ln_low) * rng.next_f64()).exp()
                }
            };
            params.push(val);
        }
        let score = objective(&params);
        let trial = TrialResult { params, score };
        if improves(&best, trial.score) {
            best = Some(trial.clone());
        }
        trials.push(trial);
    }

    StudyResult { best, trials }
}

/// Guided search (Optuna-style warm-up + local refinement around best trial).
pub fn guided_search<F>(
    spaces: &[ParamSpace],
    warmup_trials: usize,
    refine_trials: usize,
    seed: u64,
    objective: F,
) -> StudyResult
where
    F: Fn(&[f64]) -> f64,
{
    let mut study = random_search(spaces, warmup_trials, seed, &objective);
    let Some(best_so_far) = study.best.clone() else {
        return study;
    };
    let mut rng = Rng::new(seed ^ 0xA5A5_5A5A);
    let mut best = Some(best_so_far);

    for _ in 0..refine_trials {
        let anchor = best.as_ref().expect("best exists").params.clone();
        let mut params = Vec::with_capacity(spaces.len());
        for (i, space) in spaces.iter().enumerate() {
            let val = match space {
                ParamSpace::Discrete(vals) => {
                    if rng.next_f64() < 0.7 {
                        anchor[i]
                    } else {
                        vals[(rng.next_u64() as usize) % vals.len()]
                    }
                }
                ParamSpace::Uniform { low, high } => {
                    let radius = 0.15 * (high - low);
                    let delta = (2.0 * rng.next_f64() - 1.0) * radius;
                    (anchor[i] + delta).clamp(*low, *high)
                }
                ParamSpace::LogUniform { low, high } => {
                    let ln_low = low.ln();
                    let ln_high = high.ln();
                    let radius = 0.15 * (ln_high - ln_low);
                    let delta = (2.0 * rng.next_f64() - 1.0) * radius;
                    (anchor[i].ln() + delta).clamp(ln_low, ln_high).exp()
                }
            };
            params.push(val);
        }
        let score = objective(&params);
        let trial = TrialResult { params, score };
        if improves(&best, trial.score) {
            best = Some(trial.clone());
        }
        study.trials.push(trial);
    }

    study.best = best;
    study
}

/// Successive Halving pruner (Hyperband/Optuna-style): given `(config_id, score)` pairs,
/// keeps the top `ceil(n / eta)` highest-scoring configurations (minimum 1).
///
/// # Examples
/// ```
/// use kalmar_opt::successive_halving_select;
/// let kept = successive_halving_select(&[(0, 0.2), (1, 0.9), (2, 0.5), (3, 0.8)], 2);
/// assert_eq!(kept, vec![1, 3]);
/// ```
pub fn successive_halving_select(scores: &[(usize, f64)], eta: usize) -> Vec<usize> {
    if scores.is_empty() || eta <= 1 {
        return scores.iter().map(|(id, _)| *id).collect();
    }
    let mut ranked: Vec<(usize, f64)> = scores
        .iter()
        .copied()
        .filter(|(_, s)| !s.is_nan())
        .collect();
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
    let keep = ranked.len().div_ceil(eta).max(1);
    ranked.into_iter().take(keep).map(|(id, _)| id).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grid_search_finds_optimum() {
        let grids = vec![vec![-1.0, 0.0, 1.0, 2.0], vec![0.0, 1.0, 3.0]];
        let study = grid_search(&grids, |p| -((p[0] - 1.0).powi(2) + (p[1] - 3.0).powi(2)));
        assert_eq!(study.trials.len(), 12);
        let best = study.best.unwrap();
        assert_eq!(best.params, vec![1.0, 3.0]);
        assert!((best.score - 0.0).abs() < 1e-12);
    }

    #[test]
    fn random_search_improves_near_optimum() {
        let spaces = vec![
            ParamSpace::Uniform {
                low: -5.0,
                high: 5.0,
            },
            ParamSpace::LogUniform {
                low: 0.01,
                high: 10.0,
            },
        ];
        let study = random_search(&spaces, 200, 42, |p| {
            -((p[0] - 2.0).powi(2) + (p[1] - 1.0).powi(2))
        });
        assert_eq!(study.trials.len(), 200);
        let best = study.best.unwrap();
        assert!(best.score > -0.5);
    }

    #[test]
    fn nan_scores_and_empty_spaces_are_ignored() {
        let grid = grid_search(
            &[vec![0.0, 1.0]],
            |p| if p[0] == 0.0 { f64::NAN } else { 1.0 },
        );
        assert_eq!(grid.best.unwrap().score, 1.0);
        let empty = random_search(&[ParamSpace::Discrete(vec![])], 3, 1, |_| 0.0);
        assert!(empty.best.is_none() && empty.trials.is_empty());
    }
}
