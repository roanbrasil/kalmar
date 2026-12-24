//! Online / streaming ML and multi-armed bandits (`EpsilonGreedy`, `UCB1`).

use kalmar_core::{KalmarError, Result};

/// Streaming linear regressor updated one sample at a time via `partial_fit`.
#[derive(Debug, Clone)]
pub struct OnlineSGDRegressor {
    pub weights: Vec<f64>,
    pub bias: f64,
    pub lr: f64,
}

impl OnlineSGDRegressor {
    pub fn new(n_features: usize, lr: f64) -> Self {
        Self {
            weights: vec![0.0; n_features],
            bias: 0.0,
            lr,
        }
    }

    pub fn predict_one(&self, x: &[f64]) -> Result<f64> {
        if x.len() != self.weights.len() {
            return Err(KalmarError::LengthMismatch {
                expected: self.weights.len(),
                got: x.len(),
            });
        }
        Ok(x.iter()
            .zip(self.weights.iter())
            .map(|(a, b)| a * b)
            .sum::<f64>()
            + self.bias)
    }

    pub fn partial_fit(&mut self, x: &[f64], y: f64) -> Result<()> {
        let pred = self.predict_one(x)?;
        let err = pred - y;
        for (w, &xi) in self.weights.iter_mut().zip(x.iter()) {
            *w -= self.lr * err * xi;
        }
        self.bias -= self.lr * err;
        Ok(())
    }
}

/// Upper Confidence Bound (`UCB1`) bandit for adaptive A/B testing and LLM routing.
#[derive(Debug, Clone)]
pub struct UCB1 {
    pub counts: Vec<u64>,
    pub values: Vec<f64>,
    pub total_pulls: u64,
}

impl UCB1 {
    pub fn new(n_arms: usize) -> Result<Self> {
        if n_arms == 0 {
            return Err(KalmarError::InvalidParameter {
                name: "n_arms",
                reason: "must be >= 1".into(),
            });
        }
        Ok(Self {
            counts: vec![0; n_arms],
            values: vec![0.0; n_arms],
            total_pulls: 0,
        })
    }

    pub fn select_arm(&self) -> usize {
        for (i, &c) in self.counts.iter().enumerate() {
            if c == 0 {
                return i;
            }
        }
        let log_total = (self.total_pulls as f64).ln();
        let mut best_arm = 0;
        let mut best_score = f64::NEG_INFINITY;
        for i in 0..self.counts.len() {
            let bonus = (2.0 * log_total / self.counts[i] as f64).sqrt();
            let score = self.values[i] + bonus;
            if score > best_score {
                best_score = score;
                best_arm = i;
            }
        }
        best_arm
    }

    pub fn update(&mut self, arm: usize, reward: f64) {
        self.counts[arm] += 1;
        self.total_pulls += 1;
        let n = self.counts[arm] as f64;
        self.values[arm] += (reward - self.values[arm]) / n;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn online_sgd_converges_on_stream() {
        let mut model = OnlineSGDRegressor::new(1, 0.05);
        for _ in 0..500 {
            for &x in &[1.0, 2.0, 3.0, 4.0] {
                model.partial_fit(&[x], 2.0 * x + 1.0).unwrap();
            }
        }
        let pred = model.predict_one(&[5.0]).unwrap();
        assert!((pred - 11.0).abs() < 0.2);
    }

    #[test]
    fn ucb1_prefers_higher_reward_arm() {
        let mut bandit = UCB1::new(2).unwrap();
        for _ in 0..20 {
            let arm = bandit.select_arm();
            let reward = if arm == 1 { 0.9 } else { 0.1 };
            bandit.update(arm, reward);
        }
        assert!(bandit.counts[1] > bandit.counts[0]);
    }
}
