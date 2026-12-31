//! Learning rate schedulers matching `torch.optim.lr_scheduler` conventions.

/// Constant learning rate.
pub fn constant_lr(base_lr: f64) -> f64 {
    base_lr
}

/// Step decay: `base_lr * gamma^(step / step_size)`.
pub fn step_lr(base_lr: f64, gamma: f64, step: usize, step_size: usize) -> f64 {
    if step_size == 0 {
        return base_lr;
    }
    base_lr * gamma.powi((step / step_size) as i32)
}

/// Exponential decay: `base_lr * gamma^step`.
pub fn exponential_lr(base_lr: f64, gamma: f64, step: usize) -> f64 {
    base_lr * gamma.powi(step as i32)
}

/// Linear decay from `start_lr` to `end_lr` over `total_steps`.
pub fn linear_lr(start_lr: f64, end_lr: f64, step: usize, total_steps: usize) -> f64 {
    if total_steps == 0 || step >= total_steps {
        return end_lr;
    }
    let t = step as f64 / total_steps as f64;
    start_lr + t * (end_lr - start_lr)
}

/// Polynomial decay: `(base_lr - end_lr) * (1 - step / total_steps)^power + end_lr`.
pub fn polynomial_lr(
    base_lr: f64,
    end_lr: f64,
    step: usize,
    total_steps: usize,
    power: f64,
) -> f64 {
    if total_steps == 0 || step >= total_steps {
        return end_lr;
    }
    let frac = (1.0 - step as f64 / total_steps as f64).max(0.0);
    (base_lr - end_lr) * frac.powf(power) + end_lr
}

/// Inverse square-root schedule (Transformer warmup): `base_lr * min(step^-0.5, step * warmup^-1.5)`.
pub fn inverse_sqrt_lr(base_lr: f64, step: usize, warmup_steps: usize) -> f64 {
    let s = step.max(1) as f64;
    let w = warmup_steps.max(1) as f64;
    base_lr * s.powf(-0.5).min(s * w.powf(-1.5)) * w.sqrt()
}

/// Triangle 1-cycle learning rate schedule peaking at `max_lr` at `pct_start * total_steps`.
pub fn one_cycle_lr(
    min_lr: f64,
    max_lr: f64,
    step: usize,
    total_steps: usize,
    pct_start: f64,
) -> f64 {
    if total_steps == 0 || step >= total_steps {
        return min_lr;
    }
    let peak = (total_steps as f64 * pct_start.clamp(0.05, 0.95)).max(1.0);
    if (step as f64) <= peak {
        min_lr + (max_lr - min_lr) * (step as f64 / peak)
    } else {
        let down_steps = (total_steps as f64 - peak).max(1.0);
        let progress = (step as f64 - peak) / down_steps;
        min_lr + (max_lr - min_lr) * (1.0 - progress).max(0.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn schedulers_produce_expected_curves() {
        assert!((constant_lr(0.1) - 0.1).abs() < 1e-12);
        assert!((step_lr(1.0, 0.5, 10, 5) - 0.25).abs() < 1e-12);
        assert!((exponential_lr(1.0, 0.5, 2) - 0.25).abs() < 1e-12);
        assert!((linear_lr(1.0, 0.0, 5, 10) - 0.5).abs() < 1e-12);
        assert!((polynomial_lr(1.0, 0.0, 5, 10, 2.0) - 0.25).abs() < 1e-12);
        assert!(inverse_sqrt_lr(0.1, 100, 10) > 0.0);
        assert!((one_cycle_lr(0.0, 1.0, 5, 10, 0.5) - 1.0).abs() < 1e-12);
    }
}
