//! Deterministic weight initializers matching `torch.nn.init` conventions.

use crate::Tensor;

/// Simple deterministic xorshift64 PRNG for reproducible weight initialization.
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

    fn next_uniform(&mut self, low: f64, high: f64) -> f64 {
        low + (high - low) * self.next_f64()
    }

    /// Standard normal sample via Box-Muller transform.
    fn next_normal(&mut self) -> f64 {
        let u1 = self.next_f64().max(1e-12);
        let u2 = self.next_f64();
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    }
}

/// Fills a tensor with uniform random values in `[low, high)`.
pub fn uniform(shape: Vec<usize>, low: f64, high: f64, seed: u64) -> Tensor {
    let len: usize = shape.iter().product();
    let mut rng = Rng::new(seed);
    let data = (0..len).map(|_| rng.next_uniform(low, high)).collect();
    Tensor::from_vec(shape, data).expect("shape product matches len")
}

/// Fills a tensor with normal random values `N(mean, std^2)`.
pub fn normal(shape: Vec<usize>, mean: f64, std: f64, seed: u64) -> Tensor {
    let len: usize = shape.iter().product();
    let mut rng = Rng::new(seed);
    let data = (0..len).map(|_| mean + std * rng.next_normal()).collect();
    Tensor::from_vec(shape, data).expect("shape product matches len")
}

/// Xavier / Glorot uniform initialization: `U(-limit, limit)` with `limit = sqrt(6 / (fan_in + fan_out))`.
pub fn xavier_uniform(fan_in: usize, fan_out: usize, seed: u64) -> Tensor {
    let limit = (6.0 / (fan_in + fan_out).max(1) as f64).sqrt();
    uniform(vec![fan_out, fan_in], -limit, limit, seed)
}

/// Xavier / Glorot normal initialization: `N(0, sqrt(2 / (fan_in + fan_out)))`.
pub fn xavier_normal(fan_in: usize, fan_out: usize, seed: u64) -> Tensor {
    let std = (2.0 / (fan_in + fan_out).max(1) as f64).sqrt();
    normal(vec![fan_out, fan_in], 0.0, std, seed)
}

/// Kaiming / He uniform initialization for ReLU networks: `U(-limit, limit)` with `limit = sqrt(6 / fan_in)`.
pub fn kaiming_uniform(fan_in: usize, fan_out: usize, seed: u64) -> Tensor {
    let limit = (6.0 / fan_in.max(1) as f64).sqrt();
    uniform(vec![fan_out, fan_in], -limit, limit, seed)
}

/// Kaiming / He normal initialization for ReLU networks: `N(0, sqrt(2 / fan_in))`.
pub fn kaiming_normal(fan_in: usize, fan_out: usize, seed: u64) -> Tensor {
    let std = (2.0 / fan_in.max(1) as f64).sqrt();
    normal(vec![fan_out, fan_in], 0.0, std, seed)
}

/// LeCun normal initialization for SELU networks: `N(0, sqrt(1 / fan_in))`.
pub fn lecun_normal(fan_in: usize, fan_out: usize, seed: u64) -> Tensor {
    let std = (1.0 / fan_in.max(1) as f64).sqrt();
    normal(vec![fan_out, fan_in], 0.0, std, seed)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn initializers_produce_expected_shapes_and_bounds() {
        let u = uniform(vec![4, 4], -1.0, 1.0, 42);
        assert_eq!(u.shape(), &[4, 4]);
        assert!(u.data().iter().all(|&v| (-1.0..1.0).contains(&v)));

        let xu = xavier_uniform(8, 4, 7);
        assert_eq!(xu.shape(), &[4, 8]);
        let limit = (6.0 / 12.0_f64).sqrt();
        assert!(xu.data().iter().all(|&v| v.abs() <= limit));

        let kn = kaiming_normal(16, 8, 9);
        assert_eq!(kn.shape(), &[8, 16]);
        assert!(kn.all_finite());

        let ln = lecun_normal(16, 8, 11);
        assert_eq!(ln.shape(), &[8, 16]);
        assert!(ln.all_finite());

        let xn = xavier_normal(8, 4, 13);
        assert_eq!(xn.shape(), &[4, 8]);
        assert!(xn.all_finite());

        let ku = kaiming_uniform(8, 4, 15);
        assert_eq!(ku.shape(), &[4, 8]);
        assert!(ku.all_finite());
    }
}
