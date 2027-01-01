//! Unsupervised classical ML algorithms inspired by `scikit-learn`.

use kalmar_core::{Estimator, KalmarError, Matrix, Result, Transformer};

fn sq_dist(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(x, y)| (x - y).powi(2)).sum()
}

/// Density-based spatial clustering (`sklearn.cluster.DBSCAN`).
///
/// Returns `Some(cluster_id)` for core/border points and `None` for noise.
#[derive(Debug, Clone, Copy)]
pub struct DBSCAN {
    pub eps: f64,
    pub min_samples: usize,
}

impl DBSCAN {
    pub fn fit_predict(&self, x: &Matrix) -> Result<Vec<Option<usize>>> {
        if x.rows == 0 || x.cols == 0 {
            return Err(KalmarError::EmptyInput("x"));
        }
        if self.eps <= 0.0 {
            return Err(KalmarError::InvalidParameter {
                name: "eps",
                reason: "must be > 0".into(),
            });
        }
        if self.min_samples == 0 {
            return Err(KalmarError::InvalidParameter {
                name: "min_samples",
                reason: "must be >= 1".into(),
            });
        }
        let eps2 = self.eps * self.eps;
        let region_query = |idx: usize| -> Vec<usize> {
            let row = x.row(idx);
            (0..x.rows)
                .filter(|&j| sq_dist(row, x.row(j)) <= eps2)
                .collect()
        };

        let mut labels: Vec<Option<usize>> = vec![None; x.rows];
        let mut visited = vec![false; x.rows];
        let mut cluster_id = 0usize;

        for i in 0..x.rows {
            if visited[i] {
                continue;
            }
            visited[i] = true;
            let mut neighbors = region_query(i);
            if neighbors.len() < self.min_samples {
                continue; // noise (may later be absorbed as border point)
            }
            labels[i] = Some(cluster_id);
            let mut ptr = 0;
            while ptr < neighbors.len() {
                let nb = neighbors[ptr];
                ptr += 1;
                if !visited[nb] {
                    visited[nb] = true;
                    let nb_neighbors = region_query(nb);
                    if nb_neighbors.len() >= self.min_samples {
                        for cand in nb_neighbors {
                            if !neighbors.contains(&cand) {
                                neighbors.push(cand);
                            }
                        }
                    }
                }
                if labels[nb].is_none() {
                    labels[nb] = Some(cluster_id);
                }
            }
            cluster_id += 1;
        }
        Ok(labels)
    }
}

/// Eigenvalues and unit eigenvectors of a symmetric `d x d` matrix, by the cyclic Jacobi method.
/// `None` when it does not converge in `max_sweeps` or the matrix is not finite.
fn symmetric_eigen(mut a: Vec<f64>, d: usize, max_sweeps: usize) -> Option<Vec<(f64, Vec<f64>)>> {
    // Scaling keeps the squares below from overflowing or vanishing.
    let scale = a.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    if a.iter().any(|v| !v.is_finite()) {
        return None;
    }
    if scale > 0.0 {
        a.iter_mut().for_each(|v| *v /= scale);
    }
    // Row `i` of `vectors` becomes the eigenvector of the eigenvalue at `(i, i)`.
    let mut vectors = vec![0.0; d * d];
    for i in 0..d {
        vectors[i * d + i] = 1.0;
    }
    let total: f64 = a.iter().map(|v| v * v).sum();
    let limit = total * (f64::EPSILON * d as f64).powi(2);
    let mut sweeps = 0;
    loop {
        let off: f64 = (0..d)
            .flat_map(|i| (0..d).filter(move |&j| j != i).map(move |j| (i, j)))
            .map(|(i, j)| a[i * d + j].powi(2))
            .sum();
        if off <= limit {
            break;
        }
        if sweeps == max_sweeps {
            return None;
        }
        sweeps += 1;
        for p in 0..d {
            for q in p + 1..d {
                let apq = a[p * d + q];
                if apq == 0.0 {
                    continue;
                }
                let theta = (a[q * d + q] - a[p * d + p]) / (2.0 * apq);
                let t = theta.signum() / (theta.abs() + theta.hypot(1.0));
                let c = 1.0 / t.hypot(1.0);
                let s = t * c;
                for k in 0..d {
                    let (x, y) = (a[k * d + p], a[k * d + q]);
                    a[k * d + p] = c * x - s * y;
                    a[k * d + q] = s * x + c * y;
                }
                for m in [&mut a, &mut vectors] {
                    for k in 0..d {
                        let (x, y) = (m[p * d + k], m[q * d + k]);
                        m[p * d + k] = c * x - s * y;
                        m[q * d + k] = s * x + c * y;
                    }
                }
            }
        }
    }
    Some(
        (0..d)
            .map(|i| (a[i * d + i] * scale, vectors[i * d..(i + 1) * d].to_vec()))
            .collect(),
    )
}

/// Principal Component Analysis (`sklearn.decomposition.PCA`) from the eigenvectors of the
/// covariance matrix. Components are orthonormal and ordered by explained variance, and the entry
/// with the largest magnitude is positive in each one.
#[derive(Debug, Clone, Copy)]
pub struct PCA {
    pub n_components: usize,
    /// Limit for the sweeps of the eigenvalue solver. It usually needs fewer than 15.
    pub max_iters: usize,
}

impl PCA {
    pub fn new(n_components: usize) -> Self {
        Self {
            n_components,
            max_iters: 200,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct FittedPCA {
    pub mean: Vec<f64>,
    /// Principal component vectors (each of length `n_features`).
    pub components: Vec<Vec<f64>>,
}

impl Estimator<Matrix, ()> for PCA {
    type Fitted = FittedPCA;

    fn fit(self, x: &Matrix, _y: &()) -> Result<Self::Fitted> {
        if x.rows == 0 || x.cols == 0 {
            return Err(KalmarError::EmptyInput("x"));
        }
        if self.n_components == 0 || self.n_components > x.cols {
            return Err(KalmarError::InvalidParameter {
                name: "n_components",
                reason: "must be in 1..=x.cols".into(),
            });
        }
        let d = x.cols;
        let n = x.rows as f64;
        let mut mean = vec![0.0; d];
        for r in 0..x.rows {
            let row = x.row(r);
            for c in 0..d {
                mean[c] += row[c];
            }
        }
        for m in &mut mean {
            *m /= n;
        }

        // Covariance matrix (d x d).
        let mut cov = vec![0.0; d * d];
        for r in 0..x.rows {
            let row = x.row(r);
            for i in 0..d {
                let di = row[i] - mean[i];
                for j in 0..d {
                    cov[i * d + j] += di * (row[j] - mean[j]);
                }
            }
        }
        let denom = (x.rows.saturating_sub(1)).max(1) as f64;
        for v in &mut cov {
            *v /= denom;
        }

        let mut pairs = symmetric_eigen(cov, d, self.max_iters).ok_or_else(|| {
            KalmarError::InvalidParameter {
                name: "x",
                reason: format!(
                    "the covariance is not finite, or the solver needs more than {} sweeps",
                    self.max_iters
                ),
            }
        })?;
        pairs.sort_by(|a, b| b.0.total_cmp(&a.0));
        let components = pairs
            .into_iter()
            .take(self.n_components)
            .map(|(_, mut v)| {
                let largest = v
                    .iter()
                    .fold(0.0_f64, |m, &a| if a.abs() > m.abs() { a } else { m });
                if largest < 0.0 {
                    v.iter_mut().for_each(|a| *a = -*a);
                }
                v
            })
            .collect();

        Ok(FittedPCA { mean, components })
    }
}

impl Transformer<Matrix> for FittedPCA {
    type Output = Matrix;

    fn transform(&self, x: &Matrix) -> Result<Self::Output> {
        let d = self.mean.len();
        if x.cols != d {
            return Err(KalmarError::LengthMismatch {
                expected: d,
                got: x.cols,
            });
        }
        let k = self.components.len();
        let mut data = Vec::with_capacity(x.rows * k);
        for r in 0..x.rows {
            let row = x.row(r);
            for comp in &self.components {
                let proj: f64 = (0..d).map(|c| (row[c] - self.mean[c]) * comp[c]).sum();
                data.push(proj);
            }
        }
        Matrix::new(x.rows, k, data)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dbscan_finds_clusters_and_noise() {
        let x = Matrix::new(
            5,
            2,
            vec![0.0, 0.0, 0.1, 0.0, 10.0, 10.0, 10.1, 10.0, 50.0, 50.0],
        )
        .unwrap();
        let labels = DBSCAN {
            eps: 0.5,
            min_samples: 2,
        }
        .fit_predict(&x)
        .unwrap();
        assert!(labels[0].is_some() && labels[0] == labels[1]);
        assert!(labels[2].is_some() && labels[2] == labels[3]);
        assert_ne!(labels[0], labels[2]);
        assert_eq!(labels[4], None);
    }

    #[test]
    fn pca_reduces_dimensionality() {
        let x = Matrix::new(4, 2, vec![1.0, 2.0, 2.0, 4.0, 3.0, 6.0, 4.0, 8.0]).unwrap();
        let pca = PCA::new(1).fit(&x, &()).unwrap();
        let projected = pca.transform(&x).unwrap();
        assert_eq!(projected.rows, 4);
        assert_eq!(projected.cols, 1);
    }

    fn dot(a: &[f64], b: &[f64]) -> f64 {
        a.iter().zip(b).map(|(x, y)| x * y).sum()
    }

    /// Fits all components, checks that they are orthonormal and that the variances fall.
    fn check_pca(x: &Matrix) -> FittedPCA {
        let pca = PCA::new(x.cols).fit(x, &()).unwrap();
        for (i, a) in pca.components.iter().enumerate() {
            for (j, b) in pca.components.iter().enumerate() {
                let expected = f64::from(u8::from(i == j));
                assert!((dot(a, b) - expected).abs() < 1e-8, "{i} {j}");
            }
        }
        let scores = pca.transform(x).unwrap();
        let variances: Vec<f64> = (0..x.cols)
            .map(|c| (0..x.rows).map(|r| scores.row(r)[c].powi(2)).sum())
            .collect();
        for w in variances.windows(2) {
            assert!(w[0] >= w[1] - 1e-9 * variances[0], "{variances:?}");
        }
        pca
    }

    #[test]
    fn pca_components_are_orthonormal_for_data_of_rank_one() {
        let x = Matrix::new(4, 2, vec![1.0, 2.0, 2.0, 4.0, 3.0, 6.0, 4.0, 8.0]).unwrap();
        let pca = check_pca(&x);
        // scikit-learn: [0.4472136, 0.89442719] and [0.89442719, -0.4472136], up to sign.
        assert!((pca.components[0][1] - 0.8944271909999159).abs() < 1e-12);
        assert!((pca.components[1][0] - 0.8944271909999159).abs() < 1e-12);
        assert!((pca.components[1][1] + 0.4472135954999579).abs() < 1e-12);
        let scores = pca.transform(&x).unwrap();
        assert!((0..4).all(|r| scores.row(r)[1].abs() < 1e-12));
    }

    #[test]
    fn pca_finds_the_dominant_direction_among_one_hot_columns() {
        let mut data = Vec::new();
        for i in 0..8 {
            data.push(if i % 2 == 0 { -0.1 } else { 0.1 });
            data.extend(if i / 2 % 2 == 0 {
                [0.0, 1.0]
            } else {
                [1.0, 0.0]
            });
        }
        let first = &check_pca(&Matrix::new(8, 3, data).unwrap()).components[0];
        assert!(first[0].abs() < 1e-12);
        assert!((first[1].abs() - 0.5_f64.sqrt()).abs() < 1e-12);
        assert!((first[1] + first[2]).abs() < 1e-12);
    }

    #[test]
    fn pca_handles_many_features_and_rejects_what_it_cannot_solve() {
        let mut seed = 7_u64;
        let mut next = || {
            seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            (seed >> 33) as f64 / f64::from(1_u32 << 31) - 0.5
        };
        let data: Vec<f64> = (0..40 * 25)
            .map(|i| next() * f64::from(i % 25 + 1))
            .collect();
        let x = Matrix::new(40, 25, data).unwrap();
        check_pca(&x);
        // Values whose squares almost underflow.
        let tiny: Vec<f64> = x.data.iter().map(|v| v * 1e-120).collect();
        PCA::new(3)
            .fit(&Matrix::new(40, 25, tiny).unwrap(), &())
            .unwrap();
        // A constant matrix has no variance at all.
        check_pca(&Matrix::new(3, 2, vec![1.0; 6]).unwrap());

        let hasty = PCA {
            n_components: 1,
            max_iters: 1,
        };
        assert!(hasty.fit(&x, &()).is_err());
        let bad = Matrix::new(2, 1, vec![1.0, f64::NAN]).unwrap();
        assert!(PCA::new(1).fit(&bad, &()).is_err());
    }
}
