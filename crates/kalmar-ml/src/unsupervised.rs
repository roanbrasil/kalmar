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

/// Principal Component Analysis (`sklearn.decomposition.PCA`) using power iteration.
#[derive(Debug, Clone, Copy)]
pub struct PCA {
    pub n_components: usize,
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

        let mut components = Vec::with_capacity(self.n_components);
        for comp_idx in 0..self.n_components {
            let mut v: Vec<f64> = (0..d)
                .map(|i| if i == comp_idx % d { 1.0 } else { 0.1 })
                .collect();
            let norm = v.iter().map(|a| a * a).sum::<f64>().sqrt();
            for a in &mut v {
                *a /= norm;
            }
            for _ in 0..self.max_iters {
                let mut nv = vec![0.0; d];
                for i in 0..d {
                    for j in 0..d {
                        nv[i] += cov[i * d + j] * v[j];
                    }
                }
                let nnorm = nv.iter().map(|a| a * a).sum::<f64>().sqrt();
                if nnorm == 0.0 {
                    break;
                }
                for a in &mut nv {
                    *a /= nnorm;
                }
                v = nv;
            }
            // Deflate covariance matrix by eigenvalue * v * v^T.
            let mut lambda = 0.0;
            for i in 0..d {
                let mut row_dot = 0.0;
                for j in 0..d {
                    row_dot += cov[i * d + j] * v[j];
                }
                lambda += v[i] * row_dot;
            }
            for i in 0..d {
                for j in 0..d {
                    cov[i * d + j] -= lambda * v[i] * v[j];
                }
            }
            components.push(v);
        }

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
}
