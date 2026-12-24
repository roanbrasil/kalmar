//! Data shared by the tests that compare against scikit-learn 1.7.2.

use kalmar_core::Matrix;

/// 200 rows without ties and a target that is not linear.
pub(crate) fn samples() -> (Matrix, Vec<f64>) {
    let mut data = Vec::new();
    for i in 1..=200 {
        for multiplier in [7919, 271, 613] {
            data.push(f64::from(i * multiplier % 1009) / 1009.0);
        }
    }
    let x = Matrix::new(200, 3, data).unwrap();
    let y = (0..x.rows)
        .map(|r| {
            let row = x.row(r);
            3.0 * row[0] * row[1] - 2.0 * row[2] + row[0]
        })
        .collect();
    (x, y)
}

pub(crate) fn queries() -> Matrix {
    Matrix::new(3, 3, vec![0.1, 0.9, 0.3, 0.8, 0.7, 0.2, 0.5, 0.25, 0.95]).unwrap()
}

pub(crate) fn assert_close(actual: &[f64], expected: &[f64]) {
    assert_eq!(actual.len(), expected.len());
    for (a, e) in actual.iter().zip(expected) {
        assert!(
            (a - e).abs() <= 1e-10 * e.abs().max(1.0),
            "{actual:?} != {expected:?}"
        );
    }
}

pub(crate) fn three_classes(x: &Matrix) -> Vec<usize> {
    (0..x.rows)
        .map(|r| {
            let row = x.row(r);
            usize::from(row[0] + row[1] > 1.0) + usize::from(row[2] > 0.7)
        })
        .collect()
}
