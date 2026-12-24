//! Hypothesis tests. Every p-value is two-sided, except for ANOVA and chi-squared, which use the
//! upper tail.

use kalmar_core::{KalmarError, Result};

use crate::special::{chi2_sf, f_sf, normal_two_sided, t_two_sided};
use crate::{average_ranks, mean, variance};

/// Largest `n * m` for which [`ks_2samp`] computes an exact p-value.
const KS_EXACT_LIMIT: usize = 4_000_000;

/// Statistic and p-value of a hypothesis test.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TestResult {
    pub statistic: f64,
    pub p_value: f64,
}

fn invalid(name: &'static str, reason: &str) -> KalmarError {
    KalmarError::InvalidParameter {
        name,
        reason: reason.into(),
    }
}

fn check_finite(name: &'static str, xs: &[f64]) -> Result<()> {
    if xs.is_empty() {
        return Err(KalmarError::EmptyInput(name));
    }
    if xs.iter().any(|x| !x.is_finite()) {
        return Err(invalid(name, "values must be finite"));
    }
    Ok(())
}

fn t_result(difference: f64, std_error: f64, df: f64) -> Result<TestResult> {
    if std_error == 0.0 {
        return Err(invalid("samples", "the test needs non-zero variance"));
    }
    let statistic = difference / std_error;
    Ok(TestResult {
        statistic,
        p_value: t_two_sided(statistic, df),
    })
}

/// Independent two-sample t-test. With `equal_var = false` this is Welch's test, the safer choice
/// when the groups may differ in variance.
pub fn t_test_ind(a: &[f64], b: &[f64], equal_var: bool) -> Result<TestResult> {
    check_finite("a", a)?;
    check_finite("b", b)?;
    let (na, nb) = (a.len() as f64, b.len() as f64);
    let (va, vb) = (variance(a)?, variance(b)?);
    let difference = mean(a)? - mean(b)?;
    if equal_var {
        let df = na + nb - 2.0;
        let pooled = ((na - 1.0) * va + (nb - 1.0) * vb) / df;
        t_result(difference, (pooled * (1.0 / na + 1.0 / nb)).sqrt(), df)
    } else {
        let (sa, sb) = (va / na, vb / nb);
        let df = (sa + sb).powi(2) / (sa * sa / (na - 1.0) + sb * sb / (nb - 1.0));
        t_result(difference, (sa + sb).sqrt(), df)
    }
}

/// Paired t-test on `a[i] - b[i]`.
pub fn t_test_paired(a: &[f64], b: &[f64]) -> Result<TestResult> {
    check_finite("a", a)?;
    check_finite("b", b)?;
    if a.len() != b.len() {
        return Err(KalmarError::LengthMismatch {
            expected: a.len(),
            got: b.len(),
        });
    }
    let d: Vec<f64> = a.iter().zip(b).map(|(x, y)| x - y).collect();
    let n = d.len() as f64;
    t_result(mean(&d)?, (variance(&d)? / n).sqrt(), n - 1.0)
}

/// One-way ANOVA F-test for equal means across `groups`.
pub fn anova(groups: &[&[f64]]) -> Result<TestResult> {
    if groups.len() < 2 {
        return Err(invalid("groups", "needs at least 2 groups"));
    }
    for g in groups {
        check_finite("groups", g)?;
    }
    let n: usize = groups.iter().map(|g| g.len()).sum();
    if n <= groups.len() {
        return Err(invalid("groups", "needs more samples than groups"));
    }
    let grand = groups.iter().flat_map(|g| g.iter()).sum::<f64>() / n as f64;
    let (mut between, mut within) = (0.0, 0.0);
    for g in groups {
        let m = mean(g)?;
        between += g.len() as f64 * (m - grand).powi(2);
        within += g.iter().map(|x| (x - m).powi(2)).sum::<f64>();
    }
    if within == 0.0 {
        return Err(invalid("groups", "the test needs variance within groups"));
    }
    let (d1, d2) = ((groups.len() - 1) as f64, (n - groups.len()) as f64);
    let statistic = (between / d1) / (within / d2);
    Ok(TestResult {
        statistic,
        p_value: f_sf(statistic, d1, d2),
    })
}

/// Chi-squared goodness-of-fit test. `observed` and `expected` are counts with the same total.
pub fn chi2_goodness_of_fit(observed: &[f64], expected: &[f64]) -> Result<TestResult> {
    check_finite("observed", observed)?;
    check_finite("expected", expected)?;
    if observed.len() != expected.len() {
        return Err(KalmarError::LengthMismatch {
            expected: observed.len(),
            got: expected.len(),
        });
    }
    if observed.len() < 2 {
        return Err(invalid("observed", "needs at least 2 categories"));
    }
    if observed.iter().any(|&o| o < 0.0) || expected.iter().any(|&e| e <= 0.0) {
        return Err(invalid(
            "expected",
            "expected counts must be positive and observed counts non-negative",
        ));
    }
    let (so, se): (f64, f64) = (observed.iter().sum(), expected.iter().sum());
    if (so - se).abs() > 1e-8 * se {
        return Err(invalid("expected", "must have the same total as observed"));
    }
    let statistic = observed
        .iter()
        .zip(expected)
        .map(|(o, e)| (o - e).powi(2) / e)
        .sum();
    Ok(TestResult {
        statistic,
        p_value: chi2_sf(statistic, (observed.len() - 1) as f64),
    })
}

/// Chi-squared test of independence on a contingency table given as rows of counts. No continuity
/// correction is applied, also for 2x2 tables.
pub fn chi2_independence(table: &[Vec<f64>]) -> Result<TestResult> {
    let cols = table.first().map_or(0, Vec::len);
    if table.len() < 2 || cols < 2 {
        return Err(invalid("table", "needs at least 2 rows and 2 columns"));
    }
    for row in table {
        if row.len() != cols {
            return Err(KalmarError::LengthMismatch {
                expected: cols,
                got: row.len(),
            });
        }
        check_finite("table", row)?;
        if row.iter().any(|&v| v < 0.0) {
            return Err(invalid("table", "counts must be non-negative"));
        }
    }
    let row_sums: Vec<f64> = table.iter().map(|r| r.iter().sum()).collect();
    let col_sums: Vec<f64> = (0..cols)
        .map(|c| table.iter().map(|r| r[c]).sum())
        .collect();
    if row_sums.iter().chain(&col_sums).any(|&s| s == 0.0) {
        return Err(invalid("table", "every row and column needs a count"));
    }
    let total: f64 = row_sums.iter().sum();
    let mut statistic = 0.0;
    for (row, rs) in table.iter().zip(&row_sums) {
        for (o, cs) in row.iter().zip(&col_sums) {
            let e = rs * cs / total;
            statistic += (o - e).powi(2) / e;
        }
    }
    let df = ((table.len() - 1) * (cols - 1)) as f64;
    Ok(TestResult {
        statistic,
        p_value: chi2_sf(statistic, df),
    })
}

/// Mann-Whitney U test. The statistic is U for `a`. The p-value uses the normal approximation with
/// tie and continuity corrections, so prefer at least 8 samples per group.
pub fn mann_whitney_u(a: &[f64], b: &[f64]) -> Result<TestResult> {
    check_finite("a", a)?;
    check_finite("b", b)?;
    let (na, nb) = (a.len() as f64, b.len() as f64);
    let pooled = [a, b].concat();
    let ranks = average_ranks(&pooled);
    let u = ranks[..a.len()].iter().sum::<f64>() - na * (na + 1.0) / 2.0;

    let n = na + nb;
    let mut sorted = pooled;
    sorted.sort_by(f64::total_cmp);
    let ties: f64 = sorted
        .chunk_by(|x, y| x == y)
        .map(|run| (run.len() as f64).powi(3) - run.len() as f64)
        .sum();
    let var = na * nb / 12.0 * ((n + 1.0) - ties / (n * (n - 1.0)));
    let p_value = if var <= 0.0 {
        1.0
    } else {
        let distance = (u - na * nb / 2.0).abs() - 0.5;
        if distance <= 0.0 {
            1.0
        } else {
            normal_two_sided(distance / var.sqrt())
        }
    };
    Ok(TestResult {
        statistic: u,
        p_value,
    })
}

/// Two-sample Kolmogorov-Smirnov test. The p-value is exact while `a.len() * b.len()` is at most
/// 4 million and uses the asymptotic distribution above that.
pub fn ks_2samp(a: &[f64], b: &[f64]) -> Result<TestResult> {
    check_finite("a", a)?;
    check_finite("b", b)?;
    let (n, m) = (a.len(), b.len());
    let (mut a, mut b) = (a.to_vec(), b.to_vec());
    a.sort_by(f64::total_cmp);
    b.sort_by(f64::total_cmp);

    // Largest |i * m - j * n|, kept as an integer so that ties compare exactly.
    let gap = |i: usize, j: usize| (i as u128 * m as u128).abs_diff(j as u128 * n as u128);
    let (mut i, mut j, mut largest) = (0, 0, 0);
    while i < n && j < m {
        let x = a[i].min(b[j]);
        while i < n && a[i] <= x {
            i += 1;
        }
        while j < m && b[j] <= x {
            j += 1;
        }
        largest = largest.max(gap(i, j));
    }
    let statistic = largest as f64 / (n as f64 * m as f64);
    if largest == 0 {
        return Ok(TestResult {
            statistic,
            p_value: 1.0,
        });
    }

    let p_value = if n.saturating_mul(m) <= KS_EXACT_LIMIT {
        // hit[j]: probability that a random merge of i + j values has reached the observed gap.
        let mut hit = vec![0.0; m + 1];
        for i in 0..=n {
            for j in 0..=m {
                hit[j] = if gap(i, j) >= largest {
                    1.0
                } else if i + j == 0 {
                    0.0
                } else {
                    let from_a = if i > 0 { hit[j] * i as f64 } else { 0.0 };
                    let from_b = if j > 0 { hit[j - 1] * j as f64 } else { 0.0 };
                    (from_a + from_b) / (i + j) as f64
                };
            }
        }
        hit[m]
    } else {
        let effective = n as f64 * m as f64 / (n + m) as f64;
        kolmogorov_sf(effective.sqrt() * statistic)
    };
    Ok(TestResult {
        statistic,
        p_value: p_value.clamp(0.0, 1.0),
    })
}

/// Upper tail of the limiting Kolmogorov distribution.
fn kolmogorov_sf(x: f64) -> f64 {
    if x < 0.2 {
        return 1.0; // The series converges slowly here and the true value is 1 to 12 digits.
    }
    let mut sum = 0.0;
    for k in 1..=100 {
        let k = f64::from(k);
        let term = (-2.0 * (k * x).powi(2)).exp();
        sum += if k % 2.0 == 1.0 { term } else { -term };
        if term < 1e-17 {
            break;
        }
    }
    2.0 * sum
}

#[cfg(test)]
mod tests {
    use super::*;

    // Reference values: SciPy 1.15.3.
    const A: [f64; 8] = [5.1, 4.9, 6.2, 5.8, 6.0, 5.5, 5.3, 6.7];
    const B: [f64; 8] = [6.3, 5.9, 7.1, 6.8, 7.4, 6.1, 6.9, 7.7];
    const C: [f64; 5] = [5.0, 5.2, 5.9, 6.4, 5.7];
    const TIED_A: [f64; 8] = [1.0, 2.0, 2.0, 3.0, 3.0, 3.0, 4.0, 5.0];
    const TIED_B: [f64; 9] = [2.0, 3.0, 4.0, 4.0, 5.0, 5.0, 6.0, 6.0, 7.0];

    fn assert_matches(result: Result<TestResult>, statistic: f64, p_value: f64) {
        let r = result.unwrap();
        assert!(
            (r.statistic - statistic).abs() < 1e-10 * statistic.abs().max(1.0),
            "statistic {} != {statistic}",
            r.statistic
        );
        assert!(
            (r.p_value - p_value).abs() < 1e-9 * p_value,
            "p-value {} != {p_value}",
            r.p_value
        );
    }

    #[test]
    fn t_tests_and_anova_match_scipy() {
        assert_matches(
            t_test_ind(&A, &B, true),
            -3.5138969039907852,
            0.003438918815989694,
        );
        assert_matches(
            t_test_ind(&A, &C, false),
            0.14446207920075366,
            0.8882631726094435,
        );
        assert_matches(
            t_test_paired(&A, &B),
            -9.95156494526428,
            2.2089861865009616e-5,
        );
        assert_matches(
            anova(&[&A, &B, &C]),
            8.247153707872446,
            0.002868967842195465,
        );
    }

    #[test]
    fn extreme_p_values_keep_relative_precision() {
        let low: Vec<f64> = (0..100).map(|i| f64::from(i % 5 + 1)).collect();
        let high: Vec<f64> = low.iter().map(|x| x + 20.0).collect();
        assert_matches(
            t_test_ind(&low, &high, true),
            -99.498743710662,
            5.103502719473734e-171,
        );
    }

    #[test]
    fn chi_squared_tests_match_scipy() {
        let observed = [16.0, 18.0, 16.0, 14.0, 12.0, 12.0];
        assert_matches(
            chi2_goodness_of_fit(&observed, &[88.0 / 6.0; 6]),
            2.0,
            0.8491450360846096,
        );
        let table = [vec![10.0, 10.0, 20.0], vec![20.0, 20.0, 20.0]];
        assert_matches(
            chi2_independence(&table),
            2.7777777777777777,
            0.24935220877729622,
        );
    }

    #[test]
    fn rank_tests_match_scipy_with_and_without_ties() {
        assert_matches(mann_whitney_u(&TIED_A, &TIED_B), 13.5, 0.03175895714806371);
        assert_matches(mann_whitney_u(&A, &B), 6.0, 0.007405533340500268);
        assert_matches(ks_2samp(&A, &B), 0.625, 0.08702408702408701);
        assert_matches(
            ks_2samp(&TIED_A, &TIED_B),
            0.5277777777777778,
            0.14232825997531878,
        );
        assert_matches(ks_2samp(&A, &C), 0.175, 0.9992229992229992);
    }

    #[test]
    fn ks_asymptotic_tail_matches_the_kolmogorov_distribution() {
        // scipy.special.kolmogorov
        assert!((kolmogorov_sf(1.0) - 0.26999967167735456).abs() < 1e-14);
        assert!((kolmogorov_sf(0.5) - 0.9639452436648751).abs() < 1e-14);
    }

    #[test]
    fn identical_samples_are_not_significant() {
        assert_eq!(ks_2samp(&A, &A).unwrap().p_value, 1.0);
        assert_eq!(mann_whitney_u(&[2.0; 4], &[2.0; 5]).unwrap().p_value, 1.0);
    }

    #[test]
    fn undefined_tests_return_errors() {
        assert!(t_test_ind(&[1.0, 1.0], &[2.0, 2.0], true).is_err());
        assert!(t_test_ind(&[1.0], &A, false).is_err());
        assert!(t_test_paired(&A, &C).is_err());
        assert!(anova(&[&A]).is_err());
        assert!(chi2_goodness_of_fit(&[1.0, 2.0], &[1.0, 1.0]).is_err());
        assert!(chi2_independence(&[vec![0.0, 0.0], vec![1.0, 2.0]]).is_err());
        assert!(ks_2samp(&A, &[f64::NAN]).is_err());
    }
}
