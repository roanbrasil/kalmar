//! End-to-end showcase for Kalmar 0.3.2–0.3.12 features:
//! - `kalmar-tensor::linalg`: `mat_vec_mul`, `solve_linear`, `det`, `cholesky`, `inv`, `is_symmetric`
//! - `kalmar-opt`: `successive_halving_select`
//! - `kalmar-pipeline`: `LabelEncoder`
//! - `kalmar-text`: `CountVectorizer`
//! - `kalmar-ts`: `sma`, `ema`, `pct_change`
//! - `kalmar-stats`: `pearson_corr`, `minmax_normalize`
//! - `kalmar-metrics`: `mean_reciprocal_rank`, `hit_rate_at_k`
//! - `kalmar-track`: `Tracker::from_jsonl`

use kalmar_metrics::{hit_rate_at_k, mean_reciprocal_rank};
use kalmar_opt::successive_halving_select;
use kalmar_pipeline::preprocess::LabelEncoder;
use kalmar_stats::math::{minmax_normalize, pearson_corr};
use kalmar_tensor::linalg::{cholesky, det, inv, is_symmetric, mat_vec_mul, solve_linear};
use kalmar_text::CountVectorizer;
use kalmar_track::Tracker;
use kalmar_ts::{ema, pct_change, sma};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // 1. Tensor linalg
    let a = [4.0, 7.0, 2.0, 6.0];
    println!("det(A) = {}", det(&a, 2)?);
    println!("inv(A) = {:?}", inv(&a, 2)?);
    println!("A * [1, 1] = {:?}", mat_vec_mul(&a, 2, 2, &[1.0, 1.0])?);
    println!(
        "solve([[2,1],[1,3]], [5,10]) = {:?}",
        solve_linear(&[2.0, 1.0, 1.0, 3.0], &[5.0, 10.0], 2)?
    );
    let spd = [4.0, 12.0, 12.0, 37.0];
    println!(
        "is_symmetric(spd) = {}, cholesky = {:?}",
        is_symmetric(&spd, 2, 1e-12)?,
        cholesky(&spd, 2)?
    );

    // 2. Hyperparameter pruning
    let kept = successive_halving_select(&[(0, 0.2), (1, 0.9), (2, 0.5), (3, 0.8)], 2);
    println!("SuccessiveHalving kept: {:?}", kept);

    // 3. Pipeline LabelEncoder
    let le = LabelEncoder::fit(&["cat", "dog", "bird", "cat"])?;
    let enc = le.transform(&["dog", "bird", "cat"])?;
    println!(
        "LabelEncoder: {:?} -> {:?}",
        enc,
        le.inverse_transform(&enc)?
    );

    // 4. Text CountVectorizer
    let (cv, counts) = CountVectorizer::fit_transform(&["rust rust ml", "python ml"])?;
    println!(
        "CountVectorizer vocab: {:?}, counts: {:?}",
        cv.vocab, counts
    );

    // 5. Time series
    let series = [10.0, 15.0, 12.0, 18.0];
    println!("sma(2) = {:?}", sma(&series, 2)?);
    println!("ema(0.5) = {:?}", ema(&series, 0.5)?);
    println!("pct_change = {:?}", pct_change(&series)?);

    // 6. Stats
    println!(
        "pearson_corr = {}",
        pearson_corr(&[1.0, 2.0, 3.0], &[2.0, 4.0, 6.0])?
    );
    println!(
        "minmax_normalize = {:?}",
        minmax_normalize(&[2.0, 4.0, 6.0])?
    );

    // 7. Ranking / RAG metrics
    let q1: &[bool] = &[false, true, false];
    let q2: &[bool] = &[true, false, false];
    println!(
        "MRR = {}, HitRate@1 = {}",
        mean_reciprocal_rank(&[q1, q2])?,
        hit_rate_at_k(&[q1, q2], 1)?
    );

    // 8. Tracker JSONL roundtrip
    let mut tracker = Tracker::new();
    let id = tracker.start_run("showcase-0312");
    tracker.log_param(&id, "lr", "0.01");
    tracker.log_metric(&id, "auc", 0.94);
    let restored = Tracker::from_jsonl(&tracker.to_jsonl());
    println!(
        "Restored runs: {} (auc={})",
        restored.runs().len(),
        restored.runs()[0].metrics["auc"]
    );

    Ok(())
}
