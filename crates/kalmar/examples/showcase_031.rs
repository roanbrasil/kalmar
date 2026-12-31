//! End-to-end showcase for Kalmar 0.3.1 features:
//! - `kalmar-pipeline`: `MaxAbsScaler`, `FrequencyEncoder`, `GroupKFold`
//! - `kalmar-text`: `remove_stopwords`, `ngrams`, `sentence_chunker`, `TfidfVectorizer`
//! - `kalmar-track`: `Tracker::leaderboard`
//! - `kalmar-xai`: `kernel_shap`

use kalmar_core::Matrix;
use kalmar_pipeline::preprocess::{FrequencyEncoder, GroupKFold, MaxAbsScaler};
use kalmar_text::{ngrams, remove_stopwords, sentence_chunker, tokenize, TfidfVectorizer};
use kalmar_track::Tracker;
use kalmar_xai::kernel_shap;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // 1. Pipeline: MaxAbsScaler, FrequencyEncoder, GroupKFold
    let raw = Matrix::new(4, 2, vec![-2.0, 0.0, 1.0, 5.0, 2.0, -10.0, 0.5, 2.5])?;
    let scaler = MaxAbsScaler::fit(&raw)?;
    let scaled = scaler.transform(&raw)?;
    println!("MaxAbsScaler scaled row 2: {:?}", scaled.row(2));

    let fe = FrequencyEncoder::fit(&[1, 1, 1, 2])?;
    println!(
        "FrequencyEncoder [1, 2, 99]: {:?}",
        fe.transform(&[1, 2, 99])
    );

    let folds = GroupKFold::new(2)?.split(&[0, 0, 1, 1])?;
    println!("GroupKFold splits: {:?}", folds);

    // 2. Text: stopwords, ngrams, sentence_chunker, TF-IDF
    let toks = tokenize("The quick brown fox jumps over the lazy dog");
    let clean = remove_stopwords(&toks, &["the", "over"]);
    println!("Filtered tokens: {:?}", clean);
    println!("Bigrams: {:?}", ngrams(&clean, 2));

    let chunks = sentence_chunker("Hello world. Rust is fast! End.", 20)?;
    println!("Sentence chunks: {:?}", chunks);

    let (vec, mat) = TfidfVectorizer::fit_transform(&["rust ml toolkit", "python ml notebook"])?;
    println!(
        "TF-IDF vocab size: {}, doc0 len: {}",
        vec.vocab.len(),
        mat[0].len()
    );

    // 3. Track: leaderboard
    let mut tracker = Tracker::new();
    let r1 = tracker.start_run("showcase");
    tracker.log_metric(&r1, "loss", 0.42);
    let r2 = tracker.start_run("showcase");
    tracker.log_metric(&r2, "loss", 0.19);
    let best = tracker.leaderboard("showcase", "loss", false);
    println!(
        "Best run: {} (loss={})",
        best[0].id, best[0].metrics["loss"]
    );

    // 4. XAI: exact kernel_shap for a linear additive model f(x) = 2*x0 + 5*x1
    let predict = |rows: &[Vec<f64>]| rows.iter().map(|r| 2.0 * r[0] + 5.0 * r[1]).collect();
    let phi = kernel_shap(&[3.0, 4.0], &[0.0, 0.0], predict);
    println!("SHAP values for [3.0, 4.0]: {:?}", phi);

    Ok(())
}
