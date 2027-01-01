//! Lightweight text processing: tokenization, chunking, and BM25 ranking for RAG.

use std::collections::HashMap;

use kalmar_core::{KalmarError, Result};

/// Lowercases and splits text on non-alphanumeric boundaries.
///
/// # Examples
/// ```
/// use kalmar_text::tokenize;
/// assert_eq!(tokenize("Hello, Rust!"), vec!["hello", "rust"]);
/// ```
pub fn tokenize(text: &str) -> Vec<String> {
    text.to_lowercase()
        .split(|c: char| !c.is_alphanumeric())
        .filter(|s| !s.is_empty())
        .map(String::from)
        .collect()
}

/// Splits text into overlapping character chunks for RAG ingestion.
pub fn chunk_text(text: &str, chunk_size: usize, overlap: usize) -> Result<Vec<String>> {
    if chunk_size == 0 || overlap >= chunk_size {
        return Err(KalmarError::InvalidParameter {
            name: "chunk_size/overlap",
            reason: "requires chunk_size > 0 and overlap < chunk_size".into(),
        });
    }
    let chars: Vec<char> = text.chars().collect();
    if chars.is_empty() {
        return Ok(Vec::new());
    }
    let step = chunk_size - overlap;
    let mut chunks = Vec::new();
    let mut start = 0;
    while start < chars.len() {
        let end = (start + chunk_size).min(chars.len());
        chunks.push(chars[start..end].iter().collect());
        if end == chars.len() {
            break;
        }
        start += step;
    }
    Ok(chunks)
}

/// Okapi BM25 lexical search index (`rank_bm25` equivalent).
#[derive(Debug, Clone)]
pub struct Bm25Index {
    doc_lens: Vec<usize>,
    avg_doc_len: f64,
    term_freqs: Vec<HashMap<String, usize>>,
    doc_freqs: HashMap<String, usize>,
    pub k1: f64,
    pub b: f64,
}

impl Bm25Index {
    pub fn build(docs: &[&str]) -> Result<Self> {
        if docs.is_empty() {
            return Err(KalmarError::EmptyInput("docs"));
        }
        let mut doc_lens = Vec::with_capacity(docs.len());
        let mut term_freqs = Vec::with_capacity(docs.len());
        let mut doc_freqs: HashMap<String, usize> = HashMap::new();
        let mut total_len = 0usize;

        for doc in docs {
            let tokens = tokenize(doc);
            total_len += tokens.len();
            doc_lens.push(tokens.len());
            let mut tf: HashMap<String, usize> = HashMap::new();
            for tok in tokens {
                *tf.entry(tok).or_insert(0) += 1;
            }
            for term in tf.keys() {
                *doc_freqs.entry(term.clone()).or_insert(0) += 1;
            }
            term_freqs.push(tf);
        }

        Ok(Self {
            doc_lens,
            avg_doc_len: total_len as f64 / docs.len() as f64,
            term_freqs,
            doc_freqs,
            k1: 1.5,
            b: 0.75,
        })
    }

    /// Scores every document against `query`.
    pub fn score(&self, query: &str) -> Vec<f64> {
        let q_tokens = tokenize(query);
        let n = self.doc_lens.len() as f64;
        let mut scores = vec![0.0; self.doc_lens.len()];
        for term in &q_tokens {
            let df = *self.doc_freqs.get(term).unwrap_or(&0) as f64;
            if df == 0.0 {
                continue;
            }
            let idf = ((n - df + 0.5) / (df + 0.5) + 1.0).ln();
            for (i, tf_map) in self.term_freqs.iter().enumerate() {
                let tf = *tf_map.get(term).unwrap_or(&0) as f64;
                if tf == 0.0 {
                    continue;
                }
                let dl = self.doc_lens[i] as f64;
                let denom =
                    tf + self.k1 * (1.0 - self.b + self.b * dl / self.avg_doc_len.max(1e-12));
                scores[i] += idf * (tf * (self.k1 + 1.0)) / denom;
            }
        }
        scores
    }

    /// Returns top-`k` `(doc_index, score)` pairs sorted descending.
    pub fn top_k(&self, query: &str, k: usize) -> Vec<(usize, f64)> {
        let mut ranked: Vec<(usize, f64)> = self.score(query).into_iter().enumerate().collect();
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
        ranked.truncate(k);
        ranked
    }
}

/// Reciprocal Rank Fusion (RRF) combining multiple ranked document lists for hybrid RAG.
///
/// Each entry in `rankings` is an ordered slice of document IDs (best first).
/// Score formula: `sum(1.0 / (k + rank + 1))`.
pub fn hybrid_rrf(rankings: &[&[usize]], k: usize) -> Vec<(usize, f64)> {
    let mut scores: HashMap<usize, f64> = HashMap::new();
    for list in rankings {
        for (rank, &doc_id) in list.iter().enumerate() {
            *scores.entry(doc_id).or_insert(0.0) += 1.0 / (k as f64 + rank as f64 + 1.0);
        }
    }
    let mut out: Vec<(usize, f64)> = scores.into_iter().collect();
    out.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    out
}

/// Returns top-`k` `(index, cosine_similarity)` pairs between `query` and each embedding vector.
pub fn cosine_top_k(query: &[f64], embeddings: &[&[f64]], k: usize) -> Result<Vec<(usize, f64)>> {
    if query.is_empty() {
        return Err(KalmarError::EmptyInput("query"));
    }
    let q_norm = query.iter().map(|&v| v * v).sum::<f64>().sqrt();
    let mut scored = Vec::with_capacity(embeddings.len());
    for (idx, emb) in embeddings.iter().enumerate() {
        if emb.len() != query.len() {
            return Err(KalmarError::LengthMismatch {
                expected: query.len(),
                got: emb.len(),
            });
        }
        let e_norm = emb.iter().map(|&v| v * v).sum::<f64>().sqrt();
        let denom = q_norm * e_norm;
        let sim = if denom == 0.0 {
            0.0
        } else {
            query.iter().zip(*emb).map(|(a, b)| a * b).sum::<f64>() / denom
        };
        scored.push((idx, sim));
    }
    scored.sort_by(|a, b| b.1.total_cmp(&a.1));
    scored.truncate(k);
    Ok(scored)
}

/// Filters out any token present in `stopwords` (case-insensitive).
pub fn remove_stopwords(tokens: &[String], stopwords: &[&str]) -> Vec<String> {
    let lower: Vec<String> = stopwords.iter().map(|s| s.to_lowercase()).collect();
    tokens
        .iter()
        .filter(|t| !lower.contains(&t.to_lowercase()))
        .cloned()
        .collect()
}

/// Builds contiguous `n`-grams joined by a single space.
pub fn ngrams(tokens: &[String], n: usize) -> Vec<String> {
    if n == 0 || tokens.len() < n {
        return Vec::new();
    }
    tokens.windows(n).map(|w| w.join(" ")).collect()
}

/// Splits text into chunks up to `max_chars`, preferring sentence boundaries (`.`, `!`, `?`).
pub fn sentence_chunker(text: &str, max_chars: usize) -> Result<Vec<String>> {
    if max_chars == 0 {
        return Err(KalmarError::InvalidParameter {
            name: "max_chars",
            reason: "must be > 0".into(),
        });
    }
    let mut chunks = Vec::new();
    let mut current = String::new();
    let mut sentence = String::new();

    for ch in text.chars() {
        sentence.push(ch);
        if matches!(ch, '.' | '!' | '?') {
            let trimmed = sentence.trim();
            if !trimmed.is_empty() {
                if current.is_empty() {
                    current.push_str(trimmed);
                } else if current.chars().count() + 1 + trimmed.chars().count() <= max_chars {
                    current.push(' ');
                    current.push_str(trimmed);
                } else {
                    chunks.push(std::mem::take(&mut current));
                    current.push_str(trimmed);
                }
            }
            sentence.clear();
        }
    }
    let rem = sentence.trim();
    if !rem.is_empty() {
        if current.is_empty() {
            current.push_str(rem);
        } else if current.chars().count() + 1 + rem.chars().count() <= max_chars {
            current.push(' ');
            current.push_str(rem);
        } else {
            chunks.push(std::mem::take(&mut current));
            current.push_str(rem);
        }
    }
    if !current.is_empty() {
        chunks.push(current);
    }
    Ok(chunks)
}

/// Lightweight TF-IDF vectorizer (`sklearn.feature_extraction.text.TfidfVectorizer`).
#[derive(Debug, Clone)]
pub struct TfidfVectorizer {
    pub vocab: HashMap<String, usize>,
    pub idf: Vec<f64>,
}

impl TfidfVectorizer {
    pub fn fit(docs: &[&str]) -> Result<Self> {
        if docs.is_empty() {
            return Err(KalmarError::EmptyInput("docs"));
        }
        let mut df_map: HashMap<String, usize> = HashMap::new();
        for doc in docs {
            let mut seen = std::collections::HashSet::new();
            for tok in tokenize(doc) {
                if seen.insert(tok.clone()) {
                    *df_map.entry(tok).or_insert(0) += 1;
                }
            }
        }
        let mut terms: Vec<String> = df_map.keys().cloned().collect();
        terms.sort();
        let n = docs.len() as f64;
        let mut vocab = HashMap::with_capacity(terms.len());
        let mut idf = Vec::with_capacity(terms.len());
        for (idx, term) in terms.into_iter().enumerate() {
            let df = df_map[&term] as f64;
            vocab.insert(term, idx);
            // Smooth IDF matching scikit-learn default: ln((1 + n) / (1 + df)) + 1
            idf.push(((1.0 + n) / (1.0 + df)).ln() + 1.0);
        }
        Ok(Self { vocab, idf })
    }

    /// Transforms documents into L2-normalized TF-IDF dense vectors.
    pub fn transform(&self, docs: &[&str]) -> Vec<Vec<f64>> {
        let v = self.vocab.len();
        docs.iter()
            .map(|doc| {
                let mut vec = vec![0.0; v];
                for tok in tokenize(doc) {
                    if let Some(&idx) = self.vocab.get(&tok) {
                        vec[idx] += 1.0;
                    }
                }
                let mut norm_sq = 0.0;
                for (i, val) in vec.iter_mut().enumerate() {
                    if *val > 0.0 {
                        *val *= self.idf[i];
                        norm_sq += *val * *val;
                    }
                }
                let norm = norm_sq.sqrt();
                if norm > 0.0 {
                    for val in &mut vec {
                        *val /= norm;
                    }
                }
                vec
            })
            .collect()
    }

    pub fn fit_transform(docs: &[&str]) -> Result<(Self, Vec<Vec<f64>>)> {
        let vectorizer = Self::fit(docs)?;
        let matrix = vectorizer.transform(docs);
        Ok((vectorizer, matrix))
    }
}

/// Bag-of-words count vectorizer (`sklearn.feature_extraction.text.CountVectorizer`).
#[derive(Debug, Clone)]
pub struct CountVectorizer {
    pub vocab: HashMap<String, usize>,
}

impl CountVectorizer {
    pub fn fit(docs: &[&str]) -> Result<Self> {
        if docs.is_empty() {
            return Err(KalmarError::EmptyInput("docs"));
        }
        let mut terms: Vec<String> = docs.iter().flat_map(|d| tokenize(d)).collect();
        terms.sort();
        terms.dedup();
        let vocab = terms.into_iter().enumerate().map(|(i, t)| (t, i)).collect();
        Ok(Self { vocab })
    }

    pub fn transform(&self, docs: &[&str]) -> Vec<Vec<usize>> {
        let v = self.vocab.len();
        docs.iter()
            .map(|doc| {
                let mut counts = vec![0usize; v];
                for tok in tokenize(doc) {
                    if let Some(&idx) = self.vocab.get(&tok) {
                        counts[idx] += 1;
                    }
                }
                counts
            })
            .collect()
    }

    pub fn fit_transform(docs: &[&str]) -> Result<(Self, Vec<Vec<usize>>)> {
        let vectorizer = Self::fit(docs)?;
        let matrix = vectorizer.transform(docs);
        Ok((vectorizer, matrix))
    }
}

/// Computes Jaccard similarity `|A ∩ B| / |A ∪ B|` between the unique tokens of two texts.
///
/// # Examples
/// ```
/// use kalmar_text::jaccard_similarity;
/// let sim = jaccard_similarity("rust ml toolkit", "rust toolkit");
/// assert!((sim - 2.0 / 3.0).abs() < 1e-12);
/// ```
pub fn jaccard_similarity(a: &str, b: &str) -> f64 {
    let set_a: std::collections::HashSet<String> = tokenize(a).into_iter().collect();
    let set_b: std::collections::HashSet<String> = tokenize(b).into_iter().collect();
    if set_a.is_empty() && set_b.is_empty() {
        return 1.0;
    }
    let inter = set_a.intersection(&set_b).count();
    let union = set_a.union(&set_b).count();
    inter as f64 / union as f64
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bm25_ranks_matching_document_first() {
        let docs = [
            "rust systems programming and memory safety",
            "python notebooks for data science",
            "kalmar brings rust machine learning tools",
        ];
        let idx = Bm25Index::build(&docs).unwrap();
        let top = idx.top_k("rust machine learning", 1);
        assert_eq!(top[0].0, 2);
    }

    #[test]
    fn chunk_text_respects_size_and_overlap() {
        let chunks = chunk_text("abcdefghij", 4, 2).unwrap();
        assert_eq!(chunks, vec!["abcd", "cdef", "efgh", "ghij"]);
    }

    #[test]
    fn hybrid_rrf_and_cosine_top_k() {
        let rrf = hybrid_rrf(&[&[2, 0, 1], &[0, 2, 3]], 60);
        assert!(rrf[0].0 == 0 || rrf[0].0 == 2);
        assert!((rrf[0].1 - rrf[1].1).abs() < 1e-12);

        let top = cosine_top_k(&[1.0, 0.0], &[&[0.0, 1.0], &[1.0, 0.0]], 1).unwrap();
        assert_eq!(top[0].0, 1);
        assert!((top[0].1 - 1.0).abs() < 1e-12);
    }

    #[test]
    fn tfidf_stopwords_ngrams_and_sentence_chunker() {
        let toks = tokenize("The quick brown fox");
        let filtered = remove_stopwords(&toks, &["the"]);
        assert_eq!(filtered, vec!["quick", "brown", "fox"]);
        assert_eq!(ngrams(&filtered, 2), vec!["quick brown", "brown fox"]);

        let chunks = sentence_chunker("Hello world. Rust is fast! End.", 20).unwrap();
        assert_eq!(chunks.len(), 2);
        assert_eq!(chunks[0], "Hello world.");

        let (vec, mat) = TfidfVectorizer::fit_transform(&["rust ml", "python ml"]).unwrap();
        assert_eq!(vec.vocab.len(), 3);
        assert_eq!(mat.len(), 2);
        let norm0: f64 = mat[0].iter().map(|v| v * v).sum::<f64>().sqrt();
        assert!((norm0 - 1.0).abs() < 1e-12);

        let (cv, counts) = CountVectorizer::fit_transform(&["rust rust ml", "python ml"]).unwrap();
        assert_eq!(cv.vocab.len(), 3);
        assert_eq!(counts[0][cv.vocab["rust"]], 2);
        assert_eq!(counts[1][cv.vocab["python"]], 1);
    }
}
