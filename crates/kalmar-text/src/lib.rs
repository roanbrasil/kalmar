//! Lightweight text processing: tokenization, chunking, and BM25 ranking for RAG.

use std::collections::HashMap;

use kalmar_core::{KalmarError, Result};

/// Lowercases and splits text on non-alphanumeric boundaries.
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
}
