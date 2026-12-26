//! Application-side BM25 for the sparse-vector lexical channel (R1.2,
//! ADR-1 flavor "sparse").
//!
//! Document side: each chunk's qdrant sparse vector carries the full
//! BM25 weight `idf(t) · (k1+1)·tf / (tf + k1·(1−b+b·dl/avgdl))` per
//! unique term, where `idf`/`avgdl` come from a point-in-time snapshot
//! of the postgres corpus statistics (`bm25_terms`/`bm25_corpus`,
//! maintained transactionally by `pgmeta`). Because IDF is baked into
//! stored vectors it drifts as the corpus grows — R1.7's refresh job
//! rewrites the vectors without re-embedding.
//!
//! Query side: unique query terms at weight 1.0 (tf=1 saturates to the
//! same constant), so the sparse dot product yields
//! `Σ_t idf(t) · tf_sat(t)` — textbook BM25. The sparse vector's
//! modifier stays `None`: no double IDF.
//!
//! Tokenization is THE shared function — corpus statistics, document
//! vectors, query vectors and the R1.7 refresh must all agree on what a
//! "term" is. Lowercase alphanumeric runs, min length 2 (drops `a`,
//! `I`, stray punctuation). Term → sparse index is FNV-1a folded to
//! u32; collisions merge weights (summed) and are negligible at corpus
//! vocabulary scale.

use ragnarok_core::config::Bm25Config;
use std::collections::HashMap;

/// Named sparse vector in the qdrant collection carrying BM25 weights.
pub const VEC_BM25: &str = "bm25";

/// Lowercase alphanumeric-run tokenizer shared by every BM25 path.
pub fn tokenize(text: &str) -> Vec<String> {
    text.split(|c: char| !c.is_alphanumeric())
        .map(str::to_lowercase)
        .filter(|t| t.chars().count() >= 2)
        .collect()
}

/// Stable term → sparse index: FNV-1a over the token bytes folded into
/// u32. Collisions are possible but rare; colliding terms merge their
/// weights under one index, which is the correct sparse-vector behavior.
pub fn term_index(term: &str) -> u32 {
    let mut h: u64 = 0xcbf29ce484222325;
    for b in term.as_bytes() {
        h ^= *b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    (h >> 32) as u32
}

/// Point-in-time corpus statistics for BM25: chunk count, total BM25
/// token count (for avgdl), and df for a requested term set. Terms not
/// in `df` have document frequency 0.
#[derive(Debug, Default)]
pub struct Bm25Stats {
    pub chunk_count: u64,
    pub total_len: u64,
    pub df: HashMap<String, u64>,
}

impl Bm25Stats {
    /// Average tokens per chunk; 1.0 on an empty corpus so the length
    /// normalizer stays finite.
    pub fn avgdl(&self) -> f32 {
        if self.chunk_count == 0 {
            1.0
        } else {
            (self.total_len as f32 / self.chunk_count as f32).max(1.0)
        }
    }

    /// `ln(1 + (N - df + 0.5)/(df + 0.5))` — the non-negative BM25 idf
    /// variant (df=0 terms get the maximum weight, which is correct for
    /// a term absent from the indexed corpus).
    pub fn idf(&self, term: &str) -> f64 {
        let df = self.df.get(term).copied().unwrap_or(0) as f64;
        let n = self.chunk_count as f64;
        (1.0 + (n - df + 0.5) / (df + 0.5)).ln()
    }
}

/// Document-side sparse vector for one chunk: `(index, weight)` pairs
/// sorted by index, one entry per sparse slot (colliding terms sum).
///
/// `weight(t) = idf(t) · (k1+1)·tf / (tf + k1·(1−b+b·dl/avgdl))` —
/// computed against the stats snapshot passed in.
pub fn doc_vector(tokens: &[String], params: &Bm25Config, stats: &Bm25Stats) -> Vec<(u32, f32)> {
    if tokens.is_empty() {
        return Vec::new();
    }
    let dl = tokens.len() as f32;
    let norm = params.k1 * (1.0 - params.b + params.b * dl / stats.avgdl());
    // per-term tf, then per-term weight, aggregated by sparse index
    let mut tf: HashMap<&str, u32> = HashMap::new();
    for t in tokens {
        *tf.entry(t.as_str()).or_insert(0) += 1;
    }
    let mut by_index: HashMap<u32, f64> = HashMap::new();
    for (term, count) in tf {
        let f = count as f64;
        let sat = (params.k1 as f64 + 1.0) * f / (f + norm as f64);
        *by_index.entry(term_index(term)).or_insert(0.0) += stats.idf(term) * sat;
    }
    let mut v: Vec<(u32, f32)> = by_index.into_iter().map(|(i, w)| (i, w as f32)).collect();
    v.sort_unstable_by_key(|(i, _)| *i);
    v
}

/// df contribution + token total of a set of chunk texts: each text
/// contributes 1 to every unique term it contains (df counts chunks,
/// not occurrences) and its token count to `total_len`. Used by pgmeta
/// to maintain `bm25_terms`/`bm25_corpus` inside chunk transactions.
pub fn corpus_contrib<'a>(texts: impl Iterator<Item = &'a str>) -> (HashMap<String, i64>, i64) {
    let mut df: HashMap<String, i64> = HashMap::new();
    let mut tokens = 0i64;
    for text in texts {
        let toks = tokenize(text);
        tokens += toks.len() as i64;
        let mut seen = std::collections::HashSet::new();
        for t in toks {
            if seen.insert(t.clone()) {
                *df.entry(t).or_insert(0) += 1;
            }
        }
    }
    (df, tokens)
}

/// Query-side sparse vector: unique terms at weight 1.0 — the document
/// side already carries `idf · tf_sat`, so the dot product is BM25.
/// Sorted by index; empty when the query has no terms.
pub fn query_vector(query: &str) -> Vec<(u32, f32)> {
    let mut seen = std::collections::HashSet::new();
    let mut v: Vec<(u32, f32)> = Vec::new();
    for t in tokenize(query) {
        let idx = term_index(&t);
        if seen.insert(idx) {
            v.push((idx, 1.0));
        }
    }
    v.sort_unstable_by_key(|(i, _)| *i);
    v
}

#[cfg(test)]
mod tests {
    use super::*;

    fn params() -> Bm25Config {
        Bm25Config::default()
    }

    fn stats(df: &[(&str, u64)], n: u64, total_len: u64) -> Bm25Stats {
        Bm25Stats {
            chunk_count: n,
            total_len,
            df: df.iter().map(|(t, d)| (t.to_string(), *d)).collect(),
        }
    }

    #[test]
    fn tokenize_drops_short_and_lowercases() {
        assert_eq!(
            tokenize("Die KATZE, auf! a I x-2026"),
            vec!["die", "katze", "auf", "2026"]
        );
    }

    #[test]
    fn term_index_is_stable_and_u32() {
        assert_eq!(term_index("katze"), term_index("katze"));
        assert_ne!(term_index("katze"), term_index("hund"));
    }

    /// Hand-computed example: N=10 chunks, total_len=100 → avgdl=10.
    /// Chunk tokens: ["katze" ×2, "matte"] → dl=3.
    /// norm = 1.2·(1−0.75+0.75·3/10) = 1.2·(0.25+0.225) = 0.57
    /// katze: tf=2 → sat = 2.2·2/(2+0.57) = 4.4/2.57 ≈ 1.71206
    ///   df=2 → idf = ln(1+(10−2+0.5)/(2+0.5)) = ln(1+8.5/2.5)=ln(4.4)≈1.48160
    ///   weight ≈ 1.48160·1.71206 ≈ 2.5366
    /// matte: tf=1 → sat = 2.2·1/(1+0.57) = 2.2/1.57 ≈ 1.40127
    ///   df=4 → idf = ln(1+(10−4+0.5)/(4+0.5)) = ln(1+6.5/4.5)=ln(2.4444)≈0.89382
    ///   weight ≈ 0.89382·1.40127 ≈ 1.2526
    #[test]
    fn doc_vector_matches_hand_computed_bm25() {
        let toks = tokenize("katze katze matte");
        let st = stats(&[("katze", 2), ("matte", 4)], 10, 100);
        let v = doc_vector(&toks, &params(), &st);
        assert_eq!(v.len(), 2);
        let katze_w = 1.481_604_5 * 1.712_062_3;
        let matte_w = 0.893_817_9 * 1.401_273_9;
        for (idx, w) in &v {
            let expected = if *idx == term_index("katze") {
                katze_w
            } else {
                matte_w
            };
            assert!(
                (*w as f64 - expected).abs() < 1e-3,
                "idx {idx}: got {w}, expected ~{expected}"
            );
        }
    }

    /// A term absent from the corpus stats gets df=0 → maximal idf.
    #[test]
    fn unseen_term_gets_max_idf() {
        let st = stats(&[], 10, 100);
        let v = doc_vector(&tokenize("brandnew"), &params(), &st);
        let expected = (1.0f64 + (10.0 - 0.0 + 0.5) / 0.5).ln() as f32 * (1.2f32 + 1.0)
            / (1.0 + 1.2 * (1.0 - 0.75 + 0.75 * 1.0 / 10.0));
        assert!(
            (v[0].1 - expected).abs() < 1e-3,
            "got {} want {expected}",
            v[0].1
        );
    }

    /// Query vectors are binary, unique, sorted.
    #[test]
    fn query_vector_is_binary_unique() {
        let q = query_vector("Katze katze hund");
        assert_eq!(q.len(), 2);
        assert!(q.iter().all(|(_, w)| *w == 1.0));
        assert!(q.windows(2).all(|w| w[0].0 < w[1].0));
        assert!(query_vector("!!!").is_empty());
    }
}
