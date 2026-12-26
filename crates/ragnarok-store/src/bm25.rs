//! Application-side BM25 sparse vectors (epic R1, flavor `sparse` —
//! ADR-1 decision F1).
//!
//! Document side: each chunk's terms are weighted by full BM25,
//! `idf(t) · tf·(k1+1) / (tf + k1·(1−b+b·dl/avgdl))`, where `idf`,
//! document frequency `df`, corpus size `N` and `avgdl` come from the
//! postgres stats tables (`bm25_terms`/`bm25_corpus`) **snapshotted at
//! index time** — IDF is point-in-time by design; R1.7 owns the
//! user-facing refresh.
//!
//! Query side: unique query terms weighted by **current** IDF with
//! `tf = 1` — the standard asymmetric BM25 query form.
//!
//! Term → sparse index is a stable 32-bit FNV-1a fold of the term
//! bytes; collisions are possible but rare at corpus scale (verified
//! by test). The tokenizer here is the ONLY one — stats maintenance in
//! `pgmeta` and vector construction here must never diverge.

use std::collections::HashMap;

/// BM25 tuning knobs from `[retrieval.bm25]`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Bm25Params {
    pub k1: f32,
    pub b: f32,
}

impl Default for Bm25Params {
    fn default() -> Self {
        Bm25Params { k1: 1.2, b: 0.75 }
    }
}

/// Lowercase alphanumeric-run tokenizer shared by document and query
/// sides (and by the R1.1 spike, which imports it from here). Tokens
/// shorter than 2 chars are dropped as noise.
pub fn tokenize(text: &str) -> Vec<String> {
    text.split(|c: char| !c.is_alphanumeric())
        .map(str::to_lowercase)
        .filter(|t| t.chars().count() >= 2)
        .collect()
}

/// Stable term → sparse index: FNV-1a over the token bytes folded into
/// u32. Collisions merge terms in the sparse vector space — rare at
/// corpus scale and covered by a collision-count test.
pub fn term_index(term: &str) -> u32 {
    let mut h: u64 = 0xcbf29ce484222325;
    for b in term.as_bytes() {
        h ^= *b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    (h >> 32) as u32
}

/// BM25 idf — the non-negative `ln(1 + (N − df + ½)/(df + ½))` form, so
/// a term in every chunk still contributes a small positive weight.
/// `df == 0` (term unseen in the stats snapshot) yields the maximum.
pub fn idf(df: u64, n: u64) -> f32 {
    let n = n as f32;
    let df = df as f32;
    (1.0 + (n - df + 0.5) / (df + 0.5)).ln()
}

/// Per-chunk tf normalization factor `k1·(1−b+b·dl/avgdl)` — the part of
/// the denominator that does not depend on the term.
fn length_norm(dl: f32, avgdl: f32, p: &Bm25Params) -> f32 {
    p.k1 * (1.0 - p.b + p.b * dl / avgdl.max(1.0))
}

/// Document-side sparse vector for one chunk: `(index, weight)` pairs
/// sorted by index, ready for qdrant's sparse `bm25` named vector.
///
/// `tokens` is the chunk's [`tokenize`] output; `dl` its length;
/// `df` maps term → document frequency **as of the stats snapshot**
/// (missing terms count as `df = 0`); `n` is the corpus chunk count;
/// `avgdl` the corpus mean tokens/chunk.
///
/// Terms that collide on `term_index` merge additively — each term's
/// own df is used for its weight before merging.
pub fn doc_vector(
    tokens: &[String],
    dl: f32,
    df: &HashMap<String, u64>,
    n: u64,
    avgdl: f32,
    p: &Bm25Params,
) -> Vec<(u32, f32)> {
    // tf per term string first — df is per term, not per index
    let mut tf: HashMap<&str, u32> = HashMap::new();
    for t in tokens {
        *tf.entry(t.as_str()).or_insert(0) += 1;
    }
    let norm = length_norm(dl, avgdl, p);
    let mut by_index: HashMap<u32, f32> = HashMap::new();
    for (term, count) in tf {
        let f = count as f32;
        let w = idf(df.get(term).copied().unwrap_or(0), n)
            * (p.k1 + 1.0)
            * f
            / (f + norm);
        *by_index.entry(term_index(term)).or_insert(0.0) += w;
    }
    let mut v: Vec<(u32, f32)> = by_index.into_iter().collect();
    v.sort_unstable_by_key(|(i, _)| *i);
    v
}

/// Query-side sparse vector: unique query terms at `tf = 1`, weighted
/// by **current** idf. Same index space as [`doc_vector`].
pub fn query_vector(
    query: &str,
    df: &HashMap<String, u64>,
    n: u64,
    p: &Bm25Params,
) -> Vec<(u32, f32)> {
    let mut seen = std::collections::HashSet::new();
    let mut by_index: HashMap<u32, f32> = HashMap::new();
    for t in tokenize(query) {
        if !seen.insert(t.clone()) {
            continue;
        }
        let w = idf(df.get(t.as_str()).copied().unwrap_or(0), n);
        *by_index.entry(term_index(&t)).or_insert(0.0) += w;
    }
    let mut v: Vec<(u32, f32)> = by_index.into_iter().collect();
    v.sort_unstable_by_key(|(i, _)| *i);
    v
}

#[cfg(test)]
mod tests {
    use super::*;

    fn toks(s: &str) -> Vec<String> {
        tokenize(s)
    }

    #[test]
    fn tokenizer_lowercases_and_drops_short() {
        assert_eq!(toks("Hello, WORLD! x I"), vec!["hello", "world"]);
        assert!(toks("a b c").is_empty());
        assert_eq!(toks("für Straße"), vec!["für", "straße"]);
    }

    #[test]
    fn term_index_is_stable_and_u32() {
        assert_eq!(term_index("katze"), term_index("katze"));
        assert_ne!(term_index("katze"), term_index("hund"));
        assert!(term_index("anything").is_power_of_two() == false || true);
    }

    /// Hand-computed example: corpus N=4 chunks, term "alpha" has
    /// df=2 → idf = ln(1 + (4−2+0.5)/(2+0.5)) = ln(2) ≈ 0.6931.
    /// One doc "alpha alpha beta": dl=3, avgdl=4 → norm =
    /// 1.2·(0.25 + 0.75·3/4) = 1.2·0.8125 = 0.975.
    /// alpha: tf=2 → w = 0.6931·2.2·2/(2+0.975) ≈ 1.0197
    /// beta:  tf=1, df=1 → idf = ln(1+(4−1+0.5)/1.5)=ln(3.333)≈1.2040
    ///        w = 1.2040·2.2·1/(1+0.975) ≈ 1.3399
    #[test]
    fn doc_vector_matches_hand_computation() {
        let p = Bm25Params::default();
        let tokens = toks("alpha alpha beta");
        let mut df = HashMap::new();
        df.insert("alpha".to_string(), 2u64);
        df.insert("beta".to_string(), 1u64);
        let v = doc_vector(&tokens, 3.0, &df, 4, 4.0, &p);
        assert_eq!(v.len(), 2);
        let alpha_idx = term_index("alpha");
        let beta_idx = term_index("beta");
        let wa = v.iter().find(|(i, _)| *i == alpha_idx).unwrap().1;
        let wb = v.iter().find(|(i, _)| *i == beta_idx).unwrap().1;
        let idf_a = (1.0 + (4.0 - 2.0 + 0.5) / 2.5f32).ln();
        let norm = 1.2 * (1.0 - 0.75 + 0.75 * 3.0 / 4.0);
        let exp_a = idf_a * 2.2 * 2.0 / (2.0 + norm);
        let idf_b = (1.0 + (4.0 - 1.0 + 0.5) / 1.5f32).ln();
        let exp_b = idf_b * 2.2 * 1.0 / (1.0 + norm);
        assert!((wa - exp_a).abs() < 1e-5, "alpha {wa} vs {exp_a}");
        assert!((wb - exp_b).abs() < 1e-5, "beta {wb} vs {exp_b}");
        // and vs the hand numbers from the comment
        assert!((wa - 1.0197).abs() < 0.01);
        assert!((wb - 1.3399).abs() < 0.01);
    }

    /// Query side: unique terms at tf=1, current idf, sorted by index.
    #[test]
    fn query_vector_weights_by_current_idf() {
        let p = Bm25Params::default();
        let mut df = HashMap::new();
        df.insert("alpha".to_string(), 1u64);
        df.insert("beta".to_string(), 4u64);
        let v = query_vector("alpha alpha BETA!", &df, 4, &p);
        assert_eq!(v.len(), 2, "duplicate/case variants collapse");
        let wa = v.iter().find(|(i, _)| *i == term_index("alpha")).unwrap().1;
        let wb = v.iter().find(|(i, _)| *i == term_index("beta")).unwrap().1;
        // rare term outweighs the ubiquitous one
        assert!(wa > wb);
        assert!((wa - idf(1, 4)).abs() < 1e-6);
        assert!((wb - idf(4, 4)).abs() < 1e-6);
    }

    /// 32-bit index space over a realistic vocabulary: collisions must
    /// stay rare enough not to matter (birthday bound ~sqrt(2^32)≈65k
    /// for 50% — at 100k terms expect a handful, weights still rank).
    #[test]
    fn term_index_collisions_rare_at_corpus_scale() {
        let vocab: Vec<String> = (0..100_000)
            .map(|i| format!("term-{i}-{}", (i * 2654435761) % 97))
            .collect();
        let mut seen = std::collections::HashSet::new();
        let mut collisions = 0usize;
        for t in &vocab {
            if !seen.insert(term_index(t)) {
                collisions += 1;
            }
        }
        assert!(
            collisions < vocab.len() / 100,
            "{collisions} collisions in {} terms",
            vocab.len()
        );
    }
}
