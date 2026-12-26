//! Metric computation for the eval harness — pure functions, unit-tested.

use crate::{Metrics, QueryResult};

/// Per-query metric bundle (also stored flattened on [`QueryResult`]).
#[derive(Debug, Clone, Copy, Default)]
pub struct QueryScore {
    pub recall_at_5: f64,
    pub recall_at_10: f64,
    pub recall_at_20: f64,
    pub mrr_at_10: f64,
    pub ndcg_at_10: f64,
}

const K_VALUES: [usize; 3] = [5, 10, 20];

/// Score one query.
///
/// `relevant`: (golden doc key, grade 1..=3) pairs from the golden set.
/// `matched`: (golden doc key, grade, rank) triples for retrieved hits
/// that correspond to a golden doc — `rank` is the 0-based position in
/// the FULL result list (irrelevant hits included), already deduplicated
/// to one entry per document.
///
/// Queries with an empty `relevant` set (negative controls) score zero
/// on every metric and are excluded from aggregation by the caller.
pub fn score_query(relevant: &[(String, u8)], matched: &[(String, u8, usize)]) -> QueryScore {
    if relevant.is_empty() {
        return QueryScore::default();
    }
    let mut positions: Vec<(usize, u8)> = matched
        .iter()
        .map(|(_, g, r)| (*r, *g))
        .collect();
    positions.sort_by_key(|(i, _)| *i);
    positions.dedup_by_key(|(i, _)| *i);

    let mut score = QueryScore::default();
    for (idx, &k) in K_VALUES.iter().enumerate() {
        let found = positions.iter().filter(|(i, _)| *i < k).count();
        let r = found as f64 / relevant.len() as f64;
        match idx {
            0 => score.recall_at_5 = r,
            1 => score.recall_at_10 = r,
            _ => score.recall_at_20 = r,
        }
    }
    if let Some((rank, _)) = positions.iter().find(|(i, _)| *i < 10) {
        score.mrr_at_10 = 1.0 / (*rank as f64 + 1.0);
    }
    // nDCG@10: gain = 2^grade - 1, discount log2(rank+1) with rank 1-based
    let dcg: f64 = positions
        .iter()
        .filter(|(i, _)| *i < 10)
        .map(|&(i, g)| ((1u64 << g.min(10)) - 1) as f64 / ((i + 2) as f64).log2())
        .sum();
    let mut ideal: Vec<u8> = relevant.iter().map(|(_, g)| *g).collect();
    ideal.sort_unstable_by(|a, b| b.cmp(a));
    let idcg: f64 = ideal
        .iter()
        .take(10)
        .enumerate()
        .map(|(i, &g)| ((1u64 << g.min(10)) - 1) as f64 / ((i + 2) as f64).log2())
        .sum();
    score.ndcg_at_10 = if idcg > 0.0 { dcg / idcg } else { 0.0 };
    score
}

/// Mean of per-query scores. Empty input → zeroed metrics.
pub fn aggregate<'a>(scores: impl Iterator<Item = QueryScore>) -> Metrics {
    let mut m = Metrics::default();
    for s in scores {
        m.queries += 1;
        m.recall_at_5 += s.recall_at_5;
        m.recall_at_10 += s.recall_at_10;
        m.recall_at_20 += s.recall_at_20;
        m.mrr_at_10 += s.mrr_at_10;
        m.ndcg_at_10 += s.ndcg_at_10;
    }
    if m.queries > 0 {
        let n = m.queries as f64;
        m.recall_at_5 /= n;
        m.recall_at_10 /= n;
        m.recall_at_20 /= n;
        m.mrr_at_10 /= n;
        m.ndcg_at_10 /= n;
    }
    m
}

/// Aggregate overall + per-tag. Queries with no relevant docs
/// (negative controls) are excluded from every mean — they exist to be
/// inspected, not averaged.
pub fn aggregate_by_tag(queries: &[QueryResult]) -> std::collections::BTreeMap<String, Metrics> {
    let mut per_tag: std::collections::BTreeMap<String, Vec<QueryScore>> =
        std::collections::BTreeMap::new();
    for q in queries {
        if q.relevant_count == 0 {
            continue;
        }
        for tag in &q.tags {
            per_tag
                .entry(tag.clone())
                .or_default()
                .push(q.metrics());
        }
    }
    per_tag
        .into_iter()
        .map(|(tag, scores)| (tag, aggregate(scores.into_iter())))
        .collect()
}

/// Aggregate overall metrics from query results (same exclusion rule).
pub fn aggregate_results(queries: &[QueryResult]) -> Metrics {
    aggregate(
        queries
            .iter()
            .filter(|q| q.relevant_count > 0)
            .map(|q| q.metrics()),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rel(pairs: &[(&str, u8)]) -> Vec<(String, u8)> {
        pairs
            .iter()
            .map(|(k, g)| (k.to_string(), *g))
            .collect()
    }

    fn m(key: &str, grade: u8, rank: usize) -> (String, u8, usize) {
        (key.to_string(), grade, rank)
    }

    #[test]
    fn perfect_ranking_scores_one() {
        let r = rel(&[("a", 3), ("b", 2), ("c", 1)]);
        let matched = vec![m("a", 3, 0), m("b", 2, 1), m("c", 1, 2)];
        let s = score_query(&r, &matched);
        assert_eq!(s.recall_at_5, 1.0);
        assert_eq!(s.recall_at_20, 1.0);
        assert_eq!(s.mrr_at_10, 1.0);
        assert!((s.ndcg_at_10 - 1.0).abs() < 1e-9);
    }

    #[test]
    fn true_ranks_drive_recall_and_mrr() {
        // relevant doc at true rank 3 (two irrelevant hits before it)
        let r = rel(&[("a", 3), ("b", 3), ("c", 3), ("d", 3)]);
        let matched = vec![m("a", 3, 3)];
        let s = score_query(&r, &matched);
        assert_eq!(s.recall_at_5, 0.25); // rank 3 < 5
        assert_eq!(s.mrr_at_10, 1.0 / 4.0);
        // at rank 12 nothing counts for top-10 metrics
        let matched_far = vec![m("a", 3, 12)];
        let s2 = score_query(&r, &matched_far);
        assert_eq!(s2.recall_at_10, 0.0);
        assert_eq!(s2.mrr_at_10, 0.0);
        assert_eq!(s2.recall_at_20, 0.25);
    }

    #[test]
    fn missing_relevant_lowers_recall() {
        let r = rel(&[("a", 3), ("b", 3), ("c", 3), ("d", 3)]);
        let matched = vec![m("a", 3, 0)];
        let s = score_query(&r, &matched);
        assert_eq!(s.recall_at_5, 0.25);
        assert_eq!(s.recall_at_20, 0.25);
        assert_eq!(s.mrr_at_10, 1.0);
        assert!(s.ndcg_at_10 < 1.0);
    }

    #[test]
    fn graded_ndcg_prefers_high_grade_first() {
        let r = rel(&[("low", 1), ("high", 3)]);
        let good = score_query(&r, &[m("high", 3, 0), m("low", 1, 1)]);
        let bad = score_query(&r, &[m("low", 1, 0), m("high", 3, 1)]);
        assert!(good.ndcg_at_10 > bad.ndcg_at_10);
    }

    #[test]
    fn empty_relevant_scores_zero() {
        let s = score_query(&[], &[m("a", 3, 0)]);
        assert_eq!(s.recall_at_10, 0.0);
        assert_eq!(s.ndcg_at_10, 0.0);
    }

    #[test]
    fn aggregate_skips_empty_relevant() {
        let qs = vec![
            QueryResult {
                query: "q1".into(),
                tags: vec!["t".into()],
                relevant_count: 2,
                recall_at_5: 1.0,
                recall_at_10: 1.0,
                recall_at_20: 1.0,
                mrr_at_10: 1.0,
                ndcg_at_10: 1.0,
                matched: vec![],
            },
            QueryResult {
                query: "neg".into(),
                tags: vec!["negative-control".into()],
                relevant_count: 0,
                recall_at_5: 0.0,
                recall_at_10: 0.0,
                recall_at_20: 0.0,
                mrr_at_10: 0.0,
                ndcg_at_10: 0.0,
                matched: vec![],
            },
        ];
        let m = crate::score::aggregate_results(&qs);
        assert_eq!(m.queries, 1);
        assert_eq!(m.recall_at_10, 1.0);
        let tags = crate::score::aggregate_by_tag(&qs);
        assert!(tags.contains_key("t"));
        assert!(!tags.contains_key("negative-control"));
    }
}
