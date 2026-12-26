//! `ragnarok-eval` — golden-set retrieval evaluation harness (R0.2).
//!
//! Runs a versioned JSONL golden query set against a corpus and scores
//! recall@k / MRR / nDCG per query, overall, and per tag. Two targets:
//! [`inprocess`] (throwaway postgres+qdrant via the S1 test-support
//! harness, real ingestion pipeline) and [`daemon`] (an already-running
//! ragnarok over its HTTP API — mandatory for measuring the pre-redesign
//! v1 baseline, which has no postgres/qdrant-server backends).
//!
//! Output is a schema-versioned JSON [`RunArtifact`] plus a `--baseline`
//! regression gate: metric drops beyond configured thresholds exit
//! non-zero so CI can gate on retrieval quality.
//!
//! The golden set (`golden/*.jsonl`) is reviewed data, not code — see
//! `golden/README.md`.

pub mod daemon;
pub mod golden;
pub mod inprocess;
pub mod score;

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Current artifact schema version — bump on any breaking change.
pub const ARTIFACT_SCHEMA: u32 = 1;

/// Aggregated retrieval metrics over a query set (or one tag slice).
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct Metrics {
    pub queries: usize,
    /// Fraction of relevant docs found in the top-k (doc-level).
    pub recall_at_5: f64,
    pub recall_at_10: f64,
    pub recall_at_20: f64,
    /// Reciprocal rank of the first relevant hit within top-10.
    pub mrr_at_10: f64,
    /// Graded nDCG within top-10 (gain = 2^grade - 1).
    pub ndcg_at_10: f64,
}

/// Per-query outcome recorded in the artifact.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QueryResult {
    pub query: String,
    pub tags: Vec<String>,
    /// Number of relevant docs in the golden set (0 = negative control).
    pub relevant_count: usize,
    pub recall_at_5: f64,
    pub recall_at_10: f64,
    pub recall_at_20: f64,
    pub mrr_at_10: f64,
    pub ndcg_at_10: f64,
    /// Top hits that matched a golden doc: (golden doc key, grade, rank).
    pub matched: Vec<(String, u8, usize)>,
    /// End-to-end search latency for this query (R1.6 fusion spike) —
    /// in-process: `SearchEngine::search`; http: client-observed POST
    /// round-trip. `None` for artifacts written before R1.6.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub latency_ms: Option<f64>,
}

impl QueryResult {
    fn metrics(&self) -> score::QueryScore {
        score::QueryScore {
            recall_at_5: self.recall_at_5,
            recall_at_10: self.recall_at_10,
            recall_at_20: self.recall_at_20,
            mrr_at_10: self.mrr_at_10,
            ndcg_at_10: self.ndcg_at_10,
        }
    }
}

/// One eval run — the committed/CI artifact.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RunArtifact {
    pub schema: u32,
    pub label: String,
    /// `"inprocess"` or the http base URL used.
    pub target: String,
    pub corpus: CorpusInfo,
    /// Effective search tuning for this run (A/B comparisons are CLI
    /// invocations, not code changes).
    pub search: serde_json::Value,
    pub metrics: Metrics,
    pub per_tag: BTreeMap<String, Metrics>,
    pub queries: Vec<QueryResult>,
    /// Frozen-baseline provenance (R0.4): which commit/embedder/storage
    /// backend produced this artifact. Absent on ad-hoc runs.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub provenance: Option<Provenance>,
    /// Raw per-query latency samples in milliseconds from extra timed
    /// passes (`--repeat`/`--concurrency`, R1.6 spike). Absent when only
    /// the single scored pass ran.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub latency_samples: Option<Vec<f64>>,
    /// Wall-clock milliseconds the corpus ingestion phase took —
    /// throughput numerator for epic closeouts (R1.8).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ingest_ms: Option<u64>,
    /// R2.6: multivec row-count distribution observed during ingest
    /// (`pgmeta::multivec_row_stats` — chunks with/without rows, total,
    /// avg/p95, per doc type). The storage-cost side of adaptive-budget
    /// A/B runs. Absent when multivec is off or the target can't report.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub multivec_rows: Option<serde_json::Value>,
}

/// Identity of the system that produced a [`RunArtifact`] — required
/// content of committed baselines under `eval/baselines/` (R0.4).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Provenance {
    /// Exact git commit of the measured binary (`git rev-parse HEAD`).
    pub commit: Option<String>,
    /// Embedder identity, e.g. `"hashing"` or `"onnx:bge-m3"`.
    pub embedder: Option<String>,
    /// `ragnarok storage-report --json` output for the measured
    /// backends (schema-versioned on its own).
    pub storage: Option<serde_json::Value>,
    /// Free-text reproduction notes (binary flags, data-dir layout…).
    pub notes: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CorpusInfo {
    /// `corpus-truth.json` profile ("ci", "full", …) when available.
    pub profile: Option<String>,
    pub seed: Option<u64>,
}

impl RunArtifact {
    /// Build the artifact from scored query results.
    pub fn assemble(
        label: String,
        target: String,
        corpus: CorpusInfo,
        search: serde_json::Value,
        queries: Vec<QueryResult>,
    ) -> Self {
        let metrics = score::aggregate(queries.iter().map(|q| q.metrics()));
        let per_tag = score::aggregate_by_tag(&queries);
        RunArtifact {
            schema: ARTIFACT_SCHEMA,
            label,
            target,
            corpus,
            search,
            metrics,
            per_tag,
            queries,
            provenance: None,
            latency_samples: None,
            ingest_ms: None,
            multivec_rows: None,
        }
    }

    /// Regression check against a previous artifact. Returns the list of
    /// violated thresholds (empty = pass). `max_drop` values are absolute
    /// fractions (0.005 = 0.5pp).
    pub fn regressions(
        &self,
        baseline: &RunArtifact,
        max_recall10_drop: f64,
        max_ndcg10_drop: f64,
    ) -> Vec<String> {
        let mut out = Vec::new();
        let pairs = [
            (
                "recall@10",
                self.metrics.recall_at_10,
                baseline.metrics.recall_at_10,
                max_recall10_drop,
            ),
            (
                "ndcg@10",
                self.metrics.ndcg_at_10,
                baseline.metrics.ndcg_at_10,
                max_ndcg10_drop,
            ),
        ];
        for (name, cur, base, max_drop) in pairs {
            if base - cur > max_drop {
                out.push(format!(
                    "{name} regressed {:.4} → {:.4} (drop {:.4} > {max_drop})",
                    base,
                    cur,
                    base - cur
                ));
            }
        }
        // per-tag regressions are reported but only fail the gate when
        // the tag has enough queries to be meaningful (>= 5). The
        // per-tag epsilon is 4x the overall one: qdrant HNSW graphs are
        // built from concurrency-dependent insertion order, so small
        // tags (n≈10–30) show ~1–1.5pp cross-environment jitter on
        // borderline hits — observed on identical code, e.g. de
        // nDCG@10 0.175 → 0.164 and email-metadata 0.049 → 0.037 between
        // a local run and GitHub Actions (R1.2, PR #58). Epic-scale
        // regressions move tags by several pp, far above this floor.
        for (tag, bm) in &baseline.per_tag {
            if bm.queries < 5 {
                continue;
            }
            if let Some(cm) = self.per_tag.get(tag) {
                if bm.recall_at_10 - cm.recall_at_10 > max_recall10_drop * 4.0 {
                    out.push(format!(
                        "tag {tag:?} recall@10 regressed {:.4} → {:.4}",
                        bm.recall_at_10, cm.recall_at_10
                    ));
                }
                if bm.ndcg_at_10 - cm.ndcg_at_10 > max_ndcg10_drop * 4.0 {
                    out.push(format!(
                        "tag {tag:?} ndcg@10 regressed {:.4} → {:.4}",
                        bm.ndcg_at_10, cm.ndcg_at_10
                    ));
                }
            }
        }
        out
    }
}

/// Shared hit-scoring path for both targets: `hit_paths` are document
/// paths in rank order (already deduplicated to one entry per document —
/// callers dedupe by document id or path). Returns the query score and
/// the (doc key, grade, rank) matches recorded in the artifact.
pub(crate) fn score_hit_paths(
    q: &crate::golden::GoldenQuery,
    hit_paths: &[String],
) -> (score::QueryScore, Vec<(String, u8, usize)>) {
    let relevant: Vec<(String, u8)> = q
        .relevant
        .iter()
        .map(|r| (r.doc.clone(), r.grade))
        .collect();
    let matched = golden::match_hits(hit_paths.iter().map(|s| s.as_str()), q);
    let s = score::score_query(&relevant, &matched);
    (s, matched)
}

/// Optional `[search]` overrides from `--config file.toml` — merged onto
/// [`ragnarok_core::SearchRequest::new`] per query. Every field optional;
/// unset fields keep engine defaults.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct SearchTuning {
    pub limit: Option<usize>,
    pub dense_candidates: Option<usize>,
    pub fts_candidates: Option<usize>,
    pub rrf_k: Option<f32>,
    pub dense_weight: Option<f32>,
    pub bm25_weight: Option<f32>,
    pub colbert_weight: Option<f32>,
    pub rerank_top: Option<usize>,
    pub mmr_lambda: Option<f32>,
    pub exact_boost: Option<f32>,
    pub expand: Option<String>,
    pub mode: Option<String>,
}

impl SearchTuning {
    /// Apply the set fields onto a fresh request for `query`.
    pub fn apply(&self, query: &str) -> ragnarok_core::SearchRequest {
        let mut req = ragnarok_core::SearchRequest::new(query.to_string());
        if let Some(v) = self.limit {
            req.limit = v;
        }
        if let Some(v) = self.dense_candidates {
            req.dense_candidates = Some(v);
        }
        if let Some(v) = self.fts_candidates {
            req.fts_candidates = Some(v);
        }
        if let Some(v) = self.rrf_k {
            req.rrf_k = Some(v);
        }
        if let Some(v) = self.dense_weight {
            req.dense_weight = Some(v);
        }
        if let Some(v) = self.bm25_weight {
            req.bm25_weight = Some(v);
        }
        if let Some(v) = self.colbert_weight {
            req.colbert_weight = Some(v);
        }
        if let Some(v) = self.rerank_top {
            req.rerank_top = v;
        }
        if let Some(v) = self.mmr_lambda {
            req.mmr_lambda = v;
        }
        if let Some(v) = self.exact_boost {
            req.exact_boost = v;
        }
        if let Some(v) = &self.expand {
            req.expand = Some(v.clone());
        }
        if let Some(v) = &self.mode {
            req.mode = Some(v.clone());
        }
        req
    }

    /// Serialize for the artifact's `search` field.
    pub fn to_json(&self) -> serde_json::Value {
        serde_json::to_value(self).unwrap_or(serde_json::Value::Null)
    }
}
