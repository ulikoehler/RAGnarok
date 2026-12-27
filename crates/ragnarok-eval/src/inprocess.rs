//! `--target inprocess` — throwaway postgres + qdrant via the S1
//! test-support harness, real ingestion pipeline, in-process
//! `SearchEngine`. This is the fast path; the mandatory external-daemon
//! mode lives in [`crate::daemon`].

use crate::golden::{self, GoldenQuery};
use crate::score;
use crate::{CorpusInfo, Metrics, Provenance, QueryResult, RunArtifact, SearchTuning};
use anyhow::{Context, Result};
use futures::StreamExt;
use ragnarok_core::config::{MultivecConfig, RetrievalConfig};
use ragnarok_core::ResourceConfig;
use ragnarok_core::{CrawlerConfig, QdrantConfig, SearchHit, Source, SourceConfig};
use ragnarok_crawler::IngestPipeline;
use ragnarok_inference::{HashingEmbedder, InferencePool};
use ragnarok_resource::ResourceMonitor;
use ragnarok_store::{MetadataDb, SearchEngine};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use tokio::sync::broadcast;
use tokio_util::sync::CancellationToken;

/// ONNX embedder selection for in-process eval runs (#67 — real-model
/// quality measurements, e.g. bge-m3 with the shipped multivec config).
#[derive(Debug, Clone)]
pub struct OnnxEvalOptions {
    /// Registry id (`bge-m3`, `bge-m3-int8`, …).
    pub model_id: String,
    /// Directory holding the graph + tokenizer.json.
    pub model_dir: PathBuf,
    /// ORT execution provider (`auto`/`cpu`/`vulkan`/…).
    pub provider: String,
    /// Inference pool worker count (thread split).
    pub workers: usize,
}

/// Everything needed for one in-process eval run.
pub struct InprocessRun {
    /// Corpus root containing `maildir/`, `docs/` and `corpus-truth.json`.
    pub corpus_dir: PathBuf,
    pub golden_path: PathBuf,
    pub label: String,
    pub tuning: SearchTuning,
    /// `[retrieval]` config for the throwaway engine — defaults give
    /// sparse BM25 + uniform channel weights. `--bm25-flavor` and
    /// `[search]` weight overrides cover the A/B surface (R1.3/R1.4).
    pub retrieval: RetrievalConfig,
    /// `[multivec]` config for the throwaway engine (R2.4+ A/B runs).
    pub multivec: MultivecConfig,
    /// `[email_dedup]` config for the throwaway pipeline (R3.5 A/B:
    /// `--no-inline-context` disables excerpt attachment).
    pub email_dedup: ragnarok_core::EmailDedupConfig,
    /// Use a real ONNX model instead of the deterministic hashing
    /// embedder (None = hashing).
    pub onnx: Option<OnnxEvalOptions>,
    /// Total query passes. Pass 0 always scores every golden query
    /// (sequential); passes 1..repeat are latency-only timed loops
    /// (R1.6 fusion spike).
    pub repeat: usize,
    /// Max in-flight queries on the latency-only passes.
    pub concurrency: usize,
}

/// Read `corpus-truth.json` for artifact provenance (best-effort).
fn corpus_info(corpus_dir: &Path) -> CorpusInfo {
    let p = corpus_dir.join("corpus-truth.json");
    let v: serde_json::Value = std::fs::read_to_string(&p)
        .ok()
        .and_then(|s| serde_json::from_str(&s).ok())
        .unwrap_or(serde_json::Value::Null);
    CorpusInfo {
        profile: v
            .get("profile")
            .and_then(|x| x.as_str())
            .map(str::to_string),
        seed: v.get("seed").and_then(|x| x.as_u64()),
    }
}

/// Build the `SearchRequest` for one golden query. `limit` is raised to
/// at least 20 so recall@20 is measurable.
fn request_for(q: &GoldenQuery, tuning: &SearchTuning) -> ragnarok_core::SearchRequest {
    let mut req = tuning.apply(&q.query);
    req.limit = req.limit.max(20);
    req
}

/// Score hits against the golden relevant set. Dedupe by document_id —
/// a doc's best (first) chunk rank counts; the doc path is unique per
/// document so path-dedup downstream stays consistent.
fn score_hits(
    q: &GoldenQuery,
    hits: &[SearchHit],
) -> (score::QueryScore, Vec<(String, u8, usize)>) {
    let mut seen_docs = std::collections::HashSet::new();
    let mut paths: Vec<String> = Vec::new();
    for h in hits {
        if seen_docs.insert(h.document_id) {
            paths.push(h.path.clone());
        }
    }
    crate::score_hit_paths(q, &paths)
}

pub(crate) fn to_query_result(
    q: &GoldenQuery,
    s: score::QueryScore,
    matched: Vec<(String, u8, usize)>,
) -> QueryResult {
    QueryResult {
        query: q.query.clone(),
        tags: q.tags.clone(),
        relevant_count: q.relevant.len(),
        recall_at_5: s.recall_at_5,
        recall_at_10: s.recall_at_10,
        recall_at_20: s.recall_at_20,
        mrr_at_10: s.mrr_at_10,
        ndcg_at_10: s.ndcg_at_10,
        matched,
        latency_ms: None,
    }
}

/// Ingest `maildir/` + `docs/` through the real pipeline, then run every
/// golden query through `SearchEngine::search`.
pub async fn run(opts: InprocessRun) -> Result<RunArtifact> {
    let golden_queries = golden::load(&opts.golden_path)?;
    let corpus = corpus_info(&opts.corpus_dir);

    // --- throwaway backends -------------------------------------------------
    let pg = ragnarok_testsupport::postgres().await;
    // declare the db guard FIRST so it drops LAST (after meta/engine pools)
    let db = pg.database("eval").await?;
    let qdrant = ragnarok_testsupport::qdrant().await;
    let col = qdrant.reserve("evalchunks");

    let meta = Arc::new(MetadataDb::connect(db.url(), 8).await?);
    // R2.6: the embedder must carry the SAME multivec policy as the
    // engine — row budgets/enablement are applied at embed time.
    // 512 = production `inference.max_colbert_tokens` default so the
    // candidate pool matches the daemon's hashing path.
    let (embedder, embedder_label): (Arc<dyn ragnarok_inference::Embedder>, String) =
        match &opts.onnx {
            Some(o) => {
                let spec = ragnarok_inference::model_spec(&o.model_id).ok_or_else(|| {
                    let known: Vec<&str> = ragnarok_inference::model_registry()
                        .iter()
                        .map(|s| s.id)
                        .collect();
                    anyhow::anyhow!(
                        "unknown ONNX model id '{}' — registered: {}",
                        o.model_id,
                        known.join(", ")
                    )
                })?;
                let emb = ragnarok_inference::onnx::OnnxEmbedder::load(
                    &o.model_dir,
                    spec,
                    512,
                    &o.provider,
                    o.workers.max(1),
                    opts.multivec.clone(),
                )?;
                (emb, format!("onnx:{}", spec.id))
            }
            None => (
                Arc::new(HashingEmbedder::new(512, opts.multivec.clone())),
                "hashing".to_string(),
            ),
        };
    let dense_dim = embedder.dense_dim();
    let data_dir = tempfile::tempdir()?;
    let qcfg = QdrantConfig {
        url: Some(col.grpc_url().to_string()),
        collection: Some(col.name().to_string()),
    };
    let engine = SearchEngine::open(
        data_dir.path(),
        meta.clone(),
        embedder.clone(),
        dense_dim,
        &qcfg,
        opts.retrieval.clone(),
        opts.multivec.clone(),
        opts.email_dedup.enabled,
    )
    .await?;

    // --- ingestion through the real pipeline ---------------------------------
    let ingest_start = std::time::Instant::now();
    let monitor = ResourceMonitor::sysinfo(ResourceConfig::default());
    let bp = monitor.controller();
    let pool = InferencePool::new(embedder, 2, 8, bp.clone());
    let (tx, _rx) = broadcast::channel(256);
    let pipeline = IngestPipeline::new(
        engine.clone(),
        pool,
        bp,
        &CrawlerConfig::default(),
        &opts.email_dedup,
        tx,
    );
    let cancel = CancellationToken::new();

    let mail_src = Source::new(
        "eval-mail",
        SourceConfig::Maildir {
            path: opts.corpus_dir.join("maildir"),
            include_subfolders: true,
            poll_interval_secs: 300,
        },
    );
    let docs_src = Source::new(
        "eval-docs",
        SourceConfig::FileSystem {
            path: opts.corpus_dir.join("docs"),
            recursive: true,
            include: vec![],
            exclude: vec![],
            watch: false,
        },
    );
    meta.upsert_source(&mail_src).await?;
    meta.upsert_source(&docs_src).await?;

    let indexed_mail = pipeline
        .remote_cycle(&mail_src, &cancel)
        .await
        .context("maildir ingest cycle")?;
    tracing::info!(indexed_mail, "eval: maildir ingested");
    pipeline.run_fs_source(docs_src, cancel.clone()).await;
    let stats = engine.stats().await?;
    let ingest_ms = ingest_start.elapsed().as_millis() as u64;
    // R2.6: capture the stored-row distribution before teardown — the
    // storage-cost half of adaptive-budget A/B comparisons.
    let multivec_rows = if opts.multivec.enabled {
        meta.multivec_row_stats()
            .await
            .ok()
            .and_then(|s| serde_json::to_value(s).ok())
    } else {
        None
    };
    // R2.7: full storage report (pg sizes + qdrant estimate + colbert
    // rows + amplification) captured while the throwaway backends are
    // still alive — lands in provenance.storage like a daemon-side
    // `ragnarok storage-report --json`.
    let storage_report = match meta.storage_report(col.grpc_url(), col.name()).await {
        Ok(r) => serde_json::to_value(r).ok(),
        Err(e) => {
            tracing::warn!(error = %e, "eval: storage report capture failed");
            None
        }
    };
    tracing::info!(
        docs = stats.documents,
        ingest_ms,
        "eval: ingestion complete"
    );

    // --- queries ---------------------------------------------------------------
    let mut results = Vec::with_capacity(golden_queries.len());
    for q in &golden_queries {
        let req = request_for(q, &opts.tuning);
        let t = std::time::Instant::now();
        let hits = engine.search(&req).await?;
        let (s, matched) = score_hits(q, &hits);
        let mut qr = to_query_result(q, s, matched);
        qr.latency_ms = Some(t.elapsed().as_secs_f64() * 1e3);
        results.push(qr);
    }

    // Latency-only passes (R1.6): repeat the query loop `repeat - 1`
    // more times with `concurrency` in-flight searches and collect raw
    // millisecond samples for percentile analysis. Results are
    // deterministic — only timings matter here.
    let mut latency_samples = Vec::new();
    for _ in 1..opts.repeat.max(1) {
        let reqs: Vec<_> = golden_queries
            .iter()
            .map(|q| request_for(q, &opts.tuning))
            .collect();
        let engine = Arc::clone(&engine);
        let mut pass: Vec<f64> = futures::stream::iter(reqs.iter().map(move |req| {
            let engine = Arc::clone(&engine);
            async move {
                let t = std::time::Instant::now();
                let _ = engine.search(req).await;
                t.elapsed().as_secs_f64() * 1e3
            }
        }))
        .buffered(opts.concurrency.max(1))
        .collect()
        .await;
        latency_samples.append(&mut pass);
    }

    // explicit teardown order: engine/meta pools before the pg database
    // guard drops, or postgres refuses to drop a database with open
    // connections.
    drop(engine);
    drop(meta);
    drop(col);
    drop(db);

    let mut artifact = RunArtifact::assemble(
        opts.label,
        "inprocess".to_string(),
        corpus,
        opts.tuning.to_json(),
        results,
    );
    if !latency_samples.is_empty() {
        artifact.latency_samples = Some(latency_samples);
    }
    artifact.ingest_ms = Some(ingest_ms);
    artifact.multivec_rows = multivec_rows;
    if storage_report.is_some() || opts.onnx.is_some() {
        artifact.provenance = Some(Provenance {
            commit: None,
            embedder: Some(embedder_label),
            storage: storage_report,
            notes: Some(
                "in-process throwaway backends; storage report captured pre-teardown".into(),
            ),
        });
    }
    Ok(artifact)
}

/// Convenience: load golden + corpus info without running (used by tests).
pub fn inspect(corpus_dir: &Path, golden_path: &Path) -> Result<(CorpusInfo, Vec<GoldenQuery>)> {
    Ok((corpus_info(corpus_dir), golden::load(golden_path)?))
}

/// Re-exported for callers that only need the metric type.
pub type EvalMetrics = Metrics;
