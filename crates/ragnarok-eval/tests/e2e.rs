//! End-to-end eval harness test: generate the ci-profile synthetic
//! corpus, ingest it through the real pipeline into throwaway
//! postgres+qdrant, run the golden query set, and check the artifact.
//!
//! This is also the parser/ingestion bug-finder for the corpus (R0.3):
//! any pipeline crash surfaces here.

use ragnarok_eval::inprocess::{self, InprocessRun};
use ragnarok_eval::{RunArtifact, SearchTuning};
use std::path::PathBuf;

fn golden_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("golden/golden-ci.jsonl")
}

fn corpus_config(out: &std::path::Path) -> ragnarok_corpusgen::CorpusConfig {
    ragnarok_corpusgen::CorpusConfig {
        profile: ragnarok_corpusgen::Profile::Ci,
        seed: ragnarok_corpusgen::CorpusConfig::default().seed,
        out_dir: out.to_path_buf(),
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn inprocess_eval_on_ci_corpus() {
    let dir = tempfile::tempdir().unwrap();
    let corpus = dir.path().join("corpus");
    let gen = ragnarok_corpusgen::generate(&corpus_config(&corpus)).unwrap();
    assert!(gen.truth.stats.messages > 1000);

    let artifact = inprocess::run(InprocessRun {
        corpus_dir: corpus,
        golden_path: golden_path(),
        label: "test-ci".into(),
        tuning: SearchTuning::default(),
        retrieval: Default::default(),
        multivec: Default::default(),
        email_dedup: Default::default(),
        onnx: None,
        repeat: 1,
        concurrency: 1,
    })
    .await
    .expect("in-process eval run failed");

    // ---- artifact shape -----------------------------------------------------
    assert_eq!(artifact.schema, ragnarok_eval::ARTIFACT_SCHEMA);
    assert_eq!(artifact.target, "inprocess");
    assert_eq!(artifact.corpus.profile.as_deref(), Some("ci"));
    assert!(artifact.queries.len() >= 100, "golden set too small");

    // ---- sanity floors -------------------------------------------------------
    // Absolute numbers are the *measurement*, not a target — R0.4 freezes
    // them as the baseline and R1/R2/R3 move them. The hashing embedder
    // splits "INV-2024-0001" into inv/2024/0001, so exact-term recall is
    // legitimately low today; these floors only catch a broken harness
    // (all-zero metrics, empty match set, corpus/golden mismatch).
    let m = &artifact.metrics;
    assert!(m.queries > 100);
    assert!(
        m.recall_at_10 > 0.01,
        "recall@10 suspiciously low: {:.4} — check golden/corpus mismatch",
        m.recall_at_10
    );
    assert!(
        m.ndcg_at_10 > 0.01,
        "nDCG@10 suspiciously low: {:.4}",
        m.ndcg_at_10
    );
    assert!(
        artifact
            .queries
            .iter()
            .filter(|q| !q.matched.is_empty())
            .count()
            > 40,
        "too few queries produced golden matches — doc-path resolution likely broken"
    );

    // ---- per-tag coverage ----------------------------------------------------
    // golden tags use "de"/"en" for the german/english slices
    for tag in [
        "exact-term",
        "semantic",
        "de",
        "en",
        "email-metadata",
        "quoted-thread",
    ] {
        assert!(
            artifact.per_tag.contains_key(tag),
            "missing per-tag metrics for {tag}"
        );
    }
    eprintln!(
        "eval metrics: r@5 {:.4} r@10 {:.4} r@20 {:.4} mrr {:.4} ndcg {:.4}",
        m.recall_at_5, m.recall_at_10, m.recall_at_20, m.mrr_at_10, m.ndcg_at_10
    );
    for (tag, tm) in &artifact.per_tag {
        eprintln!(
            "  {tag:<18} n={:<4} r@10 {:.3} ndcg {:.3}",
            tm.queries, tm.recall_at_10, tm.ndcg_at_10
        );
    }
}

/// The regression gate must fail on a deliberately degraded artifact —
/// proves the CI gate works without needing a second ingest.
#[test]
fn baseline_gate_catches_degradation() {
    use ragnarok_eval::QueryResult;

    fn artifact(recall10: f64, ndcg10: f64) -> RunArtifact {
        let q = QueryResult {
            query: "q".into(),
            tags: vec!["t".into()],
            relevant_count: 1,
            recall_at_5: recall10,
            recall_at_10: recall10,
            recall_at_20: recall10,
            mrr_at_10: 1.0,
            ndcg_at_10: ndcg10,
            matched: vec![],
            latency_ms: None,
        };
        RunArtifact::assemble(
            "x".into(),
            "inprocess".into(),
            ragnarok_eval::CorpusInfo {
                profile: None,
                seed: None,
            },
            serde_json::json!({}),
            vec![q],
        )
    }

    let baseline = artifact(0.9, 0.8);
    let good = artifact(0.898, 0.798); // drops of 0.002 — within 0.005
    assert!(good.regressions(&baseline, 0.005, 0.005).is_empty());

    let bad = artifact(0.5, 0.8); // recall@10 collapse
    let regs = bad.regressions(&baseline, 0.005, 0.005);
    assert!(!regs.is_empty(), "gate failed to catch recall regression");
    assert!(regs.iter().any(|r| r.contains("recall@10")));

    let bad_ndcg = artifact(0.9, 0.5);
    let regs = bad_ndcg.regressions(&baseline, 0.005, 0.005);
    assert!(regs.iter().any(|r| r.contains("ndcg@10")));
}
