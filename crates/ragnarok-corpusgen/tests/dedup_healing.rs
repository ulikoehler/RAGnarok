//! R3.6.4 — self-healing at scale. Ingests the full ci corpus through
//! the real pipeline with `[email_dedup]` on, deletes ~10 % of the
//! documents that OWN quoted-paragraph hashes, drains
//! `dedup_reindex_queue` via forced re-ingest (the same path the
//! `dedupheal` background loop drives), then re-audits: zero dangling
//! owners, zero queued rows, dedup still effective.
//!
//! Carrier-safety: a hash whose owner is deleted is healed through one
//! surviving carrier. The delete set is therefore chosen so that every
//! hash owned by a deleted doc keeps at least one carrier OUTSIDE the
//! delete set — otherwise the hash would be genuinely orphaned (a real
//! limitation, not a healing bug) and the audit could never converge.

use ragnarok_core::config::{
    CrawlerConfig, EmailDedupConfig, MultivecConfig, QdrantConfig, ResourceConfig, RetrievalConfig,
};
use ragnarok_core::{DocumentId, Source, SourceConfig};
use ragnarok_corpusgen::{generate, CorpusConfig, Profile};
use ragnarok_crawler::remote::RemoteDoc;
use ragnarok_crawler::IngestPipeline;
use ragnarok_inference::{Embedder, HashingEmbedder, InferencePool};
use ragnarok_resource::ResourceMonitor;
use ragnarok_store::{MetadataDb, SearchEngine};
use std::collections::{BTreeSet, HashMap};
use std::path::Path;
use std::str::FromStr;
use std::sync::Arc;
use tokio::sync::broadcast;
use tokio_util::sync::CancellationToken;

fn gen(dir: &Path) {
    generate(&CorpusConfig {
        profile: Profile::Ci,
        seed: 0x52A0_3C0E,
        out_dir: dir.to_path_buf(),
    })
    .unwrap();
}

/// Rebuild the `RemoteDoc` a maildir record stands for — mirrors
/// `routes::reingest_record`'s remote branch (etag cleared so the
/// content hash decides, exactly like the production reindex path).
fn remote_doc_for(rec: &ragnarok_core::DocumentRecord) -> RemoteDoc {
    RemoteDoc {
        vpath: rec.path.clone(),
        title: rec.metadata.get("title").cloned().unwrap_or_default(),
        mime: rec
            .metadata
            .get("mime")
            .cloned()
            .unwrap_or_else(|| "message/rfc822".to_string()),
        modified: rec.modified,
        etag: None,
        size: Some(rec.size),
        ocr_text: None,
        metadata: rec.metadata.clone(),
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn dedup_owner_deletion_self_heals_at_scale() {
    let dir = tempfile::tempdir().unwrap();
    gen(dir.path());
    let corpus = dir.path();

    // --- throwaway backends + real pipeline (dedup ON) ---------------------
    let pg = ragnarok_testsupport::postgres().await;
    let db = pg.database("dedupheal").await.unwrap();
    let qdrant = ragnarok_testsupport::qdrant().await;
    let col = qdrant.reserve("deduphealchunks");

    let meta = Arc::new(MetadataDb::connect(db.url(), 8).await.unwrap());
    let embedder: Arc<dyn Embedder> =
        Arc::new(HashingEmbedder::new(512, MultivecConfig::default()));
    let dense_dim = embedder.dense_dim();
    let data_dir = tempfile::tempdir().unwrap();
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
        RetrievalConfig::default(),
        MultivecConfig::default(),
        true, // dedup enabled — this is the R3 epic's configuration
    )
    .await
    .unwrap();

    let monitor = ResourceMonitor::sysinfo(ResourceConfig::default());
    let bp = monitor.controller();
    let pool = InferencePool::new(embedder, 2, 8, bp.clone());
    let (tx, _rx) = broadcast::channel(256);
    let pipeline = IngestPipeline::new(
        engine.clone(),
        pool,
        bp,
        &CrawlerConfig::default(),
        &EmailDedupConfig::default(),
        tx,
    );

    let mail_src = Source::new(
        "heal-mail",
        SourceConfig::Maildir {
            path: corpus.join("maildir"),
            include_subfolders: true,
            poll_interval_secs: 300,
        },
    );
    meta.upsert_source(&mail_src).await.unwrap();
    let cancel = CancellationToken::new();
    let indexed = pipeline.remote_cycle(&mail_src, &cancel).await.unwrap();
    assert!(
        indexed > 1000,
        "ci corpus should ingest ~1.5k mails, got {indexed}"
    );

    // --- baseline audit ----------------------------------------------------
    let base = meta.dedup_audit().await.unwrap();
    assert!(base.refs > 0, "corpus must exercise dedup refs");
    assert_eq!(base.owners_missing, 0, "fresh ingest: no dead owners");
    assert_eq!(base.queued, 0, "fresh ingest: queue empty");

    // --- map the dedup graph ----------------------------------------------
    // carrier doc -> hashes it skipped; hash -> owner doc (registry).
    let docs = meta.list_documents(Some(&mail_src.id)).await.unwrap();
    let mut carriers_of: HashMap<String, BTreeSet<String>> = HashMap::new(); // hash -> carrier doc ids
    let mut all_hashes: BTreeSet<String> = BTreeSet::new();
    for rec in &docs {
        let skipped = meta.dedup_refs_for(&rec.id.to_string()).await.unwrap();
        for h in skipped {
            all_hashes.insert(h.clone());
            carriers_of.entry(h).or_default().insert(rec.id.to_string());
        }
    }
    assert!(!all_hashes.is_empty());
    let hashes: Vec<String> = all_hashes.iter().cloned().collect();
    let owner_of = meta.dedup_lookup(&hashes).await.unwrap(); // hash -> owner doc id

    // owner doc id -> hashes it owns (only referenced hashes matter —
    // unreferenced owned hashes drop cleanly on owner delete).
    let mut owned_by: HashMap<String, Vec<String>> = HashMap::new();
    for (h, owner) in &owner_of {
        owned_by.entry(owner.clone()).or_default().push(h.clone());
    }
    let mut owner_ids: Vec<String> = owned_by.keys().cloned().collect();
    owner_ids.sort();
    assert!(
        owner_ids.len() > 100,
        "expected many dedup owners, got {}",
        owner_ids.len()
    );

    // Pick ~10 % of owners, then drop any whose deletion would orphan a
    // hash (all its carriers also deleted). Iterate to a fixpoint.
    let target = (owner_ids.len() / 10).max(1);
    let mut delete: BTreeSet<String> = owner_ids.iter().step_by(10).cloned().collect();
    // `step_by(10)` yields ceil(n/10) ≈ target; trim/pad deterministically.
    while delete.len() > target {
        delete.pop_last();
    }
    loop {
        let mut changed = false;
        for oid in delete.clone() {
            let orphans = owned_by[&oid].iter().any(|h| {
                carriers_of
                    .get(h)
                    .map(|cs| cs.iter().all(|c| delete.contains(c)))
                    .unwrap_or(false)
            });
            if orphans {
                delete.remove(&oid);
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    assert!(
        delete.len() >= target / 2,
        "carrier-safety pruning removed too many owners: {} < {}",
        delete.len(),
        target / 2
    );
    eprintln!(
        "dedup owners={} deleting={} ({}%)",
        owner_ids.len(),
        delete.len(),
        delete.len() * 100 / owner_ids.len()
    );

    // --- delete the owners --------------------------------------------------
    for oid in &delete {
        let id = DocumentId::from_str(oid).unwrap();
        engine.delete_document(id).await.unwrap();
    }
    let mid = meta.dedup_audit().await.unwrap();
    assert!(
        mid.owners_missing > 0,
        "deleted owners must leave dead refs"
    );
    assert!(mid.queued > 0, "delete must enqueue live carriers");
    eprintln!(
        "post-delete audit: registered={} owners_missing={} queued={}",
        mid.registered, mid.owners_missing, mid.queued
    );

    // --- drain the queue (mirrors dedupheal::run's drain_once) --------------
    for round in 0..20 {
        let pending = meta.dedup_queue_pending(500).await.unwrap();
        if pending.is_empty() {
            break;
        }
        for oid in pending {
            let id = DocumentId::from_str(&oid).unwrap();
            let Some(rec) = meta.get_document(id).await.unwrap() else {
                // carrier vanished between enqueue and drain — ack anyway
                meta.dedup_queue_ack(&oid).await.unwrap();
                continue;
            };
            let doc = remote_doc_for(&rec);
            pipeline
                .ingest_remote_reindex(&rec.source_id, &mail_src.config, &doc)
                .await
                .unwrap_or_else(|e| panic!("heal re-ingest of {oid} failed: {e}"));
            // ack ONLY after the re-ingest committed (crash-safe resume)
            meta.dedup_queue_ack(&oid).await.unwrap();
        }
        if round == 19 {
            panic!("dedup queue did not drain after 20 rounds");
        }
    }

    // --- post-heal audit -----------------------------------------------------
    let post = meta.dedup_audit().await.unwrap();
    assert_eq!(post.queued, 0, "queue must be fully drained");
    assert_eq!(
        post.owners_missing, 0,
        "every quoted hash must have a live owner after healing"
    );
    assert!(
        post.refs > 0 && post.registered > 0,
        "dedup must still be effective after healing"
    );
    eprintln!(
        "post-heal audit: registered={} owners_live={} refs={} queued={}",
        post.registered, post.owners_live, post.refs, post.queued
    );

    // Every referenced hash resolves to a document that actually exists.
    let hashes: Vec<String> = all_hashes.iter().cloned().collect();
    let owner_of = meta.dedup_lookup(&hashes).await.unwrap();
    let mut dangling = 0usize;
    for owner in owner_of.values() {
        let id = DocumentId::from_str(owner).unwrap();
        if meta.get_document(id).await.unwrap().is_none() {
            dangling += 1;
        }
    }
    assert_eq!(dangling, 0, "{dangling} hashes still point at deleted docs");
}
