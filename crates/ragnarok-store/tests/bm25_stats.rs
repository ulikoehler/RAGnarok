//! R1.2 acceptance tests: BM25 corpus statistics (`bm25_terms` /
//! `bm25_corpus`) maintained transactionally by `replace_chunks` /
//! `delete_document`, the `bm25_stats` snapshot, and the
//! `bm25_ensure_stats` backfill for pre-R1.2 databases.

use chrono::Utc;
use ragnarok_core::{document_id, Chunk, ChunkId, DocType, Source, SourceConfig};
use ragnarok_store::MetadataDb;
use ragnarok_testsupport::postgres;
use std::collections::HashMap;
use std::path::PathBuf;

fn source() -> Source {
    Source::new(
        "docs",
        SourceConfig::FileSystem {
            path: PathBuf::from("/tmp/docs"),
            recursive: true,
            include: vec![],
            exclude: vec![],
            watch: true,
        },
    )
}

fn record(src: &Source, path: &str) -> ragnarok_core::DocumentRecord {
    ragnarok_core::DocumentRecord {
        id: document_id(&src.id, path),
        source_id: src.id.clone(),
        path: path.into(),
        hash: "h".into(),
        doc_type: DocType::Text,
        size: 10,
        modified: None,
        indexed_at: Utc::now(),
        chunk_count: 1,
        metadata: HashMap::new(),
    }
}

fn chunk(doc_id: ragnarok_core::DocumentId, idx: u32, text: &str) -> Chunk {
    Chunk {
        id: ChunkId::new(),
        document_id: doc_id,
        chunk_index: idx,
        page: 0,
        bbox: None,
        line_range: None,
        text: text.into(),
        token_count: 1,
        embed_text: None,
    }
}

async fn db() -> (ragnarok_testsupport::PgTestDb, MetadataDb) {
    let t = postgres().await.database("bm25stats").await.unwrap();
    let m = MetadataDb::connect(t.url(), 4).await.unwrap();
    (t, m)
}

/// Raw corpus row for assertions.
async fn corpus(t: &ragnarok_testsupport::PgTestDb) -> (i64, i64) {
    let c = t.connect().await.unwrap();
    let r = c
        .query_one(
            "SELECT chunk_count, total_len FROM bm25_corpus WHERE id=1",
            &[],
        )
        .await
        .unwrap();
    (r.get(0), r.get(1))
}

#[tokio::test]
async fn insert_delete_returns_corpus_to_zero() {
    let (t, m) = db().await;
    let src = source();
    let rec = record(&src, "/a.txt");
    m.upsert_document(&rec).await.unwrap();
    m.replace_chunks(
        rec.id,
        &[
            chunk(rec.id, 0, "die katze schläft"),
            chunk(rec.id, 1, "katze und hund spielen"),
        ],
    )
    .await
    .unwrap();

    // katze in 2 chunks → df 2; hund in 1 → df 1
    let stats = m
        .bm25_stats(&["katze".into(), "hund".into(), "absent".into()])
        .await
        .unwrap();
    assert_eq!(stats.chunk_count, 2);
    assert_eq!(stats.df["katze"], 2);
    assert_eq!(stats.df["hund"], 1);
    assert!(!stats.df.contains_key("absent"));
    let (n, len) = corpus(&t).await;
    assert_eq!((n, len), (2, stats.total_len as i64));

    m.delete_document(rec.id).await.unwrap();
    let (n, len) = corpus(&t).await;
    assert_eq!((n, len), (0, 0), "corpus must return to zero after delete");
    let stats = m.bm25_stats(&["katze".into()]).await.unwrap();
    assert_eq!(stats.df.get("katze").copied().unwrap_or(0), 0);
}

#[tokio::test]
async fn identical_reindex_is_net_zero() {
    let (t, m) = db().await;
    let src = source();
    let rec = record(&src, "/a.txt");
    m.upsert_document(&rec).await.unwrap();
    let chunks = vec![
        chunk(rec.id, 0, "alpha beta gamma"),
        chunk(rec.id, 1, "beta delta epsilon"),
    ];
    m.replace_chunks(rec.id, &chunks).await.unwrap();
    let before = corpus(&t).await;
    let stats_before = m
        .bm25_stats(&["alpha".into(), "beta".into()])
        .await
        .unwrap();

    // identical content, new chunk row ids — stats must be byte-identical
    let chunks2 = vec![
        chunk(rec.id, 0, "alpha beta gamma"),
        chunk(rec.id, 1, "beta delta epsilon"),
    ];
    m.replace_chunks(rec.id, &chunks2).await.unwrap();
    assert_eq!(corpus(&t).await, before);
    let stats_after = m
        .bm25_stats(&["alpha".into(), "beta".into()])
        .await
        .unwrap();
    assert_eq!(stats_before.df, stats_after.df);
    assert_eq!(stats_before.total_len, stats_after.total_len);
}

#[tokio::test]
async fn changed_reindex_updates_stats() {
    let (t, m) = db().await;
    let src = source();
    let rec = record(&src, "/a.txt");
    m.upsert_document(&rec).await.unwrap();
    m.replace_chunks(rec.id, &[chunk(rec.id, 0, "alpha beta")])
        .await
        .unwrap();
    m.replace_chunks(rec.id, &[chunk(rec.id, 0, "alpha gamma")])
        .await
        .unwrap();
    // beta df back to 0, gamma df 1, alpha still 1
    let stats = m
        .bm25_stats(&["alpha".into(), "beta".into(), "gamma".into()])
        .await
        .unwrap();
    assert_eq!(stats.df["alpha"], 1);
    assert_eq!(stats.df.get("beta").copied().unwrap_or(0), 0);
    assert_eq!(stats.df["gamma"], 1);
    let (n, _) = corpus(&t).await;
    assert_eq!(n, 1);
}

#[tokio::test]
async fn concurrent_writers_lose_no_increments() {
    let (t, m1) = db().await;
    // second pool on the same database — real concurrent writers
    let m2 = MetadataDb::connect(t.url(), 4).await.unwrap();
    let src = source();
    let handles: Vec<_> = [m1, m2]
        .into_iter()
        .enumerate()
        .map(|(i, m)| {
            let src = src.clone();
            tokio::spawn(async move {
                for d in 0..10 {
                    let path = format!("/w{i}-{d}.txt");
                    let rec = record(&src, &path);
                    m.upsert_document(&rec).await.unwrap();
                    // shared term "common" in every doc → df must reach 20
                    m.replace_chunks(rec.id, &[chunk(rec.id, 0, "common term here")])
                        .await
                        .unwrap();
                }
            })
        })
        .collect();
    let m1 = MetadataDb::connect(t.url(), 4).await.unwrap();
    for h in handles {
        h.await.unwrap();
    }
    let stats = m1.bm25_stats(&["common".into()]).await.unwrap();
    assert_eq!(stats.df["common"], 20, "concurrent df increments lost");
    assert_eq!(stats.chunk_count, 20);
    let (n, _) = corpus(&t).await;
    assert_eq!(n, 20);
}

#[tokio::test]
async fn ensure_stats_backfills_pre_migration_database() {
    let (t, m) = db().await;
    let src = source();
    let rec = record(&src, "/old.txt");
    m.upsert_document(&rec).await.unwrap();
    m.replace_chunks(rec.id, &[chunk(rec.id, 0, "legacy alpha beta")])
        .await
        .unwrap();

    // simulate a pre-R1.2 database: wipe the stats tables as migration
    // 0002 would leave them, then verify the backfill rebuilds exactly
    let c = t.connect().await.unwrap();
    c.batch_execute(
        "DELETE FROM bm25_terms; UPDATE bm25_corpus SET chunk_count=0, total_len=0 WHERE id=1",
    )
    .await
    .unwrap();
    drop(c);

    m.bm25_ensure_stats().await.unwrap();
    let stats = m
        .bm25_stats(&["legacy".into(), "alpha".into()])
        .await
        .unwrap();
    assert_eq!(stats.chunk_count, 1);
    assert_eq!(stats.df["legacy"], 1);
    assert_eq!(stats.df["alpha"], 1);
    assert_eq!(stats.total_len, 3); // legacy alpha beta

    // second call is a no-op on a consistent database
    m.bm25_ensure_stats().await.unwrap();
    assert_eq!(corpus(&t).await.0, 1);
}

#[tokio::test]
async fn df_counts_chunks_not_occurrences() {
    let (_t, m) = db().await;
    let src = source();
    let rec = record(&src, "/a.txt");
    m.upsert_document(&rec).await.unwrap();
    // "repeat" appears 5× in ONE chunk → df contribution is 1, not 5
    m.replace_chunks(
        rec.id,
        &[chunk(rec.id, 0, "repeat repeat repeat repeat repeat")],
    )
    .await
    .unwrap();
    let stats = m.bm25_stats(&["repeat".into()]).await.unwrap();
    assert_eq!(stats.df["repeat"], 1);
    // but total_len counts every token occurrence
    assert_eq!(stats.total_len, 5);
}
