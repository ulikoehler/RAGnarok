//! R0.1 acceptance: `storage_stats`/`collection_stats` feed
//! `ragnarok storage-report` — measured postgres accounting and the
//! qdrant collection shape used for byte estimates.

use chrono::Utc;
use ragnarok_core::{document_id, DocType, Source, SourceConfig};
use ragnarok_store::{MetadataDb, VectorEngine};
use ragnarok_testsupport::{postgres, qdrant};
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

fn record(src: &Source, path: &str, size: u64) -> ragnarok_core::DocumentRecord {
    ragnarok_core::DocumentRecord {
        id: document_id(&src.id, path),
        source_id: src.id.clone(),
        path: path.into(),
        hash: "h".into(),
        doc_type: DocType::Text,
        size,
        modified: Some(Utc::now()),
        indexed_at: Utc::now(),
        chunk_count: 1,
        metadata: HashMap::new(),
    }
}

fn chunk(doc_id: ragnarok_core::DocumentId, text: &str) -> ragnarok_core::Chunk {
    ragnarok_core::Chunk {
        id: ragnarok_core::ChunkId::new(),
        document_id: doc_id,
        chunk_index: 0,
        page: 0,
        bbox: None,
        line_range: None,
        text: text.into(),
        token_count: 7,
        embed_text: None,
    }
}

#[tokio::test]
async fn storage_stats_empty_database_is_zeros() {
    let t = postgres().await.database("storage_stats").await.unwrap();
    let m = MetadataDb::connect(t.url(), 2).await.unwrap();
    let s = m.storage_stats().await.unwrap();
    assert!(s.database_bytes > 0);
    // every migrated table is accounted, sorted by name
    assert!(s.tables.iter().any(|t| t.table == "documents"));
    assert!(s.tables.iter().any(|t| t.table == "chunks"));
    assert!(s.tables.windows(2).all(|w| w[0].table < w[1].table));
    assert_eq!(s.documents, 0);
    assert_eq!(s.chunks, 0);
    assert_eq!(s.source_bytes, 0);
    assert_eq!(s.text_bytes, 0);
    assert_eq!(s.avg_chunk_tokens, 0.0);
    drop(m);
    t.close().await.unwrap();
}

#[tokio::test]
async fn storage_stats_measures_seeded_corpus() {
    let t = postgres().await.database("storage_stats").await.unwrap();
    let m = MetadataDb::connect(t.url(), 2).await.unwrap();
    let src = source();
    m.upsert_source(&src).await.unwrap();
    let rec = record(&src, "/a.txt", 1000);
    m.upsert_document(&rec).await.unwrap();
    m.replace_chunks(rec.id, &[chunk(rec.id, "hello storage world")])
        .await
        .unwrap();

    let s = m.storage_stats().await.unwrap();
    assert_eq!(s.documents, 1);
    assert_eq!(s.chunks, 1);
    assert_eq!(s.source_bytes, 1000);
    assert_eq!(s.text_bytes, "hello storage world".len() as i64);
    assert_eq!(s.avg_chunk_tokens, 7.0);
    let chunks_t = s.tables.iter().find(|t| t.table == "chunks").unwrap();
    assert!(chunks_t.total_bytes > 0);
    assert!(chunks_t.heap_bytes <= chunks_t.total_bytes);
    assert!(chunks_t.index_bytes <= chunks_t.total_bytes);
    drop(m);
    t.close().await.unwrap();
}

#[tokio::test]
async fn collection_stats_reports_shape_and_counts() {
    let q = qdrant().await;
    let col = q.reserve("storage_stats");

    // absent collection → None (inspect never creates it)
    let engine = VectorEngine::inspect(q.grpc_url(), col.name())
        .await
        .unwrap();
    assert!(engine.collection_stats().await.unwrap().is_none());

    // create + one point → counts and vector shape visible
    let engine = VectorEngine::open(
        q.grpc_url(),
        col.name(),
        8,
        &Default::default(),
        &Default::default(),
    )
    .await
    .unwrap();
    let triple = ragnarok_core::EmbeddingOutput {
        dense: vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        tokens: None,
    };
    engine
        .upsert(ragnarok_core::ChunkId::new(), "doc1", &triple)
        .await
        .unwrap();
    let stats = engine.collection_stats().await.unwrap().unwrap();
    assert_eq!(stats.points_count, 1);
    assert_eq!(stats.vector_dim, Some(8));
    assert!(stats.quantized);
    assert!(stats.segments_count >= 1);
}
