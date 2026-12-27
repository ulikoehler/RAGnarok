//! S3/S4 acceptance tests: the async postgres `MetadataDb` port must be
//! covering every metadata domain —
//! documents/chunks, sources, IMAP state, blobs, users/sessions/api
//! keys, filters/grants/scope rows, saved searches, audit, runtime and
//! chat tables. All against the S1 spawnable postgres harness.

use chrono::Utc;
use ragnarok_core::{document_id, BoundingBox, Chunk, ChunkId, DocType, Source, SourceConfig};
use ragnarok_store::metadata::{ChatSettingsRow, ChatToolCallInsert, DocumentListFilter};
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
        hash: "abc123".into(),
        doc_type: DocType::Pdf,
        size: 1234,
        modified: Some(Utc::now()),
        indexed_at: Utc::now(),
        chunk_count: 2,
        metadata: HashMap::from([("k".into(), "v".into())]),
    }
}

/// #75: `replace_chunks_dedup`/`replace_chunks_colbert` now take the
/// document record (upserted inside the chunk transaction). The dedup
/// tests register documents via `dedup_docs` first, so reading the row
/// back yields exactly what the upsert would write.
async fn rec_of(m: &MetadataDb, id: ragnarok_core::DocumentId) -> ragnarok_core::DocumentRecord {
    m.get_document(id).await.unwrap().unwrap()
}

fn chunk(doc_id: ragnarok_core::DocumentId, idx: u32) -> Chunk {
    Chunk {
        id: ChunkId::new(),
        document_id: doc_id,
        chunk_index: idx,
        page: 1,
        bbox: Some(BoundingBox::new(0.1, 0.2, 0.3, 0.4)),
        line_range: Some((idx * 10, idx * 10 + 9)),
        text: format!("chunk {idx} text"),
        token_count: 42,
        embed_text: None,
    }
}

async fn db() -> (ragnarok_testsupport::PgTestDb, MetadataDb) {
    let t = postgres().await.database("pgmeta").await.unwrap();
    let m = MetadataDb::connect(t.url(), 4).await.unwrap();
    (t, m)
}

#[tokio::test]
async fn documents_and_chunks_roundtrip() {
    let (t, m) = db().await;
    let s = source();
    m.upsert_source(&s).await.unwrap();
    let rec = record(&s, "/tmp/docs/a.pdf");
    m.upsert_document(&rec).await.unwrap();

    // upsert is idempotent (ON CONFLICT path)
    m.upsert_document(&rec).await.unwrap();

    let got = m.get_document(rec.id).await.unwrap().unwrap();
    assert_eq!(got.path, "/tmp/docs/a.pdf");
    assert_eq!(got.doc_type, DocType::Pdf);
    assert_eq!(got.hash, "abc123");
    assert_eq!(got.metadata.get("k").map(String::as_str), Some("v"));

    assert!(m
        .get_document_by_path(&s.id, "/tmp/docs/a.pdf")
        .await
        .unwrap()
        .is_some());
    assert!(m.find_by_hash(&s.id, "abc123").await.unwrap().is_some());
    assert!(m.find_by_hash(&s.id, "nope").await.unwrap().is_none());

    assert_eq!(m.list_documents(Some(&s.id)).await.unwrap().len(), 1);
    assert_eq!(m.list_documents(None).await.unwrap().len(), 1);
    assert_eq!(m.doc_count().await.unwrap(), 1);

    // filtered listing
    let all = m
        .list_documents_filtered(&DocumentListFilter {
            sort: "path",
            ..Default::default()
        })
        .await
        .unwrap();
    assert_eq!(all.len(), 1);
    let by_src = m
        .list_documents_filtered(&DocumentListFilter {
            source_id: Some(&s.id),
            ..Default::default()
        })
        .await
        .unwrap();
    assert_eq!(by_src.len(), 1);
    let by_q = m
        .list_documents_filtered(&DocumentListFilter {
            query: Some("A.PDF"), // case-insensitive substring
            ..Default::default()
        })
        .await
        .unwrap();
    assert_eq!(by_q.len(), 1);
    let none = m
        .list_documents_filtered(&DocumentListFilter {
            query: Some("zzz"),
            ..Default::default()
        })
        .await
        .unwrap();
    assert!(none.is_empty());

    // chunks
    let chunks = vec![chunk(rec.id, 0), chunk(rec.id, 1)];
    m.replace_chunks(rec.id, &chunks).await.unwrap();
    // replace is delete+insert: second call must not duplicate
    m.replace_chunks(rec.id, &chunks[..1]).await.unwrap();
    assert_eq!(m.chunk_count().await.unwrap(), 1);

    let got_chunks = m.chunks_for_document(rec.id).await.unwrap();
    assert_eq!(got_chunks.len(), 1);
    assert_eq!(got_chunks[0].text, "chunk 0 text");
    assert_eq!(got_chunks[0].token_count, 42);
    assert!(got_chunks[0].bbox.is_some());
    assert_eq!(got_chunks[0].line_range, Some((0, 9)));

    let (c, d) = m
        .get_chunk_with_doc(got_chunks[0].id)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(c.id, got_chunks[0].id);
    assert_eq!(d.id, rec.id);
    assert_eq!(d.path, "/tmp/docs/a.pdf");

    // doc_ids_for_chunks for scope enrichment
    let ids = m.doc_ids_for_chunks(&[got_chunks[0].id]).await.unwrap();
    assert_eq!(ids.len(), 1);

    // delete cascades chunks and reports their ids
    let removed = m.delete_document(rec.id).await.unwrap();
    assert_eq!(removed.len(), 1);
    assert!(m.get_document(rec.id).await.unwrap().is_none());
    assert!(m.chunks_for_document(rec.id).await.unwrap().is_empty());
    assert_eq!(m.doc_count().await.unwrap(), 0);

    m.delete_source(&s.id).await.unwrap();
    assert!(m.list_sources().await.unwrap().is_empty());
    drop(m);
    t.close().await.unwrap();
}

#[tokio::test]
async fn imap_state_and_blobs() {
    let (t, m) = db().await;
    let src = source();
    m.upsert_source(&src).await.unwrap();

    assert!(m.imap_get(&src.id, "INBOX").await.unwrap().is_none());
    m.imap_update(&src.id, "INBOX", 777, 41).await.unwrap();
    assert_eq!(m.imap_get(&src.id, "INBOX").await.unwrap(), Some((777, 41)));
    // upsert updates, keyed source_id:mailbox
    m.imap_update(&src.id, "INBOX", 777, 42).await.unwrap();
    assert_eq!(m.imap_get(&src.id, "INBOX").await.unwrap(), Some((777, 42)));
    // different mailbox = different cursor
    assert!(m.imap_get(&src.id, "Sent").await.unwrap().is_none());

    let rec = record(&src, "imap://INBOX/1");
    m.upsert_document(&rec).await.unwrap();
    assert!(m.get_blob(rec.id).await.unwrap().is_none());
    m.put_blob(rec.id, b"raw message bytes").await.unwrap();
    assert_eq!(
        m.get_blob(rec.id).await.unwrap().as_deref(),
        Some(&b"raw message bytes"[..])
    );
    drop(m);
    t.close().await.unwrap();
}

#[tokio::test]
async fn users_sessions_and_api_keys() {
    let (t, m) = db().await;
    assert_eq!(m.user_count().await.unwrap(), 0);

    m.create_user("u1", "alice", "hash-alice", "admin")
        .await
        .unwrap();
    m.create_user("u2", "bob", "hash-bob", "user")
        .await
        .unwrap();
    assert_eq!(m.user_count().await.unwrap(), 2);

    let (u, hash) = m.user_by_username("alice").await.unwrap().unwrap();
    assert_eq!(u.username, "alice");
    assert_eq!(u.role, "admin");
    assert_eq!(hash, "hash-alice");
    assert!(m.user_by_username("nobody").await.unwrap().is_none());

    assert!(m.user_by_id("u1").await.unwrap().is_some());
    assert_eq!(m.list_users().await.unwrap().len(), 2);

    m.update_user("u2", Some("admin"), None, None)
        .await
        .unwrap();
    assert_eq!(m.user_by_id("u2").await.unwrap().unwrap().role, "admin");
    m.update_user("u2", None, Some(true), None).await.unwrap();
    assert!(m.user_by_id("u2").await.unwrap().unwrap().disabled);
    m.update_user("u2", None, Some(false), None).await.unwrap();

    // sessions
    m.create_session("tok1", "u1", 3600).await.unwrap();
    let su = m.session_user("tok1").await.unwrap().unwrap();
    assert_eq!(su.username, "alice");
    assert!(m.session_user("bogus").await.unwrap().is_none());
    m.delete_session("tok1").await.unwrap();
    assert!(m.session_user("tok1").await.unwrap().is_none());
    m.purge_expired_sessions().await.unwrap();

    // api keys: only the hash is stored/queried
    m.create_api_key(
        "k1",
        "svc",
        "keyhash1",
        "ragk_ab12",
        "u1",
        Some("{\"path\":\"a/**\"}"),
    )
    .await
    .unwrap();
    let (ku, kscope) = m.api_key_user("keyhash1").await.unwrap().unwrap();
    assert_eq!(ku.username, "alice");
    assert!(kscope.unwrap().contains("a/**"));
    assert!(m.api_key_user("deadbeef").await.unwrap().is_none());

    let keys = m.list_api_keys().await.unwrap();
    assert_eq!(keys.len(), 1);
    assert_eq!(keys[0].prefix, "ragk_ab12");
    assert_eq!(keys[0].username, "alice");

    // disabled bound user kills the key
    m.update_user("u1", None, Some(true), None).await.unwrap();
    assert!(m.api_key_user("keyhash1").await.unwrap().is_none());
    m.update_user("u1", None, Some(false), None).await.unwrap();
    assert!(m.api_key_user("keyhash1").await.unwrap().is_some());

    assert!(m.delete_api_key("k1").await.unwrap());
    assert!(!m.delete_api_key("k1").await.unwrap());
    assert!(m.api_key_user("keyhash1").await.unwrap().is_none());

    m.delete_user("u2").await.unwrap();
    assert_eq!(m.list_users().await.unwrap().len(), 1);
    drop(m);
    t.close().await.unwrap();
}

#[tokio::test]
async fn filters_grants_and_scope_rows() {
    let (t, m) = db().await;
    m.create_user("u1", "alice", "h", "user").await.unwrap();
    m.create_user("u2", "bob", "h", "user").await.unwrap();

    m.create_filter("f1", "mine", Some("u1"), "{\"include\":[]}")
        .await
        .unwrap();
    m.create_filter("g1", "global", None, "{\"include\":[]}")
        .await
        .unwrap();
    m.create_filter("f2", "other", Some("u2"), "{}")
        .await
        .unwrap();

    let mine = m.filters_for_user(Some("u1")).await.unwrap();
    assert_eq!(mine.len(), 2); // own + global
    assert!(mine.iter().any(|f| f.id == "f1"));
    assert!(mine.iter().any(|f| f.id == "g1"));
    // uid=None is the admin listing: every filter, owned or global
    assert_eq!(m.filters_for_user(None).await.unwrap().len(), 3);

    assert!(m.get_filter("f1").await.unwrap().is_some());
    m.update_filter("f1", "renamed", "{\"v\":2}").await.unwrap();
    assert_eq!(m.get_filter("f1").await.unwrap().unwrap().name, "renamed");

    // grants
    assert!(m.grants_for_user("u1").await.unwrap().is_empty());
    m.set_grants(
        "u1",
        &[("f1".into(), "allow".into()), ("g1".into(), "deny".into())],
    )
    .await
    .unwrap();
    let grants = m.grants_for_user("u1").await.unwrap();
    assert_eq!(grants.len(), 2);
    // replace semantics
    m.set_grants("u1", &[("f1".into(), "deny".into())])
        .await
        .unwrap();
    assert_eq!(m.grants_for_user("u1").await.unwrap().len(), 1);

    // filters_by_ids preserves request order subset
    let by_ids = m
        .filters_by_ids(&["f1".into(), "missing".into()])
        .await
        .unwrap();
    assert_eq!(by_ids.len(), 1);

    // scope rows exist for doc enrichment (empty corpus → empty vec)
    assert!(m.doc_scope_rows().await.unwrap().is_empty());

    m.delete_filter("f1").await.unwrap();
    assert!(m.get_filter("f1").await.unwrap().is_none());
    drop(m);
    t.close().await.unwrap();
}

#[tokio::test]
async fn saved_searches_and_audit() {
    let (t, m) = db().await;
    m.create_user("u1", "alice", "h", "user").await.unwrap();

    let req = serde_json::json!({"query": "hello", "limit": 10});
    m.save_search("s1", "u1", "my search", &req).await.unwrap();
    // upsert on (owner,name) keeps created_at, replaces json
    m.save_search(
        "s2",
        "u1",
        "my search",
        &serde_json::json!({"query": "bye"}),
    )
    .await
    .unwrap();

    let list = m.list_saved_searches("u1").await.unwrap();
    assert_eq!(list.len(), 1);
    assert!(list[0].request_json.contains("bye"));

    let got = m
        .get_saved_search(&list[0].id, "u1")
        .await
        .unwrap()
        .unwrap();
    assert_eq!(got.name, "my search");
    // owner-scoped: another user cannot see it
    assert!(m.get_saved_search(&got.id, "u2").await.unwrap().is_none());
    assert!(!m.delete_saved_search(&got.id, "u2").await.unwrap());
    assert!(m.delete_saved_search(&got.id, "u1").await.unwrap());
    assert!(m.list_saved_searches("u1").await.unwrap().is_empty());

    // audit: fire-and-forget but durable
    m.audit(
        "alice",
        "user",
        "login",
        Some("session"),
        Some("{\"ip\":\"1\"}"),
    )
    .await;
    m.audit("admin", "doc", "delete", Some("doc-1"), None).await;
    let rows = m.audit_list(None, None, 10, 0).await.unwrap();
    assert_eq!(rows.0.len(), 2);
    // newest first
    assert_eq!(rows.0[0]["action"].as_str().unwrap(), "delete");
    let filtered = m.audit_list(Some("login"), None, 10, 0).await.unwrap();
    assert_eq!(filtered.0.len(), 1);
    drop(m);
    t.close().await.unwrap();
}

#[tokio::test]
async fn runtime_settings_and_chat_config() {
    let (t, m) = db().await;
    assert!(m.get_setting("nope").await.unwrap().is_none());
    m.set_setting("remote_embed_key", "sk-test").await.unwrap();
    assert_eq!(
        m.get_setting("remote_embed_key").await.unwrap().as_deref(),
        Some("sk-test")
    );
    m.set_setting("remote_embed_key", "sk-test2").await.unwrap();
    assert_eq!(
        m.get_setting("remote_embed_key").await.unwrap().as_deref(),
        Some("sk-test2")
    );

    // chat_settings id=1 upsert
    let s = ChatSettingsRow {
        base_url: "https://api.example.com/v1".into(),
        api_key: "sk-abc".into(),
        model: "gpt-4o".into(),
        reasoning_effort: "high".into(),
        max_steps: 12,
        context_tokens: 8000,
        chat_max_tokens: 4000,
        provider_max_tokens: 16000,
    };
    m.chat_put_settings(&s).await.unwrap();
    let got = m.chat_settings().await.unwrap();
    assert_eq!(got.base_url, "https://api.example.com/v1");
    assert_eq!(got.api_key, "sk-abc");
    assert_eq!(got.max_steps, 12);
    assert_eq!(got.provider_max_tokens, 16000);
    drop(m);
    t.close().await.unwrap();
}

#[tokio::test]
async fn chat_threads_messages_and_tool_calls() {
    let (t, m) = db().await;
    m.create_user("u1", "alice", "h", "user").await.unwrap();

    m.chat_create_thread("th1", "first", "u1").await.unwrap();
    assert!(m.chat_thread_exists("th1").await.unwrap());
    assert!(!m.chat_thread_exists("nope").await.unwrap());
    assert_eq!(
        m.chat_thread_user("th1").await.unwrap().as_deref(),
        Some("u1")
    );

    // messages get sequential seq
    let s1 = m
        .chat_add_message("th1", "m1", "user", "hello", "[]", "", "")
        .await
        .unwrap();
    let s2 = m
        .chat_add_message(
            "th1",
            "m2",
            "assistant",
            "hi there",
            "[]",
            "thoughts",
            "gpt-4o",
        )
        .await
        .unwrap();
    assert_eq!((s1, s2), (1, 2));

    let msgs = m.chat_messages("th1").await.unwrap();
    assert_eq!(msgs.len(), 2);
    assert_eq!(msgs[0].2, "user");
    assert_eq!(msgs[1].3, "hi there");
    assert_eq!(msgs[1].6, "gpt-4o"); // model

    // history limit returns the tail in asc order
    for i in 0..5 {
        m.chat_add_message("th1", &format!("mx{i}"), "user", "x", "[]", "", "")
            .await
            .unwrap();
    }
    let hist = m.chat_history("th1", 3).await.unwrap();
    assert_eq!(hist.len(), 3);
    assert_eq!(hist[0].1, 5); // seqs 5,6,7

    // tool call row against message m2
    m.chat_add_tool_call(&ChatToolCallInsert {
        message_id: "m2",
        seq: 0,
        name: "search",
        arguments: Some("{\"q\":\"x\"}".into()),
        result: Some("{\"hits\":[]}".into()),
        status: "ok",
        duration_ms: Some(12),
        pos: Some(0),
        ref_json: None,
    })
    .await
    .unwrap();
    let calls = m.chat_tool_calls("th1").await.unwrap();
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].1, "search");
    assert_eq!(calls[0].4, Some(12)); // duration_ms

    // thread list: title + flags + message count
    let list = m.chat_threads("", Some("u1")).await.unwrap();
    assert_eq!(list.len(), 1);
    assert_eq!(list[0].0, "th1");
    assert_eq!(list[0].1, "first");
    assert_eq!(list[0].6, 7); // message_count
    let searched = m.chat_threads("first", None).await.unwrap();
    assert_eq!(searched.len(), 1);

    // run-claim lifecycle
    assert!(m.chat_claim_run("th1", "first", 900).await.unwrap());
    // second claim while running fails
    assert!(!m.chat_claim_run("th1", "first", 900).await.unwrap());
    let (running, pending) = m.chat_thread_flags("th1").await.unwrap();
    assert!(running);
    assert!(!pending);

    m.chat_checkpoint("th1", "{\"ctx\":1}", "{\"live\":2}")
        .await;
    let (running, pending) = m.chat_thread_flags("th1").await.unwrap();
    assert!(running);
    assert!(pending);

    // cancel flag + steer queue + poll
    assert!(m.chat_set_cancel("th1").await.unwrap());
    assert!(m.chat_is_cancel("th1").await);
    assert!(m.chat_append_steer("th1", "actually stop").await.unwrap());
    let (cancel, steer) = m.chat_poll_control("th1").await;
    assert!(cancel);
    assert_eq!(steer, vec!["actually stop".to_string()]);

    m.chat_park_run("th1", "{\"ctx\":1}", "{\"live\":2}").await;
    let (running, pending) = m.chat_thread_flags("th1").await.unwrap();
    assert!(!running);
    assert!(pending);

    // continue resumes parked context and returns pending_state
    let resumed = m.chat_claim_continue("th1", 900).await.unwrap();
    assert_eq!(resumed.as_deref(), Some("{\"ctx\":1}"));

    m.chat_finish_run("th1", "[]").await.unwrap();
    let (running, pending) = m.chat_thread_flags("th1").await.unwrap();
    assert!(!running);
    assert!(!pending);

    m.chat_delete_thread("th1").await.unwrap();
    assert!(!m.chat_thread_exists("th1").await.unwrap());
    drop(m);
    t.close().await.unwrap();
}

/// S3 acceptance: concurrent writers — many tasks upserting different
/// documents at once must all succeed. This is the point of the
/// postgres migration: no mutex serializes store writes anymore.
#[tokio::test]
async fn concurrent_document_writers() {
    let (_t, m) = db().await;
    let s = source();
    m.upsert_source(&s).await.unwrap();
    let m = std::sync::Arc::new(m);

    let barrier = std::sync::Arc::new(tokio::sync::Barrier::new(9));
    let mut handles = Vec::new();
    for i in 0..8 {
        let (m, s, barrier) = (m.clone(), s.clone(), barrier.clone());
        handles.push(tokio::spawn(async move {
            barrier.wait().await;
            // distinct paths → distinct document ids; upsert twice to
            // also exercise ON CONFLICT under concurrency
            let rec = record(&s, &format!("/conc/doc-{i}.txt"));
            m.upsert_document(&rec).await.unwrap();
            m.upsert_document(&rec).await.unwrap();
        }));
    }
    barrier.wait().await;
    for h in handles {
        h.await.unwrap();
    }
    assert_eq!(m.doc_count().await.unwrap(), 8);
}

/// S4 acceptance: `chat_claim_run` is a single-statement atomic guard —
/// N simultaneous claimants on the same thread produce exactly one
/// winner. Barrier-synchronized so the race is real, not sequential.
#[tokio::test]
async fn chat_claim_run_single_winner() {
    let (_t, m) = db().await;
    m.chat_create_thread("th1", "race", "u1").await.unwrap();
    let m = std::sync::Arc::new(m);

    const N: usize = 8;
    let barrier = std::sync::Arc::new(tokio::sync::Barrier::new(N + 1));
    let mut handles = Vec::new();
    for _ in 0..N {
        let (m, barrier) = (m.clone(), barrier.clone());
        handles.push(tokio::spawn(async move {
            barrier.wait().await;
            m.chat_claim_run("th1", "race", 900).await.unwrap()
        }));
    }
    barrier.wait().await;
    let mut wins = 0;
    for h in handles {
        if h.await.unwrap() {
            wins += 1;
        }
    }
    assert_eq!(wins, 1, "exactly one claimant may win the run claim");
}

/// R3.3 acceptance (issue #30): barrier-synchronized concurrent
/// `claim_dedup` writers on the same hash — exactly one wins
/// ownership; every loser gets the hash back in `skipped` (dedup,
/// no double-embed). Docs are real `documents` rows so the dead-owner
/// steal can't misfire.
#[tokio::test]
async fn dedup_claim_race_single_owner() {
    let (_t, m) = db().await;
    let src = source();
    let hash = "aa".repeat(32);
    let ids: Vec<String> = dedup_docs(
        &m,
        &src,
        &["/d0", "/d1", "/d2", "/d3", "/d4", "/d5", "/d6", "/d7"],
    )
    .await
    .iter()
    .map(|d| d.to_string())
    .collect();
    let m = std::sync::Arc::new(m);
    let hashes = vec![hash.clone()];
    let scheme = "dedup_v1".to_string();

    const N: usize = 8;
    let barrier = std::sync::Arc::new(tokio::sync::Barrier::new(N + 1));
    let mut handles = Vec::new();
    for id in &ids {
        let (m, barrier, hashes, scheme, id) = (
            m.clone(),
            barrier.clone(),
            hashes.clone(),
            scheme.clone(),
            id.clone(),
        );
        handles.push(tokio::spawn(async move {
            barrier.wait().await;
            m.claim_dedup(&id, &hashes, &scheme).await.unwrap()
        }));
    }
    barrier.wait().await;
    let mut winners = 0;
    let mut losers = 0;
    for h in handles {
        let skipped = h.await.unwrap();
        if skipped.is_empty() {
            winners += 1;
        } else {
            assert!(skipped.contains(&hash));
            losers += 1;
        }
    }
    assert_eq!(winners, 1, "exactly one writer may own the hash");
    assert_eq!(losers, N - 1);

    // registry state: one owner row
    let owners = m.dedup_lookup(&[hash]).await.unwrap();
    assert_eq!(owners.len(), 1);
    assert!(ids.contains(owners.values().next().unwrap()));
}

/// R3.4 helpers: register source+documents so registry liveness
/// checks (JOIN documents) see them.
async fn dedup_docs(
    m: &MetadataDb,
    src: &Source,
    paths: &[&str],
) -> Vec<ragnarok_core::DocumentId> {
    m.upsert_source(src).await.unwrap();
    let mut ids = Vec::new();
    for p in paths {
        let rec = record(src, p);
        ids.push(rec.id);
        m.upsert_document(&rec).await.unwrap();
    }
    ids
}

/// Seed: `owner` claims `hash`; `carrier` skips it (ref row).
async fn seed_owner_carrier(
    m: &MetadataDb,
    src: &Source,
    hash: &str,
) -> (ragnarok_core::DocumentId, ragnarok_core::DocumentId) {
    use ragnarok_store::pgmeta::DedupWrite;
    let ids = dedup_docs(m, src, &["/o.eml", "/c.eml"]).await;
    let (owner, carrier) = (ids[0], ids[1]);
    let h = vec![hash.to_string()];
    let scheme = "dedup_v1".to_string();
    assert!(m
        .claim_dedup(&owner.to_string(), &h, &scheme)
        .await
        .unwrap()
        .is_empty());
    assert!(m
        .claim_dedup(&carrier.to_string(), &h, &scheme)
        .await
        .unwrap()
        .contains(hash));
    m.replace_chunks_dedup(
        &rec_of(m, owner).await,
        &[chunk(owner, 0)],
        &[None],
        &DedupWrite {
            claims: h.clone(),
            refs: vec![],
            scheme: scheme.clone(),
        },
    )
    .await
    .unwrap();
    m.replace_chunks_dedup(
        &rec_of(m, carrier).await,
        &[chunk(carrier, 0)],
        &[None],
        &DedupWrite {
            claims: vec![],
            refs: h,
            scheme,
        },
    )
    .await
    .unwrap();
    (owner, carrier)
}

/// Delete owner → carrier enqueued, registry row KEPT (owner stays the
/// dead doc until the carrier's re-ingest steals it), refs survive.
#[tokio::test]
async fn dedup_delete_owner_enqueues_carrier() {
    let (_t, m) = db().await;
    let src = source();
    let hash = "bb".repeat(32);
    let (owner, carrier) = seed_owner_carrier(&m, &src, &hash).await;

    m.delete_document(owner).await.unwrap();

    let pending = m.dedup_queue_pending(10).await.unwrap();
    assert_eq!(pending, vec![carrier.to_string()]);
    // registry row kept — ownership resolves to the dead doc until heal
    let owners = m.dedup_lookup(std::slice::from_ref(&hash)).await.unwrap();
    assert_eq!(owners.get(&hash).unwrap(), &owner.to_string());
    assert_eq!(
        m.dedup_refs_for(&carrier.to_string()).await.unwrap(),
        vec![hash]
    );
}

/// Delete owner with NO carriers → registry row dropped, nothing queued.
#[tokio::test]
async fn dedup_delete_owner_no_carrier_drops_row() {
    let (_t, m) = db().await;
    let src = source();
    let ids = dedup_docs(&m, &src, &["/o.eml", "/c.eml"]).await;
    let (owner, _carrier) = (ids[0], ids[1]);
    let h = vec!["cc".repeat(32)];
    m.claim_dedup(&owner.to_string(), &h, "dedup_v1")
        .await
        .unwrap();
    m.replace_chunks_dedup(
        &rec_of(&m, owner).await,
        &[chunk(owner, 0)],
        &[None],
        &ragnarok_store::pgmeta::DedupWrite {
            claims: h.clone(),
            refs: vec![],
            scheme: "dedup_v1".into(),
        },
    )
    .await
    .unwrap();

    m.delete_document(owner).await.unwrap();
    assert!(m.dedup_queue_pending(10).await.unwrap().is_empty());
    assert!(m.dedup_lookup(&h).await.unwrap().is_empty());
}

/// Orphan rule at claim time: a carrier re-claiming a hash whose owner
/// doc is gone STEALS ownership and is not told to skip — this is what
/// makes forced re-ingest re-embed the content.
#[tokio::test]
async fn dedup_claim_steals_dead_owner() {
    let (_t, m) = db().await;
    let src = source();
    let hash = "dd".repeat(32);
    let (owner, carrier) = seed_owner_carrier(&m, &src, &hash).await;
    m.delete_document(owner).await.unwrap();

    // carrier re-ingests (forced): claim must return EMPTY skipped —
    // dead owner is stolen, carrier becomes owner and embeds
    let h = vec![hash.clone()];
    let skipped = m
        .claim_dedup(&carrier.to_string(), &h, "dedup_v1")
        .await
        .unwrap();
    assert!(skipped.is_empty(), "dead owner must not cause a skip");
    let owners = m.dedup_lookup(&h).await.unwrap();
    assert_eq!(owners.get(&hash).unwrap(), &carrier.to_string());
}

/// Deleting the carrier too → queue row for it is dropped, and the
/// registry row loses its last live carrier → heal drops it.
#[tokio::test]
async fn dedup_delete_all_carriers_cleans_up() {
    let (_t, m) = db().await;
    let src = source();
    let hash = "ee".repeat(32);
    let (owner, carrier) = seed_owner_carrier(&m, &src, &hash).await;
    m.delete_document(owner).await.unwrap();
    assert_eq!(m.dedup_queue_pending(10).await.unwrap().len(), 1);
    m.delete_document(carrier).await.unwrap();
    // carrier's own queue row died with it
    assert!(m.dedup_queue_pending(10).await.unwrap().is_empty());
    // owner row still points at dead owner, but no live refs remain →
    // maintenance pass drops it
    let (enq, dropped, _) = m.dedup_heal().await.unwrap();
    assert_eq!(enq, 0);
    assert_eq!(dropped, 1);
    assert!(m.dedup_lookup(&[hash]).await.unwrap().is_empty());
}

/// Maintenance pass: orphaned owner + live carrier but LOST queue row
/// (crash window) → heal re-enqueues the carrier.
#[tokio::test]
async fn dedup_heal_reenqueues_orphaned_owner() {
    let (_t, m) = db().await;
    let src = source();
    let hash = "ff".repeat(32);
    let (owner, carrier) = seed_owner_carrier(&m, &src, &hash).await;
    m.delete_document(owner).await.unwrap();
    // simulate the crash window: queue row lost before drain
    m.dedup_queue_ack(&carrier.to_string()).await.unwrap();
    assert!(m.dedup_queue_pending(10).await.unwrap().is_empty());

    let (enq, dropped, _) = m.dedup_heal().await.unwrap();
    assert_eq!(enq, 1);
    assert_eq!(dropped, 0);
    assert_eq!(
        m.dedup_queue_pending(10).await.unwrap(),
        vec![carrier.to_string()]
    );
    // audit reflects the repaired state
    let a = m.dedup_audit().await.unwrap();
    assert_eq!(a.owners_missing, 1);
    assert_eq!(a.queued, 1);
}

/// Audit counts on a hand-computed fixture.
#[tokio::test]
async fn dedup_audit_counts() {
    let (_t, m) = db().await;
    let src = source();
    let h1 = "11".repeat(32);
    let h2 = "22".repeat(32);
    let (owner, carrier) = seed_owner_carrier(&m, &src, &h1).await;
    // second hash owned by same doc, no refs
    let hvec = vec![h2.clone()];
    m.claim_dedup(&owner.to_string(), &hvec, "dedup_v1")
        .await
        .unwrap();
    m.replace_chunks_dedup(
        &rec_of(&m, owner).await,
        &[chunk(owner, 1)],
        &[None],
        &ragnarok_store::pgmeta::DedupWrite {
            claims: vec![h1.clone(), h2.clone()],
            refs: vec![],
            scheme: "dedup_v1".into(),
        },
    )
    .await
    .unwrap();

    let a = m.dedup_audit().await.unwrap();
    assert_eq!(a.registered, 2);
    assert_eq!(a.owners_live, 2);
    assert_eq!(a.owners_missing, 0);
    assert_eq!(a.refs, 1);
    assert_eq!(a.queued, 0);
    let _ = carrier;
}

/// R3.4 item 3 — modification semantics: a doc re-ingested with
/// changed content releases ownership of hashes it no longer embeds
/// (replace_chunks_dedup's claim refresh), so the registry never
/// points at content the doc dropped.
#[tokio::test]
async fn dedup_modified_doc_releases_stale_claims() {
    let (_t, m) = db().await;
    let src = source();
    let ids = dedup_docs(&m, &src, &["/m.eml"]).await;
    let doc = ids[0];
    let h1 = "33".repeat(32);
    let h2 = "44".repeat(32);
    let scheme = "dedup_v1".to_string();
    m.claim_dedup(&doc.to_string(), std::slice::from_ref(&h1), &scheme)
        .await
        .unwrap();
    m.replace_chunks_dedup(
        &rec_of(&m, doc).await,
        &[chunk(doc, 0)],
        &[None],
        &ragnarok_store::pgmeta::DedupWrite {
            claims: vec![h1.clone()],
            refs: vec![],
            scheme: scheme.clone(),
        },
    )
    .await
    .unwrap();
    assert_eq!(
        m.dedup_lookup(std::slice::from_ref(&h1))
            .await
            .unwrap()
            .len(),
        1
    );

    // content changed: new claim set replaces the old — h1 released
    m.claim_dedup(&doc.to_string(), std::slice::from_ref(&h2), &scheme)
        .await
        .unwrap();
    m.replace_chunks_dedup(
        &rec_of(&m, doc).await,
        &[chunk(doc, 1)],
        &[None],
        &ragnarok_store::pgmeta::DedupWrite {
            claims: vec![h2.clone()],
            refs: vec![],
            scheme,
        },
    )
    .await
    .unwrap();
    assert!(m
        .dedup_lookup(std::slice::from_ref(&h1))
        .await
        .unwrap()
        .is_empty());
    assert_eq!(
        m.dedup_lookup(std::slice::from_ref(&h2))
            .await
            .unwrap()
            .len(),
        1
    );
}

/// Seed one owner plus `n` carriers all referencing `hash`.
async fn seed_owner_carriers(
    m: &MetadataDb,
    src: &Source,
    hash: &str,
    n: usize,
) -> (ragnarok_core::DocumentId, Vec<ragnarok_core::DocumentId>) {
    use ragnarok_store::pgmeta::DedupWrite;
    let mut paths: Vec<String> = vec!["/o.eml".into()];
    for i in 0..n {
        paths.push(format!("/c{i}.eml"));
    }
    let refs: Vec<&str> = paths.iter().map(String::as_str).collect();
    let ids = dedup_docs(m, src, &refs).await;
    let owner = ids[0];
    let carriers = ids[1..].to_vec();
    let h = vec![hash.to_string()];
    let scheme = "dedup_v1".to_string();
    m.claim_dedup(&owner.to_string(), &h, &scheme)
        .await
        .unwrap();
    m.replace_chunks_dedup(
        &rec_of(m, owner).await,
        &[chunk(owner, 0)],
        &[None],
        &DedupWrite {
            claims: h.clone(),
            refs: vec![],
            scheme: scheme.clone(),
        },
    )
    .await
    .unwrap();
    for c in &carriers {
        let skipped = m.claim_dedup(&c.to_string(), &h, &scheme).await.unwrap();
        assert!(skipped.contains(&h[0]));
        m.replace_chunks_dedup(
            &rec_of(m, *c).await,
            &[chunk(*c, 0)],
            &[None],
            &DedupWrite {
                claims: vec![],
                refs: h.clone(),
                scheme: scheme.clone(),
            },
        )
        .await
        .unwrap();
    }
    (owner, carriers)
}

/// #64: owner MODIFICATION (owner reindexed without the paragraph)
/// propagates exactly like owner deletion — the live carrier is
/// enqueued, the stale ownership row drops, and the carrier's claim
/// re-owns + re-embeds the content.
#[tokio::test]
async fn dedup_owner_modification_enqueues_carrier() {
    let (_t, m) = db().await;
    let src = source();
    let hash = "5a".repeat(32);
    let (owner, carriers) = seed_owner_carriers(&m, &src, &hash, 1).await;
    let carrier = carriers[0];

    // owner's content changed: it no longer claims `hash`
    m.replace_chunks_dedup(
        &rec_of(&m, owner).await,
        &[chunk(owner, 1)],
        &[None],
        &ragnarok_store::pgmeta::DedupWrite {
            claims: vec!["5b".repeat(32)],
            refs: vec![],
            scheme: "dedup_v1".into(),
        },
    )
    .await
    .unwrap();

    assert_eq!(
        m.dedup_queue_pending(10).await.unwrap(),
        vec![carrier.to_string()],
        "live carrier enqueued on owner modification"
    );
    assert!(
        m.dedup_lookup(std::slice::from_ref(&hash))
            .await
            .unwrap()
            .is_empty(),
        "stale ownership row released"
    );
    let a = m.dedup_audit().await.unwrap();
    assert_eq!(a.dangling_refs, 1, "carrier ref is dangling until reindex");

    // carrier re-ingest: no registry row → not skipped, claims ownership
    let h = vec![hash.clone()];
    let skipped = m
        .claim_dedup(&carrier.to_string(), &h, "dedup_v1")
        .await
        .unwrap();
    assert!(skipped.is_empty(), "carrier must re-embed orphaned hash");
    m.replace_chunks_dedup(
        &rec_of(&m, carrier).await,
        &[chunk(carrier, 0)],
        &[None],
        &ragnarok_store::pgmeta::DedupWrite {
            claims: h.clone(),
            refs: vec![],
            scheme: "dedup_v1".into(),
        },
    )
    .await
    .unwrap();
    assert_eq!(
        m.dedup_lookup(&h).await.unwrap().get(&hash).unwrap(),
        &carrier.to_string()
    );
    assert_eq!(m.dedup_audit().await.unwrap().dangling_refs, 0);
}

/// #64: multiple carriers — deterministic single pick (lowest doc id),
/// not all of them; the remaining carriers keep their refs.
#[tokio::test]
async fn dedup_owner_modification_multiple_carriers_deterministic() {
    let (_t, m) = db().await;
    let src = source();
    let hash = "6a".repeat(32);
    let (owner, carriers) = seed_owner_carriers(&m, &src, &hash, 2).await;
    m.replace_chunks_dedup(
        &rec_of(&m, owner).await,
        &[chunk(owner, 1)],
        &[None],
        &ragnarok_store::pgmeta::DedupWrite {
            claims: vec![],
            refs: vec![],
            scheme: "dedup_v1".into(),
        },
    )
    .await
    .unwrap();
    let pending = m.dedup_queue_pending(10).await.unwrap();
    let expected = carriers.iter().map(|c| c.to_string()).min().unwrap();
    assert_eq!(pending, vec![expected.clone()]);
    let a = m.dedup_audit().await.unwrap();
    assert_eq!(a.dangling_refs, 2, "both carrier refs are dangling");
    assert_eq!(a.registered, 0);

    // chosen carrier re-claims → dangling state resolves for both refs
    let h = vec![hash.clone()];
    let chosen = carriers
        .iter()
        .find(|c| c.to_string() == expected)
        .copied()
        .unwrap();
    let skipped = m
        .claim_dedup(&chosen.to_string(), &h, "dedup_v1")
        .await
        .unwrap();
    assert!(skipped.is_empty());
    m.replace_chunks_dedup(
        &rec_of(&m, chosen).await,
        &[chunk(chosen, 0)],
        &[None],
        &ragnarok_store::pgmeta::DedupWrite {
            claims: h,
            refs: vec![],
            scheme: "dedup_v1".into(),
        },
    )
    .await
    .unwrap();
    assert_eq!(m.dedup_audit().await.unwrap().dangling_refs, 0);
}

/// #64: deleted carriers — no live carrier means ownership drops with
/// no queue row and no dangling refs left behind.
#[tokio::test]
async fn dedup_owner_modification_deleted_carrier_cleans_up() {
    let (_t, m) = db().await;
    let src = source();
    let hash = "7a".repeat(32);
    let (owner, carriers) = seed_owner_carriers(&m, &src, &hash, 1).await;
    let carrier = carriers[0];
    m.delete_document(carrier).await.unwrap();

    m.replace_chunks_dedup(
        &rec_of(&m, owner).await,
        &[chunk(owner, 1)],
        &[None],
        &ragnarok_store::pgmeta::DedupWrite {
            claims: vec![],
            refs: vec![],
            scheme: "dedup_v1".into(),
        },
    )
    .await
    .unwrap();
    assert!(m.dedup_queue_pending(10).await.unwrap().is_empty());
    assert!(m.dedup_lookup(&[hash]).await.unwrap().is_empty());
    let a = m.dedup_audit().await.unwrap();
    assert_eq!(a.refs, 0);
    assert_eq!(a.dangling_refs, 0);
}

/// #64: repeated heal passes are idempotent; heal recovers a lost
/// queue row by discovering dangling refs, and cleans refs of deleted
/// carrier docs.
#[tokio::test]
async fn dedup_heal_dangling_refs_idempotent() {
    let (_t, m) = db().await;
    let src = source();
    let hash = "8a".repeat(32);
    let (owner, carriers) = seed_owner_carriers(&m, &src, &hash, 2).await;
    let (c0, c1) = (carriers[0], carriers[1]);
    m.replace_chunks_dedup(
        &rec_of(&m, owner).await,
        &[chunk(owner, 1)],
        &[None],
        &ragnarok_store::pgmeta::DedupWrite {
            claims: vec![],
            refs: vec![],
            scheme: "dedup_v1".into(),
        },
    )
    .await
    .unwrap();
    let expected = carriers.iter().map(|c| c.to_string()).min().unwrap();
    assert_eq!(
        m.dedup_queue_pending(10).await.unwrap(),
        vec![expected.clone()]
    );

    // simulate lost queue row (crash window) → heal re-enqueues from
    // dangling refs alone (no dedup_paragraphs row exists at all)
    m.dedup_queue_ack(&expected).await.unwrap();
    let a = m.dedup_audit().await.unwrap();
    assert_eq!(a.dangling_refs, 2);
    let o = m.dedup_heal_outcome().await.unwrap();
    assert_eq!(o.enqueued, 1);
    assert_eq!(
        m.dedup_queue_pending(10).await.unwrap(),
        vec![expected.clone()]
    );
    // repeated pass: idempotent
    let o2 = m.dedup_heal_outcome().await.unwrap();
    assert_eq!(o2.enqueued, 0);
    assert_eq!(o2.dropped_orphan_rows, 0);
    assert_eq!(
        m.dedup_queue_pending(10).await.unwrap(),
        vec![expected.clone()]
    );

    // a dangling ref whose carrier doc is gone gets cleaned by heal
    let other = if c0.to_string() == expected { c1 } else { c0 };
    m.delete_document(other).await.unwrap();
    let o3 = m.dedup_heal_outcome().await.unwrap();
    assert_eq!(
        o3.dropped_dangling_refs, 0,
        "delete already dropped its ref"
    );
    assert_eq!(m.dedup_audit().await.unwrap().refs, 1);
}

/// #71 helper: backdate a claim row past the dead-owner grace window
/// so heal/steal logic may act on it (tests can't wait 300 s).
async fn backdate_claim(t: &ragnarok_testsupport::PgTestDb, hash: &str) {
    let client = t.connect().await.unwrap();
    client
        .execute(
            "UPDATE dedup_paragraphs SET first_seen_at=0 WHERE hash=$1",
            &[&hash],
        )
        .await
        .unwrap();
}

/// #71: modified-owner ingest failure — the owner document EXISTS (its
/// old indexed version), so the orphan scan can never see rows it
/// claimed for a re-ingest that then died before chunk commit. The
/// unconfirmed-claim scan must drop them and the dangling scan must
/// enqueue the live carrier — in one pass.
#[tokio::test]
async fn dedup_unconfirmed_claims_heal_after_ingest_failure() {
    let (t, m) = db().await;
    let src = source();
    let scheme = "dedup_v1".to_string();
    use ragnarok_store::pgmeta::DedupWrite;

    // owner O indexed v1: claims A, committed → confirmed
    let ids = dedup_docs(&m, &src, &["/o.eml", "/c.eml"]).await;
    let (owner, carrier) = (ids[0], ids[1]);
    let a = "aa".repeat(32);
    let b = "bb".repeat(32);
    m.claim_dedup(&owner.to_string(), &[a.clone()], &scheme)
        .await
        .unwrap();
    m.replace_chunks_dedup(
        &rec_of(&m, owner).await,
        &[chunk(owner, 0)],
        &[None],
        &DedupWrite {
            claims: vec![a.clone()],
            refs: vec![],
            scheme: scheme.clone(),
        },
    )
    .await
    .unwrap();

    // v2 re-ingest starts: claims NEW hash B (unconfirmed), carrier C
    // skips B because O owns it — then O's ingest dies before commit
    m.claim_dedup(&owner.to_string(), &[b.clone()], &scheme)
        .await
        .unwrap();
    let skipped = m
        .claim_dedup(&carrier.to_string(), &[b.clone()], &scheme)
        .await
        .unwrap();
    assert!(skipped.contains(&b), "carrier must skip owned hash");
    m.replace_chunks_dedup(
        &rec_of(&m, carrier).await,
        &[chunk(carrier, 0)],
        &[None],
        &DedupWrite {
            claims: vec![],
            refs: vec![b.clone()],
            scheme: scheme.clone(),
        },
    )
    .await
    .unwrap();
    // (no commit for O — crash/inference failure)

    // within the grace window the row is in-flight — no action
    let o = m.dedup_heal_outcome().await.unwrap();
    assert_eq!(
        o.dropped_unconfirmed_claims, 0,
        "in-flight claims protected"
    );

    // past the grace window the claim is provably dead
    backdate_claim(&t, &b).await;
    let o = m.dedup_heal_outcome().await.unwrap();
    assert_eq!(o.dropped_unconfirmed_claims, 1, "dead claim dropped");
    assert_eq!(o.enqueued, 1, "carrier enqueued for re-ingest");
    assert_eq!(
        m.dedup_queue_pending(10).await.unwrap(),
        vec![carrier.to_string()]
    );
    // B is unregistered now; A stays confirmed with the owner
    assert!(m.dedup_lookup(&[b.clone()]).await.unwrap().is_empty());
    assert_eq!(
        m.dedup_lookup(&[a.clone()]).await.unwrap().get(&a),
        Some(&owner.to_string()),
        "committed claims survive"
    );
}

/// #71: crash before the owner document was ever upserted — the
/// orphan scan (owner missing) enqueues the carrier, and the
/// unconfirmed-claim scan must not interfere (it requires a live
/// owner).
#[tokio::test]
async fn dedup_crash_before_first_upsert_heals_via_orphan_scan() {
    let (t, m) = db().await;
    let src = source();
    let scheme = "dedup_v1".to_string();
    use ragnarok_store::pgmeta::DedupWrite;
    let h = "cc".repeat(32);

    // ghost claims H then crashes before upsert_document
    let ghost = document_id(&src.id, "/ghost.eml");
    m.claim_dedup(&ghost.to_string(), &[h.clone()], &scheme)
        .await
        .unwrap();
    // carrier ingests later, skips because ghost owns H
    let ids = dedup_docs(&m, &src, &["/c.eml"]).await;
    let carrier = ids[0];
    let skipped = m
        .claim_dedup(&carrier.to_string(), &[h.clone()], &scheme)
        .await
        .unwrap();
    assert!(skipped.contains(&h));
    m.replace_chunks_dedup(
        &rec_of(&m, carrier).await,
        &[chunk(carrier, 0)],
        &[None],
        &DedupWrite {
            claims: vec![],
            refs: vec![h.clone()],
            scheme: scheme.clone(),
        },
    )
    .await
    .unwrap();

    backdate_claim(&t, &h).await;
    let o = m.dedup_heal_outcome().await.unwrap();
    assert_eq!(
        o.dropped_unconfirmed_claims, 0,
        "orphan path owns missing-owner rows"
    );
    assert_eq!(o.enqueued, 1, "orphan scan enqueues carrier");
    assert_eq!(
        m.dedup_queue_pending(10).await.unwrap(),
        vec![carrier.to_string()]
    );
}

/// #71: the carrier selected at owner-deletion time is itself deleted
/// before the drain reaches it — its queue row dies with it. The
/// periodic scan must re-enqueue the surviving alternate.
#[tokio::test]
async fn dedup_carrier_deleted_before_drain_reenqueues_alternate() {
    let (_t, m) = db().await;
    let src = source();
    let hash = "dd".repeat(32);
    let (owner, carriers) = seed_owner_carriers(&m, &src, &hash, 2).await;
    let (c0, c1) = (carriers[0], carriers[1]);
    let (first, alternate) = if c0.to_string() < c1.to_string() {
        (c0, c1)
    } else {
        (c1, c0)
    };

    // owner deleted → best carrier enqueued; that carrier is deleted
    // before the drain runs — its queue row dies in the same tx
    m.delete_document(owner).await.unwrap();
    assert_eq!(m.dedup_queue_pending(10).await.unwrap().len(), 1);
    m.delete_document(first).await.unwrap();
    assert!(
        m.dedup_queue_pending(10).await.unwrap().is_empty(),
        "queue row for the deleted carrier is gone — only the scan can recover"
    );

    let o = m.dedup_heal_outcome().await.unwrap();
    assert_eq!(o.enqueued, 1, "scan re-enqueues the surviving alternate");
    assert_eq!(
        m.dedup_queue_pending(10).await.unwrap(),
        vec![alternate.to_string()]
    );
}

/// #71: after recovery there is exactly one owner — the carrier that
/// steals and commits keeps the hash even when the crashed owner's
/// ingest completes late; no double ownership, no overwrite.
#[tokio::test]
async fn dedup_recovery_single_owner_after_late_commit() {
    let (t, m) = db().await;
    let src = source();
    let scheme = "dedup_v1".to_string();
    use ragnarok_store::pgmeta::DedupWrite;
    let h = "ee".repeat(32);
    let ids = dedup_docs(&m, &src, &["/o.eml", "/c.eml"]).await;
    let (owner, carrier) = (ids[0], ids[1]);

    // owner claims H and crashes pre-commit; carrier skips
    m.claim_dedup(&owner.to_string(), &[h.clone()], &scheme)
        .await
        .unwrap();
    let skipped = m
        .claim_dedup(&carrier.to_string(), &[h.clone()], &scheme)
        .await
        .unwrap();
    assert!(skipped.contains(&h));
    m.replace_chunks_dedup(
        &rec_of(&m, carrier).await,
        &[chunk(carrier, 0)],
        &[None],
        &DedupWrite {
            claims: vec![],
            refs: vec![h.clone()],
            scheme: scheme.clone(),
        },
    )
    .await
    .unwrap();

    // heal drops the dead claim; the carrier's re-ingest steals+commits
    backdate_claim(&t, &h).await;
    m.dedup_heal_outcome().await.unwrap();
    let skipped = m
        .claim_dedup(&carrier.to_string(), &[h.clone()], &scheme)
        .await
        .unwrap();
    assert!(!skipped.contains(&h), "dropped claim is free to take");
    m.replace_chunks_dedup(
        &rec_of(&m, carrier).await,
        &[chunk(carrier, 1)],
        &[None],
        &DedupWrite {
            claims: vec![h.clone()],
            refs: vec![],
            scheme: scheme.clone(),
        },
    )
    .await
    .unwrap();

    // the crashed owner's ingest completes LATE — must not steal back
    m.replace_chunks_dedup(
        &rec_of(&m, owner).await,
        &[chunk(owner, 0)],
        &[None],
        &DedupWrite {
            claims: vec![h.clone()],
            refs: vec![],
            scheme: scheme.clone(),
        },
    )
    .await
    .unwrap();
    assert_eq!(
        m.dedup_lookup(&[h.clone()]).await.unwrap().get(&h),
        Some(&carrier.to_string()),
        "exactly one owner — first live committer wins"
    );
}

/// #71: natural re-ingest self-heals even before the scan runs — a
/// provably dead unconfirmed claim is stealable at claim time, so a
/// carrier encountering the content embeds it instead of skipping.
#[tokio::test]
async fn dedup_dead_unconfirmed_claim_stealable_at_claim_time() {
    let (t, m) = db().await;
    let src = source();
    let scheme = "dedup_v1".to_string();
    let h = "ff".repeat(32);
    let ids = dedup_docs(&m, &src, &["/o.eml", "/n.eml"]).await;
    let (owner, newcomer) = (ids[0], ids[1]);

    m.claim_dedup(&owner.to_string(), &[h.clone()], &scheme)
        .await
        .unwrap();
    // no commit — dead unconfirmed claim
    backdate_claim(&t, &h).await;
    let skipped = m
        .claim_dedup(&newcomer.to_string(), &[h.clone()], &scheme)
        .await
        .unwrap();
    assert!(
        !skipped.contains(&h),
        "newcomer steals the dead claim instead of skipping"
    );
    assert_eq!(
        m.dedup_lookup(&[h.clone()]).await.unwrap().get(&h),
        Some(&newcomer.to_string())
    );

    // within the grace window the same steal must NOT fire — in-flight
    // ingests are protected
    let h2 = "ab".repeat(32);
    m.claim_dedup(&owner.to_string(), &[h2.clone()], &scheme)
        .await
        .unwrap();
    let skipped = m
        .claim_dedup(&newcomer.to_string(), &[h2.clone()], &scheme)
        .await
        .unwrap();
    assert!(
        skipped.contains(&h2),
        "in-flight claim within grace is not stealable"
    );
}
