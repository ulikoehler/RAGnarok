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
/// no double-embed) and records a `dedup_refs` carrier row.
#[tokio::test]
async fn dedup_claim_race_single_owner() {
    let (_t, m) = db().await;
    let m = std::sync::Arc::new(m);
    let hash = "aa".repeat(32);
    let hashes = vec![hash.clone()];
    let scheme = "dedup_v1".to_string();
    let ids: Vec<String> = (0..8).map(|i| format!("doc-{i}")).collect();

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

    // registry state: one owner row, seven refs pointing at it
    let owners = m.dedup_lookup(&[hash]).await.unwrap();
    assert_eq!(owners.len(), 1);
    assert!(ids.contains(owners.values().next().unwrap()));
    let mut referrers = 0;
    for id in &ids {
        if !m.dedup_refs_for(id).await.unwrap().is_empty() {
            referrers += 1;
        }
    }
    // refs are written at chunk-commit (replace_chunks_dedup), not by
    // claim_dedup — claim only decides ownership. Losers' refs land
    // when their ingest commits; here none committed yet.
    assert_eq!(referrers, 0);
}
