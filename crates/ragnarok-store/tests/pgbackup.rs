//! S8 acceptance tests for the application-side postgres dump/restore:
//! a full backup→wipe→restore drill over every table (all column types),
//! count verification against the manifest, identity-sequence reset,
//! and snapshot consistency while writers are active.

use ragnarok_store::pgmigrate::NEWEST_VERSION;
use ragnarok_store::MetadataDb;
use ragnarok_testsupport::{postgres, PgTestDb};

async fn db(prefix: &str) -> (PgTestDb, MetadataDb) {
    let t = postgres().await.database(prefix).await.unwrap();
    let m = MetadataDb::connect(t.url(), 4).await.unwrap();
    (t, m)
}

/// One row per user table, in FK-safe order, exercising every column
/// type: TEXT/BIGINT/INTEGER/DOUBLE PRECISION/BOOLEAN/JSONB/BYTEA/
/// IDENTITY/TEXT-json payloads.
async fn seed(t: &PgTestDb) {
    let c = t.connect().await.unwrap();
    c.batch_execute(
        "INSERT INTO sources VALUES ('src1','Docs','{\"type\":\"filesystem\"}');
         INSERT INTO users (id,username,pass_hash,role,created_at)
             VALUES ('u1','alice','ph','admin',1);
         INSERT INTO sessions VALUES ('tok1','u1',1,9999999999);
         INSERT INTO filters (id,name,owner_id,expr,created_at,updated_at)
             VALUES ('f1','F','u1','{}',1,2);
         INSERT INTO grants VALUES ('u1','f1','allow');
         INSERT INTO api_keys (id,name,key_hash,prefix,user_id,created_at)
             VALUES ('k1','key','hh','p','u1',1);
         INSERT INTO saved_searches (id,owner_id,name,request_json,created_at)
             VALUES ('s1','u1','S','{}',1);
         INSERT INTO documents
             (id,source_id,path,hash,doc_type,size,modified,indexed_at,chunk_count,metadata)
         VALUES
             ('doc1','src1','/a.pdf','h1','pdf',100,1700000000,1700000001,1,
              '{\"k\":\"v\",\"n\":1}'),
             ('doc2','src1','/b.txt','h2','text',50,NULL,1700000002,0,'{}');
         INSERT INTO chunks
             (id,document_id,chunk_index,page,x0,y0,x1,y1,line_start,line_end,text,token_count)
         VALUES ('chk1','doc1',0,1,0.1,0.2,0.3,0.4,1,9,'hello world',2);
         INSERT INTO blobs VALUES ('doc2', '\\xdeadbeef'::bytea);
         INSERT INTO imap_state VALUES ('INBOX', 777, 42, 1700000003);
         INSERT INTO chat_threads (id,title,created_at,updated_at,user_id)
             VALUES ('thr1','t',1,2,'u1');
         INSERT INTO chat_messages (id,thread_id,seq,role,content,created_at)
             VALUES ('msg1','thr1',0,'user','hi',3);
         INSERT INTO chat_tool_calls (message_id,seq,name,status)
             VALUES ('msg1',0,'search','ok');
         INSERT INTO chat_settings (id,base_url,api_key,model)
             VALUES (1,'http://x','k','m');
         INSERT INTO runtime_settings VALUES ('k1','v1');
         INSERT INTO audit_log (ts,actor,actor_kind,action)
             VALUES (1,'a','user','login');
         INSERT INTO bm25_terms (term, df) VALUES ('hello',1),('world',1);",
    )
    .await
    .unwrap();
}

const TABLES: &[(&str, i64)] = &[
    ("api_keys", 1),
    ("audit_log", 1),
    ("blobs", 1),
    ("bm25_corpus", 1), // migration seeds the singleton stats row
    ("bm25_terms", 2),
    ("chat_messages", 1),
    ("chat_settings", 1),
    ("chat_threads", 1),
    ("chat_tool_calls", 1),
    ("chunks", 1),
    ("dedup_paragraphs", 0),
    ("dedup_refs", 0),
    ("dedup_reindex_queue", 0),
    ("documents", 2),
    ("filters", 1),
    ("grants", 1),
    ("imap_state", 1),
    ("runtime_settings", 1),
    ("saved_searches", 1),
    ("sessions", 1),
    ("sources", 1),
    ("users", 1),
];

async fn count(c: &tokio_postgres::Client, table: &str) -> i64 {
    c.query_one(&format!("SELECT count(*) FROM \"{table}\""), &[])
        .await
        .unwrap()
        .get(0)
}

#[tokio::test]
async fn dump_restore_roundtrip() {
    let dir = tempfile::tempdir().unwrap();
    let backup = dir.path().join("snap.pgdump.gz");

    let (src, m) = db("pgdump_src").await;
    seed(&src).await;
    m.backup_to(&backup).await.unwrap();
    assert!(backup.exists());
    // gzip magic
    let head = std::fs::read(&backup).unwrap();
    assert_eq!(&head[..2], &[0x1f, 0x8b]);

    // wipe-and-restore into a FRESH database — the drill
    let (dst, m2) = db("pgdump_dst").await;
    let rep = m2.restore_from(&backup).await.unwrap();
    assert_eq!(rep.schema_version, NEWEST_VERSION);
    assert!(!rep.missing_tables.iter().any(|t| t == "_schema_migrations"));

    let c = dst.connect().await.unwrap();
    for (t, want) in TABLES {
        assert_eq!(count(&c, t).await, *want, "table {t}");
    }
    // spot-check type fidelity
    let meta: serde_json::Value = c
        .query_one("SELECT metadata FROM documents WHERE id='doc1'", &[])
        .await
        .unwrap()
        .get(0);
    assert_eq!(meta["k"], "v");
    let bytes: Vec<u8> = c
        .query_one("SELECT bytes FROM blobs WHERE document_id='doc2'", &[])
        .await
        .unwrap()
        .get(0);
    assert_eq!(bytes, vec![0xde, 0xad, 0xbe, 0xef]);
    let x0: f64 = c
        .query_one("SELECT x0 FROM chunks WHERE id='chk1'", &[])
        .await
        .unwrap()
        .get(0);
    assert!((x0 - 0.1).abs() < 1e-12);

    // identity sequences were reset past the restored ids — the next
    // GENERATED ALWAYS AS IDENTITY value must not collide
    let id: i64 = c
        .query_one(
            "INSERT INTO audit_log (ts,actor,actor_kind,action) \
             VALUES (2,'b','user','x') RETURNING id",
            &[],
        )
        .await
        .unwrap()
        .get(0);
    assert_eq!(id, 2, "audit_log sequence not advanced past restored id 1");

    // restoring over populated data wipes first — seed dst with junk,
    // then restore again and confirm exactly the backup contents remain
    let c2 = dst.connect().await.unwrap();
    c2.batch_execute("INSERT INTO sources VALUES ('junk','J','{}');")
        .await
        .unwrap();
    let rep2 = m2.restore_from(&backup).await.unwrap();
    assert_eq!(rep2.tables.len(), TABLES.len());
    for (t, want) in TABLES {
        assert_eq!(count(&c, t).await, *want, "table {t} after re-restore");
    }
    assert_eq!(count(&c2, "sources").await, 1); // 'junk' wiped, 'src1' back
}

#[tokio::test]
async fn dump_consistent_while_writing() {
    let dir = tempfile::tempdir().unwrap();
    let backup = dir.path().join("live.pgdump.gz");

    let (src, m) = db("pgdump_live").await;
    seed(&src).await;

    // continuous writer on its own connection — document+chunk pairs so
    // FK children move with parents atomically
    let writer = src.connect().await.unwrap();
    let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let stop2 = stop.clone();
    let writer_task = tokio::spawn(async move {
        let mut i = 0u32;
        while !stop2.load(std::sync::atomic::Ordering::Relaxed) {
            let doc = format!("w{i}");
            let r = writer
                .batch_execute(&format!(
                    "INSERT INTO documents \
                     (id,source_id,path,hash,doc_type,size,indexed_at,chunk_count,metadata) \
                     VALUES ('{doc}','src1','/{doc}.txt','h{i}','text',1,1,1,'{{}}');"
                ))
                .await;
            if r.is_err() {
                break;
            }
            i += 1;
        }
        i
    });

    // let the writer get going, then snapshot mid-stream
    tokio::time::sleep(std::time::Duration::from_millis(50)).await;
    m.backup_to(&backup).await.unwrap();
    stop.store(true, std::sync::atomic::Ordering::Relaxed);
    let written = writer_task.await.unwrap();
    assert!(written > 0, "writer produced no rows — test is vacuous");

    // restore into a fresh db: every table must match the manifest
    // exactly — no torn/mixed snapshot state
    let (dst, m2) = db("pgdump_live_dst").await;
    let rep = m2.restore_from(&backup).await.unwrap();
    let c = dst.connect().await.unwrap();
    for (t, _) in TABLES {
        let expected = rep
            .tables
            .iter()
            .find(|(n, _)| n == t)
            .map(|(_, n)| *n)
            .unwrap_or(0);
        assert_eq!(
            count(&c, t).await as u64,
            expected,
            "table {t}: restored != manifest"
        );
    }
    // the live db kept receiving writes after the snapshot — strictly
    // more documents than the backup captured proves the snapshot
    // predates them (repeatable-read isolation actually engaged)
    let live = src.connect().await.unwrap();
    let live_docs = count(&live, "documents").await;
    let backed_docs = rep
        .tables
        .iter()
        .find(|(n, _)| n == "documents")
        .map(|(_, n)| *n)
        .unwrap();
    assert!(live_docs > backed_docs as i64);
}

#[tokio::test]
async fn restore_rejects_garbage() {
    let dir = tempfile::tempdir().unwrap();
    let bad = dir.path().join("bad.pgdump.gz");
    std::fs::write(&bad, b"not a backup").unwrap();
    let (_t, m) = db("pgdump_bad").await;
    let err = m.restore_from(&bad).await.unwrap_err();
    assert!(err.to_string().contains("backup") || err.to_string().contains("gzip"));
}

#[tokio::test]
async fn dump_empty_database() {
    let dir = tempfile::tempdir().unwrap();
    let backup = dir.path().join("empty.pgdump.gz");
    let (_t, m) = db("pgdump_empty").await;
    m.backup_to(&backup).await.unwrap();
    let (t2, m2) = db("pgdump_empty_dst").await;
    let rep = m2.restore_from(&backup).await.unwrap();
    // bm25_corpus legitimately holds the migration-seeded singleton row
    assert!(rep
        .tables
        .iter()
        .all(|(n, c)| *c == 0 || n == "bm25_corpus"));
    let c = t2.connect().await.unwrap();
    for (t, _) in TABLES {
        let want = i64::from(*t == "bm25_corpus");
        assert_eq!(count(&c, t).await, want, "table {t}");
    }
}
