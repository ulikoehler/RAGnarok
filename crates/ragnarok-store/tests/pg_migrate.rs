//! S2 acceptance tests: migration runner, advisory-lock concurrency,
//! refuse-newer-schema, credential scrubbing. All against the S1
//! spawnable postgres harness — never sqlite.

use ragnarok_store::pgmigrate::NEWEST_VERSION;
use ragnarok_store::Pg;
use ragnarok_testsupport::postgres;

const TABLES: &[&str] = &[
    "_schema_migrations",
    "documents",
    "chunks",
    "sources",
    "imap_state",
    "blobs",
    "chat_threads",
    "chat_messages",
    "chat_tool_calls",
    "chat_settings",
    "runtime_settings",
    "users",
    "sessions",
    "filters",
    "grants",
    "api_keys",
    "audit_log",
    "saved_searches",
    "bm25_terms",
    "bm25_corpus",
];

#[tokio::test]
async fn migrate_creates_full_schema() {
    let db = postgres().await.database("s2_schema").await.unwrap();
    let pg = Pg::connect(db.url(), 4).await.unwrap();
    pg.migrate().await.unwrap();

    let client = db.connect().await.unwrap();
    let versions: Vec<i32> = client
        .query(
            "SELECT version FROM _schema_migrations ORDER BY version",
            &[],
        )
        .await
        .unwrap()
        .iter()
        .map(|r| r.get(0))
        .collect();
    assert_eq!(versions, (1..=NEWEST_VERSION).collect::<Vec<_>>());

    let names: Vec<String> = client
        .query(
            "SELECT table_name FROM information_schema.tables \
             WHERE table_schema = 'public' ORDER BY table_name",
            &[],
        )
        .await
        .unwrap()
        .iter()
        .map(|r| r.get(0))
        .collect();
    for t in TABLES {
        assert!(names.iter().any(|n| n == t), "missing table {t}: {names:?}");
    }
    // chunks_fts must NOT exist — lexical retrieval is epic R1's job
    assert!(!names.iter().any(|n| n == "chunks_fts"));
    drop(client);
    pg.close().await;
    db.close().await.unwrap();
}

#[tokio::test]
async fn migrate_is_idempotent() {
    let db = postgres().await.database("s2_idem").await.unwrap();
    let pg = Pg::connect(db.url(), 2).await.unwrap();
    pg.migrate().await.unwrap();
    pg.migrate().await.unwrap(); // second boot: no-op

    let client = db.connect().await.unwrap();
    let n: i64 = client
        .query_one("SELECT COUNT(*) FROM _schema_migrations", &[])
        .await
        .unwrap()
        .get(0);
    assert_eq!(n, i64::from(NEWEST_VERSION));
    drop(client);
    pg.close().await;
    db.close().await.unwrap();
}

#[tokio::test]
async fn newer_schema_refuses_to_boot() {
    let db = postgres().await.database("s2_newer").await.unwrap();
    // Stamp the database as if a future binary migrated it.
    let client = db.connect().await.unwrap();
    client
        .batch_execute(
            "CREATE TABLE _schema_migrations(version INTEGER PRIMARY KEY, \
             applied_at TIMESTAMPTZ NOT NULL DEFAULT now());\
             INSERT INTO _schema_migrations(version) VALUES (99);",
        )
        .await
        .unwrap();
    drop(client);

    let pg = Pg::connect(db.url(), 2).await.unwrap();
    let err = pg.migrate().await.unwrap_err();
    let msg = err.to_string();
    assert!(
        msg.contains(&format!(
            "schema v99 is newer than this binary supports (v{NEWEST_VERSION})"
        )),
        "unexpected error: {msg}"
    );
    pg.close().await;
    db.close().await.unwrap();
}

#[tokio::test]
async fn concurrent_migrations_serialize() {
    let db = postgres().await.database("s2_concurrent").await.unwrap();
    // Two independent pools racing migrate() on the same database.
    let pg1 = Pg::connect(db.url(), 2).await.unwrap();
    let pg2 = Pg::connect(db.url(), 2).await.unwrap();
    let (r1, r2) = tokio::join!(pg1.migrate(), pg2.migrate());
    r1.unwrap();
    r2.unwrap();

    let client = db.connect().await.unwrap();
    let n: i64 = client
        .query_one("SELECT COUNT(*) FROM _schema_migrations", &[])
        .await
        .unwrap()
        .get(0);
    assert_eq!(
        n,
        i64::from(NEWEST_VERSION),
        "exactly one migration row per version despite the race"
    );
    drop(client);
    pg1.close().await;
    pg2.close().await;
    db.close().await.unwrap();
}

#[tokio::test]
async fn connect_failure_never_leaks_credentials() {
    // Port 1 refuses instantly; the URL carries a marker password that
    // must not appear in the error.
    let err = Pg::connect("postgres://u:SUPERSECRET@127.0.0.1:1/db", 1)
        .await
        .unwrap_err();
    let msg = format!("{err:?} {err}");
    assert!(msg.contains("127.0.0.1:1"), "endpoint missing: {msg}");
    assert!(msg.contains("cannot reach postgres"), "wrong error: {msg}");
    assert!(!msg.contains("SUPERSECRET"), "credential leaked: {msg}");
}
