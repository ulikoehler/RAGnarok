//! Harness self-tests: prove spawn + isolation work. These are the
//! acceptance criteria for S1 — two parallel tests must not see each
//! other's data.

use ragnarok_testsupport::{postgres, qdrant};

#[tokio::test]
async fn pg_two_databases_are_isolated() {
    let pg = postgres().await;
    let db_a = pg.database("iso_a").await.unwrap();
    let db_b = pg.database("iso_b").await.unwrap();
    assert_ne!(db_a.name(), db_b.name());
    assert_ne!(db_a.url(), db_b.url());

    // A writes, B must not see it.
    let a = db_a.connect().await.unwrap();
    a.batch_execute("CREATE TABLE t (v int); INSERT INTO t VALUES (1);")
        .await
        .unwrap();

    let b = db_b.connect().await.unwrap();
    let exists = b
        .query_one(
            "SELECT EXISTS (SELECT 1 FROM information_schema.tables WHERE table_name = 't')",
            &[],
        )
        .await
        .unwrap()
        .get::<_, bool>(0);
    assert!(!exists, "database B must not see table t");

    // A sees its own row.
    let row = a
        .query_one("SELECT v FROM t", &[])
        .await
        .unwrap()
        .get::<_, i32>(0);
    assert_eq!(row, 1);
}

#[tokio::test]
async fn pg_parallel_writers_isolated() {
    // Two tests-worth of databases created concurrently from the same
    // shared instance — proves the mutex'd create path is race-safe.
    let pg = postgres().await;
    let (a, b) = tokio::join!(pg.database("par_a"), pg.database("par_b"));
    let (a, b) = (a.unwrap(), b.unwrap());
    let (ca, cb) = tokio::join!(a.connect(), b.connect());
    let (ca, cb) = (ca.unwrap(), cb.unwrap());
    ca.batch_execute("CREATE TABLE x (v text); INSERT INTO x VALUES ('a');")
        .await
        .unwrap();
    cb.batch_execute("CREATE TABLE x (v text); INSERT INTO x VALUES ('b');")
        .await
        .unwrap();
    let va = ca
        .query_one("SELECT v FROM x", &[])
        .await
        .unwrap()
        .get::<_, String>(0);
    let vb = cb
        .query_one("SELECT v FROM x", &[])
        .await
        .unwrap()
        .get::<_, String>(0);
    assert_eq!((va.as_str(), vb.as_str()), ("a", "b"));
}

#[tokio::test]
async fn qdrant_collections_are_isolated() {
    let q = qdrant().await;
    let col_a = q.collection("iso_a").await.unwrap();
    let col_b = q.collection("iso_b").await.unwrap();
    assert_ne!(col_a.name(), col_b.name());

    // A upserts a point; B must not see it.
    let client = reqwest::Client::new();
    let upsert = serde_json::json!({
        "points": [{
            "id": 1,
            "vector": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.08],
            "payload": {"tag": "a"}
        }]
    });
    client
        .put(format!("{}/points?wait=true", col_a.collection_url()))
        .json(&upsert)
        .send()
        .await
        .unwrap();

    let info_b = client
        .get(format!("{}/", col_b.collection_url()))
        .send()
        .await
        .unwrap()
        .json::<serde_json::Value>()
        .await
        .unwrap();
    let points_b = info_b["result"]["points_count"].as_u64().unwrap_or(0);
    assert_eq!(points_b, 0, "collection B must start empty, got {points_b}");
}

#[tokio::test]
async fn harness_reports_urls() {
    let pg = postgres().await;
    let admin = pg.admin_url().await;
    assert!(
        admin.starts_with("postgres://") || admin.starts_with("postgresql://"),
        "admin url: {admin}"
    );

    let q = qdrant().await;
    let health = reqwest::get(format!("{}/healthz", q.rest_url()))
        .await
        .unwrap();
    assert!(health.status().is_success());
    assert!(!q.grpc_url().is_empty());
}
