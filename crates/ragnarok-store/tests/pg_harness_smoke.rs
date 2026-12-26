//! S1 proof-of-concept: the test-support harness serving the store
//! crate's future postgres/qdrant tests. Exercises the exact API
//! surface S2 (pgmeta) and S5 (VectorEngine) will consume.

use ragnarok_testsupport::{postgres, qdrant};

#[tokio::test]
async fn pg_harness_roundtrip() {
    let pg = postgres().await;
    let db = pg.database("store_smoke").await.unwrap();

    let client = db.connect().await.unwrap();
    client
        .batch_execute("CREATE TABLE smoke (id int PRIMARY KEY, payload jsonb)")
        .await
        .unwrap();
    client
        .execute(
            "INSERT INTO smoke (id, payload) VALUES ($1, $2)",
            &[&1i32, &serde_json::json!({"k": "v"})],
        )
        .await
        .unwrap();
    let row = client
        .query_one("SELECT payload->>'k' FROM smoke WHERE id = 1", &[])
        .await
        .unwrap();
    assert_eq!(row.get::<_, String>(0), "v");
}

#[tokio::test]
async fn qdrant_harness_roundtrip() {
    let q = qdrant().await;
    let col = q.collection("store_smoke").await.unwrap();

    // The collection helper creates a minimal dense-vector collection;
    // S5 will configure the real schema — here we prove points round-trip.
    let client = reqwest::Client::new();
    client
        .put(format!("{}/points?wait=true", col.collection_url()))
        .json(&serde_json::json!({
            "points": [{
                "id": "550e8400-e29b-41d4-a716-446655440000",
                "vector": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.08],
                "payload": {"doc_id": "d1"}
            }]
        }))
        .send()
        .await
        .unwrap();

    let info = client
        .get(format!("{}/", col.collection_url()))
        .send()
        .await
        .unwrap()
        .json::<serde_json::Value>()
        .await
        .unwrap();
    assert_eq!(info["result"]["points_count"].as_u64(), Some(1));
}
