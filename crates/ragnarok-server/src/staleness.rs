//! `GET /api/v1/admin/staleness` — the R4.1 unified staleness report:
//! per-dimension counts plus the per-document breakdown that
//! `POST /api/v1/admin/reindex {"onlyStale": true}` consumes. The same
//! `SearchEngine::staleness_report` backs boot warnings and the setup
//! wizard's `staleDocs` count — one implementation, many consumers.

use crate::auth::AdminAuth;
use crate::routes::ApiError;
use crate::state::AppState;
use axum::extract::State;
use axum::Json;
use serde_json::{json, Value};
use std::sync::Arc;

/// Cap on the per-document breakdown in the response — counts stay
/// exact; the doc list is a preview for the operator.
const MAX_DOCS: usize = 500;

/// `GET /api/v1/admin/staleness` (admin).
pub async fn status(
    State(st): State<Arc<AppState>>,
    _a: AdminAuth,
) -> std::result::Result<Json<Value>, ApiError> {
    let report = st.engine.staleness_report().await.map_err(ApiError::from)?;
    let mut docs = report.docs;
    let truncated = docs.len() > MAX_DOCS;
    docs.truncate(MAX_DOCS);
    Ok(Json(json!({
        "total": report.total,
        "staleByEmbedder": report.stale_by_embedder,
        "staleByBm25": report.stale_by_bm25,
        "staleByMultivec": report.stale_by_multivec,
        "staleByDedup": report.stale_by_dedup,
        "staleDocs": report.stale_docs,
        "docs": docs,
        "docsTruncated": truncated,
    })))
}

#[cfg(test)]
mod tests {
    use crate::tests::*;
    use axum::http::StatusCode;
    use serde_json::json;

    async fn wait_reindex_done(app: &axum::Router) -> serde_json::Value {
        for _ in 0..100 {
            let (_c, v) = get_auth(app, "/api/v1/admin/reindex", TEST_BEARER).await;
            if v["running"] == false {
                return v;
            }
            tokio::time::sleep(std::time::Duration::from_millis(30)).await;
        }
        panic!("reindex did not finish");
    }

    /// R4.1 acceptance: the endpoint reports exact per-dimension counts
    /// and `only_stale` reindex processes exactly the flagged set —
    /// one classification, two consumers.
    #[tokio::test]
    async fn staleness_endpoint_and_only_stale_consistency() {
        let dir = tempfile::tempdir().unwrap();
        let (st, app, cancel) = app(dir.path()).await;
        index_test_doc(&st, "/docs/a.txt", "staleness probe alpha").await;
        index_test_doc(&st, "/docs/b.txt", "staleness probe beta").await;

        // clean corpus → zero everywhere
        let (code, v) = get_auth(&app, "/api/v1/admin/staleness", TEST_BEARER).await;
        assert_eq!(code, StatusCode::OK);
        assert_eq!(v["total"], 2);
        assert_eq!(v["staleDocs"], 0);
        assert_eq!(v["staleByEmbedder"], 0);
        assert_eq!(v["staleByMultivec"], 0);
        assert_eq!(v["docs"], json!([]));

        // strip the embedder stamp from exactly one document
        let docs = st.engine.meta.list_documents(None).await.unwrap();
        let mut rec = docs
            .iter()
            .find(|d| d.path == "/docs/a.txt")
            .unwrap()
            .clone();
        rec.metadata.remove("embedder");
        st.engine.meta.upsert_document(&rec).await.unwrap();

        let (_c, v) = get_auth(&app, "/api/v1/admin/staleness", TEST_BEARER).await;
        assert_eq!(v["staleDocs"], 1);
        assert_eq!(v["staleByEmbedder"], 1);
        assert_eq!(v["docs"].as_array().unwrap().len(), 1);
        assert_eq!(v["docs"][0]["path"], "/docs/a.txt");
        assert_eq!(v["docs"][0]["dimensions"], json!(["embedder"]));

        // only_stale reindex picks up exactly that document
        let (code, v) = post_j(
            &app,
            "/api/v1/admin/reindex",
            json!({"onlyStale": true}),
            TEST_BEARER,
        )
        .await;
        assert_eq!(code, StatusCode::ACCEPTED);
        assert_eq!(v["total"], 1);
        let done = wait_reindex_done(&app).await;
        assert_eq!(done["done"], 1);
        assert_eq!(done["failed"], 0);

        // re-ingest rewrote the stamp → report clean again
        let (_c, v) = get_auth(&app, "/api/v1/admin/staleness", TEST_BEARER).await;
        assert_eq!(v["staleDocs"], 0);
        assert_eq!(v["staleByEmbedder"], 0);

        // non-admin → 403
        let user = make_session(&st, "u-stale", "user").await;
        let (code, _) = get_auth(&app, "/api/v1/admin/staleness", &user).await;
        assert_eq!(code, StatusCode::FORBIDDEN);
        cancel.cancel();
    }
}
