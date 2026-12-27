//! R3.4 (issue #31) dedup owner-deletion healing.
//!
//! `delete_document` enqueues one live carrier per orphaned hash into
//! `dedup_reindex_queue`; [`run`] drains that queue by re-ingesting
//! carriers through the same machinery as `POST
//! /documents/{id}/reindex` (forced — the unchanged-content-hash skip
//! must not apply: the source bytes didn't change, the *index* did).
//! The carrier's re-ingestion hits the orphan rule in `claim_dedup`
//! (dead owners are stolen) and re-embeds the content — whole-document
//! granularity, no surgical re-embedding anywhere.
//!
//! Eventual consistency is the design: a crash between enqueue and
//! drain leaves the queue row for the next boot; a crash mid-drain
//! leaves un-acked rows for resume. `POST /api/v1/admin/dedup/heal`
//! is the operator safety net for states the delete path can't see
//! (crash windows, bugs); `GET /api/v1/admin/dedup/audit` is the
//! read-only consistency report.

use crate::auth::AdminAuth;
use crate::routes::{reingest_record, ApiError};
use crate::state::AppState;
use axum::extract::State;
use axum::response::IntoResponse;
use axum::Json;
use ragnarok_core::DocumentId;
use serde_json::json;
use std::sync::Arc;
use std::time::Duration;
use tokio_util::sync::CancellationToken;

/// `GET /api/v1/admin/dedup/audit` — read-only registry consistency
/// counts (registered paragraphs, live/missing owners, refs, queue).
pub async fn audit(
    State(st): State<Arc<AppState>>,
    _a: AdminAuth,
) -> Result<impl IntoResponse, ApiError> {
    let a = st.engine.meta.dedup_audit().await?;
    Ok(Json(json!({
        "registered": a.registered,
        "ownersLive": a.owners_live,
        "ownersMissing": a.owners_missing,
        "refs": a.refs,
        "danglingRefs": a.dangling_refs,
        "queued": a.queued,
        "unconfirmed": a.unconfirmed,
    })))
}

/// `POST /api/v1/admin/dedup/heal` — maintenance pass: enqueue
/// re-ingests for orphaned hashes and dangling refs with live
/// carriers, drop registry rows whose content is genuinely gone, drop
/// queue/ref rows pointing at deleted carriers. Returns the repair
/// counts.
pub async fn heal(
    State(st): State<Arc<AppState>>,
    _a: AdminAuth,
) -> Result<impl IntoResponse, ApiError> {
    let o = st.engine.meta.dedup_heal_outcome().await?;
    Ok(Json(json!({
        "enqueued": o.enqueued,
        "droppedOrphanRows": o.dropped_orphan_rows,
        "droppedQueueRows": o.dropped_queue_rows,
        "droppedDanglingRefs": o.dropped_dangling_refs,
        "droppedUnconfirmedClaims": o.dropped_unconfirmed_claims,
    })))
}

/// Drain up to `limit` pending carriers: re-ingest each, ack only on
/// success. Returns (healed, failed). Public for tests — the spawned
/// loop below calls it repeatedly.
pub async fn drain_once(st: &Arc<AppState>, limit: i64) -> (u64, u64) {
    let pending = match st.engine.meta.dedup_queue_pending(limit).await {
        Ok(p) => p,
        Err(e) => {
            tracing::warn!("dedup heal: queue read failed: {e}");
            return (0, 0);
        }
    };
    let mut healed = 0u64;
    let mut failed = 0u64;
    for id_s in pending {
        let Ok(doc_id) = id_s.parse::<DocumentId>() else {
            // unparseable queue row can never resolve — drop it so the
            // queue can't wedge on garbage
            let _ = st.engine.meta.dedup_queue_ack(&id_s).await;
            continue;
        };
        match st.engine.meta.get_document(doc_id).await {
            Ok(Some(rec)) => match reingest_record(st, &rec).await {
                Ok(_) => {
                    let _ = st.engine.meta.dedup_queue_ack(&id_s).await;
                    healed += 1;
                }
                Err(e) => {
                    tracing::warn!("dedup heal: reingest {id_s} failed: {e}");
                    failed += 1;
                }
            },
            // carrier vanished between enqueue and drain — ack the row;
            // dedup_heal's orphan scan re-enqueues a live alternate if
            // one exists for the affected hashes
            Ok(None) => {
                let _ = st.engine.meta.dedup_queue_ack(&id_s).await;
            }
            Err(e) => {
                tracing::warn!("dedup heal: document lookup {id_s} failed: {e}");
                failed += 1;
            }
        }
    }
    (healed, failed)
}

/// How often the background worker runs the full registry consistency
/// scan (`dedup_heal_outcome`). The scan is the automatic safety net
/// for every crash window the delete path can't see (#71): dead
/// unconfirmed claims (inference failure/crash after `claim_dedup`),
/// orphaned owners, dangling refs, and carriers deleted between
/// enqueue and drain (their queue rows die with them — the scan
/// re-enqueues a live alternate). Set-based over small tables, so a
/// few minutes' cadence is cheap; aligned with the 300 s claim grace.
const SCAN_INTERVAL: Duration = Duration::from_secs(300);

/// Background drain loop: poll the queue, heal carriers, sleep when
/// idle. Spawned once at boot; the queue persists across restarts so
/// work enqueued before a crash resumes here.
pub async fn run(st: Arc<AppState>, cancel: CancellationToken) {
    // first scan one interval after boot — in-flight boot-time ingests
    // must not race it, and the grace window covers anything older
    let mut last_scan = std::time::Instant::now();
    loop {
        if cancel.is_cancelled() {
            return;
        }
        if last_scan.elapsed() >= SCAN_INTERVAL {
            match st.engine.meta.dedup_heal_outcome().await {
                Ok(o) => {
                    if o.enqueued > 0 || o.dropped_unconfirmed_claims > 0 {
                        tracing::info!(
                            "dedup scan: enqueued={} dropped_unconfirmed={} dropped_orphans={}",
                            o.enqueued,
                            o.dropped_unconfirmed_claims,
                            o.dropped_orphan_rows
                        );
                    }
                }
                Err(e) => tracing::warn!("dedup scan failed: {e}"),
            }
            last_scan = std::time::Instant::now();
        }
        let (healed, failed) = drain_once(&st, 16).await;
        if healed + failed == 0 {
            tokio::select! {
                _ = cancel.cancelled() => return,
                _ = tokio::time::sleep(Duration::from_secs(15)) => {}
            }
        } else if failed > 0 {
            // back off on persistent failures instead of hot-looping
            tokio::select! {
                _ = cancel.cancelled() => return,
                _ = tokio::time::sleep(Duration::from_secs(30)) => {}
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tests::{app, json_get, TEST_BEARER};
    use axum::body::Body;
    use axum::http::{Request, StatusCode};
    use ragnarok_core::{document_id, DocType, SourceId};
    use tower::ServiceExt;

    const PARENT: &[u8] = b"From: a@x\r\nSubject: p\r\n\r\nParent alpha words here.\r\n\r\nParent bravo words too.\r\n";
    const REPLY: &[u8] = b"From: b@x\r\nSubject: re: p\r\n\r\n> Parent alpha words here.\r\n>\r\n> Parent bravo words too.\r\n";

    /// Full R3.4 loop through AppState: ingest → delete owner →
    /// drain_once heals the carrier → content searchable; audit and
    /// heal endpoints respond.
    #[tokio::test]
    async fn dedup_heal_end_to_end() {
        let dir = tempfile::tempdir().unwrap();
        let (st, router, _cancel) = app(dir.path()).await;
        let src = SourceId::from("imap");
        st.pipeline
            .ingest_virtual(&src, "imap://INBOX/p.eml", PARENT)
            .await
            .unwrap();
        st.pipeline
            .ingest_virtual(&src, "imap://INBOX/r.eml", REPLY)
            .await
            .unwrap();
        let parent_id = document_id(&src, "imap://INBOX/p.eml");
        let reply_id = document_id(&src, "imap://INBOX/r.eml");

        st.engine.delete_document(parent_id).await.unwrap();
        assert_eq!(
            st.engine.meta.dedup_queue_pending(10).await.unwrap(),
            vec![reply_id.to_string()]
        );
        // content unfindable until heal
        assert!(st
            .engine
            .search(&ragnarok_core::SearchRequest::new("bravo words"))
            .await
            .unwrap()
            .is_empty());

        // drain heals: carrier re-ingests (forced), steals dead owner
        let (healed, failed) = drain_once(&st, 16).await;
        assert_eq!((healed, failed), (1, 0));
        assert!(st
            .engine
            .search(&ragnarok_core::SearchRequest::new("bravo words"))
            .await
            .unwrap()
            .iter()
            .any(|h| h.document_id == reply_id));

        // audit endpoint: consistent state, nothing queued
        let (code, v) = json_get(&router, "/api/v1/admin/dedup/audit").await;
        assert_eq!(code, StatusCode::OK);
        assert_eq!(v["ownersMissing"], 0);
        assert_eq!(v["queued"], 0);
        assert!(v["registered"].as_i64().unwrap() > 0);

        // heal endpoint: idempotent no-op on consistent state
        let res = router
            .clone()
            .oneshot(
                Request::post("/api/v1/admin/dedup/heal")
                    .header("authorization", TEST_BEARER)
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(res.status(), StatusCode::OK);
        let body = axum::body::to_bytes(res.into_body(), 1 << 16)
            .await
            .unwrap();
        let v: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(v["enqueued"], 0);
        let _ = DocType::Email;
    }
}
