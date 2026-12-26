//! BM25 IDF refresh job (R1.7) — `POST /api/v1/admin/bm25/refresh`
//! rewrites every stored `bm25` sparse vector against fresh corpus
//! statistics (`SearchEngine::bm25_refresh`). Progress rides the
//! telemetry bus as `TelemetryEvent::Bm25Refresh` and is pollable via
//! `GET /api/v1/admin/bm25/status`; `POST …/cancel` flips the job token.
//! Checkpoint/resume state lives in `runtime_settings` under
//! `BM25_REFRESH_KEY` — see `ragnarok_store::engine`.

use crate::auth::AdminAuth;
use crate::state::AppState;
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::IntoResponse;
use axum::Json;
use ragnarok_core::TelemetryEvent;
use ragnarok_store::{Bm25RefreshState, BM25_REFRESH_KEY};
use serde_json::{json, Value};
use std::sync::Arc;
use tokio_util::sync::CancellationToken;

#[derive(Debug, Default)]
pub struct Bm25RefreshJob {
    pub running: bool,
    pub done: u64,
    pub total: u64,
    pub cancelled: bool,
    pub last_error: Option<String>,
    pub token: Option<CancellationToken>,
    /// Wall-clock of the most recent finished (or started) run.
    pub started_at: Option<String>,
    pub finished_at: Option<String>,
    pub duration_ms: u64,
    pub applicable: bool,
}

fn now_rfc3339() -> String {
    chrono::Utc::now().to_rfc3339()
}

/// Spawn the refresh task. Shared by the admin endpoint and the
/// `[retrieval.bm25] auto_refresh_interval_hours` scheduler in `serve`.
/// Returns `false` when a run is already in flight.
pub fn trigger(st: &Arc<AppState>, actor: &str) -> bool {
    {
        let job = st.bm25_refresh.read().unwrap();
        if job.running {
            return false;
        }
    }
    let token = CancellationToken::new();
    {
        let mut job = st.bm25_refresh.write().unwrap();
        *job = Bm25RefreshJob {
            running: true,
            token: Some(token.clone()),
            applicable: true,
            started_at: Some(now_rfc3339()),
            ..Default::default()
        };
    }
    let batch = st.engine.retrieval_config().bm25.refresh_batch;
    let st2 = st.clone();
    let actor = actor.to_string();
    tokio::spawn(async move {
        let engine = st2.engine.clone();
        // Progress callback updates the job snapshot + telemetry. Scoped
        // so the std RwLock guard never crosses an await.
        let progress = |done: u64, total: u64| {
            {
                let mut job = st2.bm25_refresh.write().unwrap();
                job.done = done;
                job.total = total;
            }
            let _ = st2.events.send(TelemetryEvent::Bm25Refresh {
                done,
                total,
                finished: false,
            });
        };
        let outcome = engine.bm25_refresh(batch, &token, &progress).await;
        let detail = match &outcome {
            Ok(o) => format!(
                "applicable={} chunks={} total={} duration_ms={}",
                o.applicable, o.chunks_processed, o.total_chunks, o.duration_ms
            ),
            Err(e) => format!("error={e}"),
        };
        match outcome {
            Ok(o) => {
                let cancelled = token.is_cancelled();
                {
                    let mut job = st2.bm25_refresh.write().unwrap();
                    job.running = false;
                    job.done = o.chunks_processed;
                    job.total = o.total_chunks;
                    job.cancelled = cancelled;
                    job.applicable = o.applicable;
                    job.finished_at = Some(now_rfc3339());
                    job.duration_ms = o.duration_ms;
                }
                let _ = st2.events.send(TelemetryEvent::Bm25Refresh {
                    done: o.chunks_processed,
                    total: o.total_chunks,
                    finished: true,
                });
            }
            Err(e) => {
                {
                    let mut job = st2.bm25_refresh.write().unwrap();
                    job.running = false;
                    job.last_error = Some(e.to_string());
                    job.finished_at = Some(now_rfc3339());
                }
                let _ = st2.events.send(TelemetryEvent::Error {
                    message: format!("bm25 refresh failed: {e}"),
                });
            }
        }
        st2.engine
            .meta
            .audit(&actor, "admin", "bm25.refresh", None, Some(&detail))
            .await;
    });
    true
}

/// Persisted checkpoint from `runtime_settings` — the source of truth
/// for cross-restart resume state and last-run reporting.
async fn last_state(st: &AppState) -> Option<Bm25RefreshState> {
    let raw = st.engine.meta.get_setting(BM25_REFRESH_KEY).await.ok()??;
    serde_json::from_str(&raw).ok()
}

/// `POST /api/v1/admin/bm25/refresh` — start the job (409 while running).
/// Returns the fresh job snapshot so callers can poll `done`/`total`.
pub async fn start(State(st): State<Arc<AppState>>, _a: AdminAuth) -> impl IntoResponse {
    if !trigger(&st, "admin") {
        return (
            StatusCode::CONFLICT,
            Json(json!({"error": "bm25 refresh already running"})),
        )
            .into_response();
    }
    let j = st.bm25_refresh.read().unwrap();
    (
        StatusCode::ACCEPTED,
        Json(json!({
            "started": true,
            "running": j.running,
            "done": j.done,
            "total": j.total,
            "startedAt": j.started_at,
        })),
    )
        .into_response()
}

/// `GET /api/v1/admin/bm25/status` — job snapshot plus persisted
/// checkpoint and a staleness estimate (chunks added since the last
/// completed refresh — IDF drifts roughly with corpus growth).
pub async fn status(State(st): State<Arc<AppState>>, _a: AdminAuth) -> impl IntoResponse {
    let job = {
        let j = st.bm25_refresh.read().unwrap();
        (
            j.running,
            j.done,
            j.total,
            j.cancelled,
            j.last_error.clone(),
            j.started_at.clone(),
            j.finished_at.clone(),
            j.duration_ms,
            j.applicable,
        )
    };
    let flavor = match st.engine.retrieval_config().bm25.flavor {
        ragnarok_core::config::Bm25Flavor::Sparse => "sparse",
        ragnarok_core::config::Bm25Flavor::Fulltext => "fulltext",
    };
    let applicable = flavor == "sparse";
    let persisted = last_state(&st).await;
    let chunks_now = st
        .engine
        .meta
        .bm25_stats_snapshot()
        .await
        .map(|s| s.chunk_count)
        .unwrap_or(0);
    let (last_run, staleness) = match &persisted {
        Some(s) => {
            let est = if s.status == "done" {
                chunks_now.saturating_sub(s.corpus_chunks_at_completion)
            } else {
                0
            };
            (
                json!({
                    "status": s.status,
                    "startedAt": s.started_at,
                    "finishedAt": s.completed_at,
                    "durationMs": s.duration_ms,
                    "chunksProcessed": s.chunks_processed,
                    "totalChunks": s.total_chunks,
                    "error": s.error,
                }),
                est,
            )
        }
        None => (Value::Null, chunks_now),
    };
    Json(json!({
        "flavor": flavor,
        "applicable": applicable,
        "running": job.0,
        "done": job.1,
        "total": job.2,
        "cancelled": job.3,
        "lastError": job.4,
        "startedAt": job.5,
        "finishedAt": job.6,
        "durationMs": job.7,
        "jobApplicable": job.8,
        "chunksNow": chunks_now,
        "stalenessEstimate": staleness,
        "lastRun": last_run,
    }))
}

/// `POST /api/v1/admin/bm25/cancel` — flip the job's cancel token.
pub async fn cancel(State(st): State<Arc<AppState>>, _a: AdminAuth) -> impl IntoResponse {
    let j = st.bm25_refresh.read().unwrap();
    if let Some(t) = &j.token {
        t.cancel();
    }
    Json(json!({"cancelling": j.running}))
}

#[cfg(test)]
mod tests {
    use crate::tests::*;
    use axum::http::StatusCode;
    use serde_json::json;

    async fn wait_done(app: &axum::Router) -> serde_json::Value {
        for _ in 0..200 {
            let (_c, v) = get_auth(app, "/api/v1/admin/bm25/status", TEST_BEARER).await;
            if v["running"] == false {
                return v;
            }
            tokio::time::sleep(std::time::Duration::from_millis(50)).await;
        }
        panic!("bm25 refresh did not finish");
    }

    #[tokio::test]
    async fn refresh_rewrites_stale_vectors() {
        let dir = tempfile::tempdir().unwrap();
        let (st, app, cancel) = app(dir.path()).await;
        index_test_doc(&st, "/docs/a.txt", "zebra quorum refresh alpha").await;
        index_test_doc(&st, "/docs/b.txt", "zebra beta gamma delta").await;

        // corrupt the stored vectors: rewrite "zebra"'s weight to a
        // sentinel, then let the refresh recompute it
        let chunks = st.engine.meta.bm25_chunks_page("", 100).await.unwrap();
        assert!(!chunks.is_empty());
        let ids: Vec<_> = chunks.iter().map(|(id, _)| *id).collect();
        let zebra = ragnarok_store::bm25::term_index("zebra");
        let bogus: Vec<(u32, f32)> = vec![(zebra, 999.0)];
        st.engine
            .vectors
            .update_bm25_vectors(
                &ids.iter()
                    .map(|id| (*id, bogus.clone()))
                    .collect::<Vec<_>>(),
            )
            .await
            .unwrap();
        let before = st.engine.vectors.bm25_vectors(&ids).await.unwrap();
        assert!(
            before
                .iter()
                .all(|(_, v)| v.iter().any(|(i, w)| *i == zebra && *w == 999.0)),
            "sentinel not stored"
        );

        let (code, _) = post_j(&app, "/api/v1/admin/bm25/refresh", json!({}), TEST_BEARER).await;
        assert_eq!(code, StatusCode::ACCEPTED);
        let v = wait_done(&app).await;
        assert_eq!(v["lastRun"]["status"], "done");
        assert_eq!(v["lastRun"]["chunksProcessed"], chunks.len() as u64);

        let after = st.engine.vectors.bm25_vectors(&ids).await.unwrap();
        for (_, vec) in &after {
            let w = vec
                .iter()
                .find(|(i, _)| *i == zebra)
                .map(|(_, w)| *w)
                .unwrap();
            assert!(w < 100.0 && w > 0.0, "zebra weight not refreshed: {w}");
        }
        cancel.cancel();
    }

    #[tokio::test]
    async fn refresh_status_and_cancel_guards() {
        let dir = tempfile::tempdir().unwrap();
        let (st, app, cancel) = app(dir.path()).await;
        index_test_doc(&st, "/docs/a.txt", "status probe content here").await;

        // 409 while running is hard to hit on a tiny corpus; at least
        // verify the endpoints answer and auth is enforced.
        let (code, _v) = post_j(&app, "/api/v1/admin/bm25/refresh", json!({}), TEST_BEARER).await;
        assert_eq!(code, StatusCode::ACCEPTED);
        let v = wait_done(&app).await;
        assert_eq!(v["flavor"], "sparse");
        assert_eq!(v["applicable"], true);

        let (code, _) = post_j(&app, "/api/v1/admin/bm25/cancel", json!({}), TEST_BEARER).await;
        assert_eq!(code, StatusCode::OK);

        // non-admin → 403
        let max = make_session(&st, "u-bm", "user").await;
        let (code, _) = post_j(&app, "/api/v1/admin/bm25/refresh", json!({}), &max).await;
        assert_eq!(code, StatusCode::FORBIDDEN);
        cancel.cancel();
    }
}
