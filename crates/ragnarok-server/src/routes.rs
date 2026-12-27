//! REST + SPA handlers (spec §4.1).

use crate::auth::{AdminAuth, SessionAuth};
use crate::state::AppState;
use axum::extract::{Path, State};
use axum::http::{header, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::Json;
use ragnarok_core::scope::{Permitted, ScopeFilter};
use ragnarok_core::{DocumentId, Error, SearchRequest, Source, SourceConfig, SystemStats};
use ragnarok_store::metadata::UserRow;
use serde::Deserialize;
use std::sync::Arc;
use tokio::sync::broadcast;

/// Unified API error -> JSON body + status code.
pub struct ApiError(Error);

impl From<Error> for ApiError {
    fn from(e: Error) -> Self {
        ApiError(e)
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        let status = match &self.0 {
            Error::DocumentNotFound(_) | Error::SourceNotFound(_) => StatusCode::NOT_FOUND,
            Error::InvalidInput(_) | Error::UnsupportedType(_) => StatusCode::BAD_REQUEST,
            Error::ResourceExhausted(_) => StatusCode::SERVICE_UNAVAILABLE,
            _ => StatusCode::INTERNAL_SERVER_ERROR,
        };
        (
            status,
            Json(serde_json::json!({ "error": self.0.to_string() })),
        )
            .into_response()
    }
}

/// `GET /api/v1/system/stats`
pub async fn get_stats(State(st): State<Arc<AppState>>, _a: SessionAuth) -> Json<SystemStats> {
    st.monitor.sample_once(); // force a fresh sample
    Json(st.stats().await)
}

/// `GET /api/v1/sources`
pub async fn list_sources(State(st): State<Arc<AppState>>, _a: SessionAuth) -> impl IntoResponse {
    Json(st.sources_with_state().await)
}

/// `POST /api/v1/sources` — register and immediately start crawling.
#[derive(Debug, Deserialize)]
pub struct NewSource {
    pub name: String,
    pub config: SourceConfig,
}

pub async fn add_source(
    State(st): State<Arc<AppState>>,
    auth: AdminAuth,
    Json(req): Json<NewSource>,
) -> std::result::Result<impl IntoResponse, ApiError> {
    if let SourceConfig::FileSystem { path, .. } = &req.config {
        if !path.is_dir() {
            return Err(Error::InvalidInput(format!("not a directory: {}", path.display())).into());
        }
    }
    let source = Source::new(req.name, req.config);
    let id = source.id.clone();
    st.engine.meta.upsert_source(&source).await?;
    st.pipeline
        .spawn_all(vec![source.clone()], st.cancel.clone())
        .await;
    audit_admin(
        &st,
        &auth,
        "source.add",
        Some(&source.id.to_string()),
        Some(&source.name),
    )
    .await;
    Ok((StatusCode::CREATED, Json(serde_json::json!({ "id": id }))))
}

/// `POST /api/v1/sources/test` — connectivity probe for the add-source
/// form. Runs the lightest real check per type (fs readable, IMAP
/// login+EXAMINE, remote list) and reports `{ok, detail}` — the source
/// itself is NOT registered. Admin-only, never audited as a mutation.
pub async fn test_source(
    State(_st): State<Arc<AppState>>,
    _auth: AdminAuth,
    Json(req): Json<NewSource>,
) -> Json<serde_json::Value> {
    match ragnarok_crawler::probe::probe(&req.config).await {
        Ok(detail) => Json(serde_json::json!({ "ok": true, "detail": detail })),
        Err(e) => Json(serde_json::json!({ "ok": false, "error": e.to_string() })),
    }
}

/// `DELETE /api/v1/sources/{id}` — stop the crawl task, unregister the
/// source and remove its indexed documents (metadata + vectors). Without
/// this a deleted source's poller/watcher kept running as a zombie and
/// its documents stayed searchable forever.
pub async fn delete_source(
    State(st): State<Arc<AppState>>,
    auth: AdminAuth,
    Path(id): Path<String>,
) -> std::result::Result<impl IntoResponse, ApiError> {
    let sid = ragnarok_core::SourceId::from(id.as_str());
    let exists = st
        .engine
        .meta
        .list_sources()
        .await?
        .iter()
        .any(|s| s.id == sid);
    if !exists {
        return Err(Error::SourceNotFound(id).into());
    }
    st.pipeline.stop_source(&sid);
    st.engine.meta.delete_source(&sid).await?;
    // purge the source's documents from metadata + vector store —
    // deterministic ids make this exact
    for doc in st.engine.meta.list_documents(Some(&sid)).await? {
        let _ = st.engine.delete_document(doc.id).await;
    }
    audit_admin(&st, &auth, "source.delete", Some(&id), None).await;
    Ok(StatusCode::NO_CONTENT)
}

/// `POST /api/v1/sources/{id}/rescan` — restart the crawl task.
/// Filesystem sources re-scan; remote sources run an immediate
/// inventory-diff cycle in addition to their poll interval.
pub async fn rescan_source(
    State(st): State<Arc<AppState>>,
    _a: AdminAuth,
    Path(id): Path<String>,
) -> std::result::Result<impl IntoResponse, ApiError> {
    let sid = ragnarok_core::SourceId::from(id.as_str());
    let source = st
        .engine
        .meta
        .list_sources()
        .await?
        .into_iter()
        .find(|s| s.id == sid)
        .ok_or_else(|| Error::SourceNotFound(id.clone()))?;
    match source.config {
        SourceConfig::Imap { .. } => {
            Err(Error::InvalidInput("imap sources poll on their own interval".into()).into())
        }
        _ => {
            st.pipeline
                .spawn_all(vec![source], st.cancel.child_token())
                .await;
            Ok(StatusCode::ACCEPTED)
        }
    }
}

/// `GET /api/v1/settings/runtime` — the live runtime tunables, read back
/// from the actual components (persisted overrides already applied).
pub async fn get_runtime(State(st): State<Arc<AppState>>, _a: SessionAuth) -> impl IntoResponse {
    let mut rt = st.pipeline.runtime_config();
    rt.rate_limit_per_min = st.rate_limiter.rate();
    Json(rt)
}

/// `PUT /api/v1/settings/runtime` — validate, persist as the `runtime`
/// JSON blob (survives restart) and apply to the running pipeline:
/// chunker bounds, file cap, OCR toggle/language, pressure thresholds.
pub async fn put_runtime(
    State(st): State<Arc<AppState>>,
    auth: AdminAuth,
    Json(rt): Json<ragnarok_core::RuntimeConfig>,
) -> std::result::Result<impl IntoResponse, ApiError> {
    rt.validate()?;
    st.engine
        .meta
        .set_setting(
            "runtime",
            &serde_json::to_string(&rt).map_err(|e| Error::Metadata(e.to_string()))?,
        )
        .await?;
    st.pipeline.apply_runtime(&rt);
    st.rate_limiter.set_rate(rt.rate_limit_per_min);
    audit_admin(&st, &auth, "settings.runtime", None, None).await;
    Ok(Json(rt))
}

/// `POST /api/v1/sources/{id}/poll` — change a source's poll interval
/// (seconds, ≥30). Persisted into `config_json` AND applied to the live
/// poller, which re-reads the override every cycle.
pub async fn set_source_poll(
    State(st): State<Arc<AppState>>,
    auth: AdminAuth,
    Path(id): Path<String>,
    Json(body): Json<serde_json::Value>,
) -> std::result::Result<impl IntoResponse, ApiError> {
    let secs = body
        .get("secs")
        .and_then(|v| v.as_u64())
        .ok_or_else(|| Error::InvalidInput("body needs {\"secs\": <u64>}".into()))?;
    if secs < 30 {
        return Err(Error::InvalidInput("poll interval must be >= 30s".into()).into());
    }
    let sid = ragnarok_core::SourceId::from(id.as_str());
    let mut source = st
        .engine
        .meta
        .list_sources()
        .await?
        .into_iter()
        .find(|s| s.id == sid)
        .ok_or_else(|| Error::SourceNotFound(id.clone()))?;
    match &mut source.config {
        SourceConfig::Imap {
            poll_interval_secs, ..
        }
        | SourceConfig::Paperless {
            poll_interval_secs, ..
        }
        | SourceConfig::WebDav {
            poll_interval_secs, ..
        }
        | SourceConfig::Web {
            poll_interval_secs, ..
        }
        | SourceConfig::Feed {
            poll_interval_secs, ..
        }
        | SourceConfig::S3 {
            poll_interval_secs, ..
        }
        | SourceConfig::Git {
            poll_interval_secs, ..
        }
        | SourceConfig::CalDav {
            poll_interval_secs, ..
        }
        | SourceConfig::Maildir {
            poll_interval_secs, ..
        } => {
            *poll_interval_secs = secs;
        }
        SourceConfig::FileSystem { .. } => {
            return Err(Error::InvalidInput(
                "file_system sources watch continuously — no poll interval".into(),
            )
            .into());
        }
    }
    st.engine.meta.upsert_source(&source).await?;
    st.pipeline.set_poll_interval(&sid, secs);
    audit_admin(
        &st,
        &auth,
        "source.poll",
        Some(&id),
        Some(&secs.to_string()),
    )
    .await;
    Ok(Json(serde_json::json!({"poll_interval_secs": secs})))
}

/// Resolve the caller's effective document scope for a request:
/// `granted(user) AND scope(apiKey) AND scope(filterId) AND scope(inline)`
/// — every layer can only narrow. `key_scope` is the scope JSON bound to
/// an API key (`SessionAuth.1`); `filterId` must be a filter the user
/// owns or was granted; unknown/inaccessible ids are a 400.
pub async fn effective_search_scope(
    meta: &ragnarok_store::MetadataStore,
    user: &UserRow,
    key_scope: Option<&str>,
    filter_id: Option<&str>,
    scope: Option<&ScopeFilter>,
) -> ragnarok_core::Result<Permitted> {
    let is_admin = user.role == "admin";
    let mut perm = ragnarok_store::user_permitted(meta, &user.id, is_admin).await?;
    if let Some(raw) = key_scope {
        if let Ok(v) = serde_json::from_str::<serde_json::Value>(raw) {
            if let Ok(f) = ScopeFilter::from_value(&v) {
                if !f.is_unrestricted() {
                    perm = perm.combine(&ragnarok_store::resolve_permitted(meta, &f).await?);
                }
            }
        }
    }
    if let Some(fid) = filter_id {
        let uid = (!is_admin).then_some(user.id.as_str());
        let row = meta
            .filters_for_user(uid)
            .await?
            .into_iter()
            .find(|f| f.id == fid)
            .ok_or_else(|| Error::InvalidInput(format!("unknown or inaccessible filter: {fid}")))?;
        let expr: serde_json::Value = serde_json::from_str(&row.expr)
            .map_err(|e| Error::Config(format!("stored filter '{}': {e}", row.name)))?;
        let f = ScopeFilter::from_value(&expr)?;
        perm = perm.combine(&ragnarok_store::resolve_permitted(meta, &f).await?);
    }
    if let Some(f) = scope {
        if !f.is_unrestricted() {
            perm = perm.combine(&ragnarok_store::resolve_permitted(meta, f).await?);
        }
    }
    Ok(perm)
}

/// Audit helper: record `action` for the caller (session or ragk_ key).
/// Awaited rather than spawned: the audit row is part of the request's
/// semantics — a fire-and-forget write could be lost on shutdown and
/// made the audit trail racy for readers.
pub(crate) async fn audit(
    st: &AppState,
    actor: &str,
    kind: &str,
    action: &str,
    target: Option<&str>,
    detail: Option<&str>,
) {
    st.engine
        .meta
        .audit(actor, kind, action, target, detail)
        .await;
}
pub(crate) async fn audit_session(
    st: &AppState,
    a: &SessionAuth,
    action: &str,
    target: Option<&str>,
    detail: Option<&str>,
) {
    audit(
        st,
        &a.0.username,
        if a.1.is_some() { "apikey" } else { "session" },
        action,
        target,
        detail,
    )
    .await;
}
pub(crate) async fn audit_admin(
    st: &AppState,
    a: &AdminAuth,
    action: &str,
    target: Option<&str>,
    detail: Option<&str>,
) {
    audit(st, &a.0.username, "admin", action, target, detail).await;
}

/// `POST /api/v1/search` — scoped to the caller's permissions; `filterId`
/// and inline `scope` narrow further.
pub async fn search(
    State(st): State<Arc<AppState>>,
    auth: SessionAuth,
    Json(req): Json<SearchRequest>,
) -> std::result::Result<impl IntoResponse, ApiError> {
    Ok(Json(run_search(&st, &auth, req).await?))
}

/// Shared search pipeline for `/search` and `/saved-searches/{id}/run`:
/// validation → audit → HyDE → scope → engine.
async fn run_search(
    st: &AppState,
    auth: &SessionAuth,
    req: SearchRequest,
) -> std::result::Result<Vec<ragnarok_core::SearchHit>, ApiError> {
    if req.query.trim().is_empty() {
        return Err(Error::InvalidInput("empty query".into()).into());
    }
    audit_session(st, auth, "search", None, Some(&req.query)).await;
    let mut req = req;
    if req.hyde {
        // hypothetical-document expansion: a short provider answer is
        // appended to the query; unconfigured/failed → plain search
        if let Some(hyp) = hyde_expand(st, &req.query).await {
            req.query = format!("{} {hyp}", req.query);
        }
    }
    let perm = effective_search_scope(
        &st.engine.meta,
        &auth.0,
        auth.1.as_deref(),
        req.filter_id.as_deref(),
        req.scope.as_ref(),
    )
    .await?;
    Ok(st.engine.search_scoped(&req, &perm).await?)
}

/// `GET /api/v1/documents` — browsable index inventory for the
/// documents page. Scope-filtered like search: a user only sees docs
/// their grants permit. `total` counts *after* the scope filter.
#[derive(Debug, Deserialize)]
pub struct DocListQuery {
    pub source: Option<String>,
    #[serde(rename = "type")]
    pub doc_type: Option<String>,
    pub q: Option<String>,
    pub sort: Option<String>,
    pub dir: Option<String>,
    pub limit: Option<usize>,
    pub offset: Option<usize>,
}

pub async fn list_documents(
    State(st): State<Arc<AppState>>,
    auth: SessionAuth,
    axum::extract::Query(q): axum::extract::Query<DocListQuery>,
) -> std::result::Result<impl IntoResponse, ApiError> {
    let perm =
        effective_search_scope(&st.engine.meta, &auth.0, auth.1.as_deref(), None, None).await?;
    let sid: Option<ragnarok_core::SourceId> =
        q.source.as_deref().map(ragnarok_core::SourceId::from);
    let mut docs = st
        .engine
        .meta
        .list_documents_filtered(&ragnarok_store::DocumentListFilter {
            source_id: sid.as_ref(),
            doc_type: q.doc_type.as_deref(),
            query: q.q.as_deref(),
            sort: q.sort.as_deref().unwrap_or("path"),
            desc: q.dir.as_deref() == Some("desc"),
        })
        .await?;
    if !perm.is_unrestricted() {
        docs.retain(|d| perm.allows(&d.id.to_string()));
    }
    let total = docs.len();
    let offset = q.offset.unwrap_or(0);
    let limit = q.limit.unwrap_or(50).min(200);
    let names: std::collections::HashMap<String, String> = st
        .engine
        .meta
        .list_sources()
        .await?
        .into_iter()
        .map(|s| (s.id.to_string(), s.name))
        .collect();
    let items: Vec<serde_json::Value> = docs
        .into_iter()
        .skip(offset)
        .take(limit)
        .map(|d| {
            serde_json::json!({
                "id": d.id,
                "sourceId": d.source_id,
                "source": names.get(&d.source_id.to_string()).cloned().unwrap_or_default(),
                "path": d.path,
                "docType": d.doc_type,
                "size": d.size,
                "modified": d.modified,
                "indexedAt": d.indexed_at,
                "chunkCount": d.chunk_count,
                "metadata": d.metadata,
            })
        })
        .collect();
    Ok(Json(serde_json::json!({ "items": items, "total": total })))
}

/// `GET /api/v1/documents/{id}/chunks` — chunk list of one document for
/// the detail view. Scoped like the stream: out-of-scope = 404.
pub async fn list_document_chunks(
    State(st): State<Arc<AppState>>,
    auth: SessionAuth,
    Path(id): Path<String>,
) -> std::result::Result<impl IntoResponse, ApiError> {
    let doc_id: DocumentId = id
        .parse()
        .map_err(|_| Error::InvalidInput(format!("bad document id: {id}")))?;
    let perm =
        effective_search_scope(&st.engine.meta, &auth.0, auth.1.as_deref(), None, None).await?;
    if !perm.allows(&doc_id.to_string()) {
        return Err(Error::DocumentNotFound(id).into());
    }
    if st.engine.meta.get_document(doc_id).await?.is_none() {
        return Err(Error::DocumentNotFound(id).into());
    }
    let chunks: Vec<serde_json::Value> = st
        .engine
        .meta
        .chunks_for_document(doc_id)
        .await?
        .into_iter()
        .map(|c| {
            serde_json::json!({
                "id": c.id,
                "chunkIndex": c.chunk_index,
                "page": c.page,
                "bbox": c.bbox,
                "lineRange": c.line_range,
                "text": c.text,
                "tokenCount": c.token_count,
            })
        })
        .collect();
    Ok(Json(serde_json::json!({ "chunks": chunks })))
}

/// `GET /api/v1/documents/{id}/context?chunk=N&before=K&after=K` —
/// neighboring chunks around chunk N (small-to-big expansion). `K` caps
/// at 20 each side, indices clamp at document bounds; scoped like chunks.
pub async fn document_context(
    State(st): State<Arc<AppState>>,
    auth: SessionAuth,
    Path(id): Path<String>,
    axum::extract::Query(q): axum::extract::Query<std::collections::HashMap<String, String>>,
) -> std::result::Result<impl IntoResponse, ApiError> {
    let doc_id: DocumentId = id
        .parse()
        .map_err(|_| Error::InvalidInput(format!("bad document id: {id}")))?;
    let perm =
        effective_search_scope(&st.engine.meta, &auth.0, auth.1.as_deref(), None, None).await?;
    if !perm.allows(&doc_id.to_string()) {
        return Err(Error::DocumentNotFound(id).into());
    }
    if st.engine.meta.get_document(doc_id).await?.is_none() {
        return Err(Error::DocumentNotFound(id).into());
    }
    let center: usize = q
        .get("chunk")
        .and_then(|v| v.parse().ok())
        .ok_or_else(|| Error::InvalidInput("query param 'chunk' required".into()))?;
    let before: usize = q
        .get("before")
        .and_then(|v| v.parse().ok())
        .unwrap_or(2)
        .min(20);
    let after: usize = q
        .get("after")
        .and_then(|v| v.parse().ok())
        .unwrap_or(2)
        .min(20);
    let chunks = st.engine.meta.chunks_for_document(doc_id).await?;
    let by_idx: Vec<&ragnarok_core::Chunk> = chunks
        .iter()
        .filter(|c| {
            let i = c.chunk_index as usize;
            i + before >= center && i <= center + after
        })
        .collect();
    let stitched = by_idx
        .iter()
        .map(|c| c.text.as_str())
        .collect::<Vec<_>>()
        .join("\n\n");
    Ok(Json(serde_json::json!({
        "documentId": id,
        "center": center,
        "chunks": by_idx
            .iter()
            .map(|c| serde_json::json!({
                "chunkIndex": c.chunk_index,
                "page": c.page,
                "bbox": c.bbox,
                "text": c.text,
                "tokenCount": c.token_count,
            }))
            .collect::<Vec<_>>(),
        "stitched": stitched,
    })))
}

/// `DELETE /api/v1/documents/{id}` — drop a document from metadata and
/// the vector index (admin). A still-existing file is re-picked on the
/// next scan/watch cycle — that is intentional reindex-on-rescan.
pub async fn delete_document(
    State(st): State<Arc<AppState>>,
    auth: AdminAuth,
    Path(id): Path<String>,
) -> std::result::Result<impl IntoResponse, ApiError> {
    let doc_id: DocumentId = id
        .parse()
        .map_err(|_| Error::InvalidInput(format!("bad document id: {id}")))?;
    let rec = st
        .engine
        .meta
        .get_document(doc_id)
        .await?
        .ok_or_else(|| Error::DocumentNotFound(id.clone()))?;
    st.engine.delete_document(doc_id).await?;
    audit_admin(&st, &auth, "document.delete", Some(&id), Some(&rec.path)).await;
    let _ = st.events.send(ragnarok_core::TelemetryEvent::Ingest {
        source_id: rec.source_id.to_string(),
        path: rec.path.clone(),
        status: ragnarok_core::IngestStatus::Deleted,
    });
    Ok(StatusCode::NO_CONTENT)
}

/// `POST /api/v1/documents/{id}/reindex` — re-parse + re-embed one
/// document now (admin). Blobs (IMAP) re-parse the stored source, FS
/// docs re-read disk, remote docs re-fetch from the source system.
pub async fn reindex_document(
    State(st): State<Arc<AppState>>,
    auth: AdminAuth,
    Path(id): Path<String>,
) -> std::result::Result<impl IntoResponse, ApiError> {
    let doc_id: DocumentId = id
        .parse()
        .map_err(|_| Error::InvalidInput(format!("bad document id: {id}")))?;
    let rec = st
        .engine
        .meta
        .get_document(doc_id)
        .await?
        .ok_or_else(|| Error::DocumentNotFound(id.clone()))?;
    audit_admin(&st, &auth, "document.reindex", Some(&id), Some(&rec.path)).await;
    let outcome = reingest_record(&st, &rec).await?;
    Ok(Json(
        serde_json::json!({ "outcome": format!("{outcome:?}").to_lowercase() }),
    ))
}

/// Re-ingest one stored document record through the pipeline: stored
/// blob → re-parse, existing file → re-read, otherwise re-fetch the
/// remote original. Shared by `reindex_document` and the global job.
pub(crate) async fn reingest_record(
    st: &AppState,
    rec: &ragnarok_core::DocumentRecord,
) -> ragnarok_core::Result<ragnarok_crawler::pipeline::IngestOutcome> {
    // R4.1: reindex must bypass content-hash dedupe — unchanged files
    // still need re-embedding when their index stamps are stale.
    // Container children own no blob or file — the container re-derives
    // every member on re-parse, so recurse into it (its path never
    // contains a `#`-marker, so this terminates). `#att:` first so a
    // `#msg:` grandchild walks up one level at a time.
    if let Some((parent_path, _)) = rec.path.split_once("#att:") {
        if let Some(parent) = st
            .engine
            .meta
            .get_document_by_path(&rec.source_id, parent_path)
            .await?
        {
            return Box::pin(reingest_record(st, &parent)).await;
        }
    }
    // `parent#msg:{n}` mbox-message children (R3.8) — same recursion.
    if let Some((parent_path, _)) = rec.path.split_once("#msg:") {
        if let Some(parent) = st
            .engine
            .meta
            .get_document_by_path(&rec.source_id, parent_path)
            .await?
        {
            return Box::pin(reingest_record(st, &parent)).await;
        }
    }
    if let Some(blob) = st.engine.meta.get_blob(rec.id).await? {
        st.pipeline
            .ingest_virtual_reindex(&rec.source_id, &rec.path, &blob)
            .await
    } else if std::path::Path::new(&rec.path).is_file() {
        st.pipeline
            .ingest_path_reindex(&rec.source_id, std::path::Path::new(&rec.path))
            .await
    } else {
        // remote original — rebuild a RemoteDoc from the record; etag
        // left empty so the content hash decides on re-embedding
        let src = st
            .engine
            .meta
            .list_sources()
            .await?
            .into_iter()
            .find(|s| s.id == rec.source_id)
            .ok_or_else(|| Error::SourceNotFound(rec.source_id.to_string()))?;
        let doc = ragnarok_crawler::remote::RemoteDoc {
            vpath: rec.path.clone(),
            title: rec.metadata.get("title").cloned().unwrap_or_default(),
            mime: rec
                .metadata
                .get("mime")
                .cloned()
                .unwrap_or_else(|| mime_for_path(&rec.path)),
            modified: rec.modified,
            etag: None,
            size: Some(rec.size),
            ocr_text: None,
            metadata: rec.metadata.clone(),
        };
        st.pipeline
            .ingest_remote_reindex(&rec.source_id, &src.config, &doc)
            .await
    }
}

/// `GET /api/v1/inference` — active embedding backend, whether the binary
/// was compiled with `onnx`, and the current model provisioning status
/// (admin — displayed on the settings hub's Inference tab).
pub async fn inference_status(State(st): State<Arc<AppState>>, _a: AdminAuth) -> impl IntoResponse {
    let model = st
        .provisioner
        .as_ref()
        .map(|p| p.status().read().unwrap().clone());
    let reranker_model = st
        .reranker_provisioner
        .as_ref()
        .map(|p| p.status().read().unwrap().clone());
    // registry entries with live download state where a provisioner
    // exists (active model + anything downloaded via the API), else a
    // filesystem `ready_in` probe on the model's dir
    let models: Vec<serde_json::Value> = ragnarok_inference::model_registry()
        .iter()
        .map(|spec| {
            let state = st
                .model_provisioners
                .lock()
                .unwrap()
                .get(spec.id)
                .map(|p| p.status().read().unwrap().state)
                .unwrap_or_else(|| {
                    let dir = st
                        .models_dir
                        .as_ref()
                        .map(|d| d.join(spec.id))
                        .unwrap_or_default();
                    if ragnarok_inference::Provisioner::ready_in(&dir) {
                        ragnarok_inference::ModelState::Ready
                    } else {
                        ragnarok_inference::ModelState::Missing
                    }
                });
            serde_json::json!({
                "id": spec.id,
                "denseDim": spec.dense_dim,
                "languages": spec.languages,
                "description": spec.description,
                "state": state,
                "active": spec.id == st.inference_model,
            })
        })
        .collect();
    // remote-provider block: config file + which key source applies,
    // with the key itself masked …last4 (server-side only)
    let stored_embed_key = st
        .engine
        .meta
        .get_setting("remote_embed_key")
        .await
        .ok()
        .flatten();
    let remote = st
        .config_path
        .as_ref()
        .and_then(|p| ragnarok_core::RagnarokConfig::load_or_default(p).ok())
        .map(|c| {
            let i = &c.inference;
            let mask = |k: &str| {
                let tail: String = k
                    .chars()
                    .rev()
                    .take(4)
                    .collect::<String>()
                    .chars()
                    .rev()
                    .collect();
                format!("…{tail}")
            };
            let env_key =
                std::env::var(i.remote_api_key_env.as_deref().unwrap_or("OPENAI_API_KEY"))
                    .ok()
                    .filter(|v| !v.is_empty());
            let (key_masked, key_source) =
                if let Some(k) = i.remote_api_key.as_ref().filter(|k| !k.trim().is_empty()) {
                    (mask(k), "config")
                } else if let Some(k) = env_key {
                    (mask(&k), "env")
                } else {
                    match stored_embed_key.as_deref() {
                        Some(k) if !k.is_empty() => (mask(k), "stored"),
                        _ => (String::new(), "none"),
                    }
                };
            serde_json::json!({
                "url": i.remote_url.as_deref().unwrap_or("https://api.openai.com/v1"),
                "model": i.remote_model,
                "dimensions": i.remote_dimensions,
                "queryPrefix": i.remote_query_prefix,
                "documentPrefix": i.remote_document_prefix,
                "apiKeyEnv": i.remote_api_key_env.as_deref().unwrap_or("OPENAI_API_KEY"),
                "keyMasked": key_masked,
                "keySource": key_source,
            })
        });
    Json(serde_json::json!({
        "backend": st.inference_backend,
        "onnxCompiled": ragnarok_inference::ONNX_COMPILED,
        "model": model,
        "modelId": st.inference_model,
        "denseDim": st.engine.dense_dim(),
        "models": models,
        "remote": remote,
        // where embeddings actually execute — `WebGpuExecutionProvider`,
        // `remote:<host>`, or `cpu` after a GPU fallback; `gpuDead` explains why
        "provider": st.pipeline.provider_label(),
        "gpuDead": st.pipeline.gpu_dead(),
        "rerank": {
            "enabled": st.inference_rerank,
            "model": reranker_model,
        },
    }))
}

/// Shared spawn for `/inference/*/download` — checks the state, starts a
/// background `download()` on the given provisioner, returns the state.
fn spawn_download(
    p: &Arc<ragnarok_inference::Provisioner>,
    events: &broadcast::Sender<ragnarok_core::TelemetryEvent>,
    cancel: tokio_util::sync::CancellationToken,
) -> std::result::Result<serde_json::Value, ApiError> {
    p.refresh_state();
    let state = p.status().read().unwrap().state;
    match state {
        ragnarok_inference::ModelState::Ready => {
            return Ok(serde_json::json!({ "state": "ready" }))
        }
        ragnarok_inference::ModelState::Downloading => {
            return Err(Error::InvalidInput("download already running".into()).into())
        }
        _ => {}
    }
    let pc = p.clone();
    let ev = events.clone();
    tokio::spawn(async move {
        if let Err(e) = pc.download(Some(&ev), cancel).await {
            tracing::warn!("model provisioning failed: {e}");
        }
    });
    Ok(serde_json::json!({ "state": "downloading" }))
}

/// `POST /api/v1/inference/model/download` — provision an ONNX model in
/// the background (admin). Body may name a registry id (`{"model":
/// "multilingual-e5-small"}`); absent = the active model. Progress
/// streams over the telemetry WS as `model_download` events; status is
/// polled via `GET /inference`.
#[derive(Debug, Deserialize)]
pub struct ModelDownloadReq {
    #[serde(default)]
    pub model: Option<String>,
}

pub async fn download_model(
    State(st): State<Arc<AppState>>,
    _a: AdminAuth,
    body: Option<Json<ModelDownloadReq>>,
) -> std::result::Result<impl IntoResponse, ApiError> {
    let want = body
        .and_then(|Json(b)| b.model.clone())
        .unwrap_or_else(|| st.inference_model.clone());
    // resolve-or-create the provisioner for the requested model
    let p = {
        let mut map = st.model_provisioners.lock().unwrap();
        if let Some(p) = map.get(&want) {
            p.clone()
        } else {
            let spec = ragnarok_inference::model_spec(&want)
                .ok_or_else(|| Error::InvalidInput(format!("unknown model '{want}'")))?;
            let dir = st
                .models_dir
                .as_ref()
                .map(|d| d.join(spec.id))
                .ok_or_else(|| Error::InvalidInput("no models dir configured".into()))?;
            let p = ragnarok_inference::Provisioner::for_model(
                spec,
                dir,
                st.model_url.clone(),
                st.model_sha256.clone(),
            );
            map.insert(want.clone(), p.clone());
            p
        }
    };
    Ok(Json(spawn_download(
        &p,
        &st.events,
        st.cancel.child_token(),
    )?))
}

/// `POST /api/v1/inference/reranker/download` — same for the pinned
/// `bge-reranker-base` cross-encoder used by the post-RRF rerank stage.
pub async fn download_reranker(
    State(st): State<Arc<AppState>>,
    _a: AdminAuth,
) -> std::result::Result<impl IntoResponse, ApiError> {
    let p = st
        .reranker_provisioner
        .clone()
        .ok_or_else(|| Error::InvalidInput("no provisioner configured".into()))?;
    Ok(Json(spawn_download(
        &p,
        &st.events,
        st.cancel.child_token(),
    )?))
}

/// `PUT /api/v1/inference` — persist a backend choice
/// (`hashing`|`onnx`|`remote`), remote-provider fields and/or the
/// rerank toggle to the daemon config file (admin). All activate on the
/// next restart — embeddings are model-specific, a hot-swap would
/// corrupt the index. The remote API key goes to the server-side
/// `remote_embed_key` runtime setting, never the config file.
#[derive(Debug, Deserialize)]
pub struct InferencePut {
    #[serde(default)]
    pub backend: Option<ragnarok_core::InferenceBackend>,
    #[serde(default)]
    pub rerank: Option<bool>,
    /// Embedding model id — persisted like backend, activates on restart
    /// (different dense dim → the store must be reindexed).
    #[serde(default)]
    pub model: Option<String>,
    /// Remote-provider base URL (`POST {url}/embeddings`) — `null`
    /// leaves the OpenAI default.
    #[serde(default)]
    pub remote_url: Option<String>,
    /// Remote embedding model name (required when backend = remote).
    #[serde(default)]
    pub remote_model: Option<String>,
    /// Optional `dimensions` request parameter (OpenAI v3 models).
    #[serde(default)]
    pub remote_dimensions: Option<usize>,
    /// Remote API key — non-empty overwrites the server-side
    /// `remote_embed_key` runtime setting; empty keeps the stored one.
    /// The key never appears in GET responses (only a `…last4` mask).
    #[serde(default)]
    pub remote_api_key: Option<String>,
    /// Prepended to query texts before remote embedding.
    #[serde(default)]
    pub remote_query_prefix: Option<String>,
    /// Prepended to document texts before remote embedding.
    #[serde(default)]
    pub remote_document_prefix: Option<String>,
}

pub async fn put_inference(
    State(st): State<Arc<AppState>>,
    _a: AdminAuth,
    Json(req): Json<InferencePut>,
) -> std::result::Result<impl IntoResponse, ApiError> {
    if req.backend == Some(ragnarok_core::InferenceBackend::Onnx)
        && !ragnarok_inference::ONNX_COMPILED
    {
        return Err(Error::InvalidInput(
            "binary built without `onnx` — rebuild with --features onnx".into(),
        )
        .into());
    }
    if req.rerank == Some(true) && !ragnarok_inference::ONNX_COMPILED {
        return Err(Error::InvalidInput(
            "reranker needs the `onnx` feature — rebuild with --features onnx".into(),
        )
        .into());
    }
    let path = st
        .config_path
        .clone()
        .ok_or_else(|| Error::InvalidInput("no config file in use".into()))?;
    let mut cfg = ragnarok_core::RagnarokConfig::load_or_default(&path)?;
    if let Some(m) = &req.model {
        if ragnarok_inference::model_spec(m).is_none() {
            return Err(Error::InvalidInput(format!("unknown model '{m}'")).into());
        }
        cfg.inference.model = m.clone();
    }
    if let Some(b) = req.backend {
        if b == ragnarok_core::InferenceBackend::Remote
            && req.remote_model.is_none()
            && cfg.inference.remote_model.is_none()
        {
            return Err(Error::InvalidInput(
                "backend = remote needs a remoteModel (e.g. text-embedding-3-small)".into(),
            )
            .into());
        }
        cfg.inference.backend = b;
    }
    if let Some(u) = &req.remote_url {
        // empty URL restores the OpenAI default
        cfg.inference.remote_url =
            Some(u.trim().trim_end_matches('/').to_owned()).filter(|v| !v.is_empty());
    }
    if let Some(m) = &req.remote_model {
        // empty keeps the configured model — `backend = remote` needs one
        if !m.trim().is_empty() {
            cfg.inference.remote_model = Some(m.trim().to_owned());
        }
    }
    if let Some(d) = req.remote_dimensions {
        cfg.inference.remote_dimensions = (d > 0).then_some(d);
    }
    if let Some(p) = &req.remote_query_prefix {
        cfg.inference.remote_query_prefix = Some(p.clone()).filter(|v| !v.is_empty());
    }
    if let Some(p) = &req.remote_document_prefix {
        cfg.inference.remote_document_prefix = Some(p.clone()).filter(|v| !v.is_empty());
    }
    if let Some(k) = &req.remote_api_key {
        let k = k.trim();
        if !k.is_empty() {
            // server-side only — masked …last4 in every GET response
            st.engine.meta.set_setting("remote_embed_key", k).await?;
        }
    }
    if let Some(r) = req.rerank {
        cfg.inference.rerank = r;
    }
    cfg.save(&path)?;
    // `auto` resolves against the live provisioner — compare the
    // *effective* backend, not the literal config value
    let effective = |b: ragnarok_core::InferenceBackend| match b {
        ragnarok_core::InferenceBackend::Auto => {
            if ragnarok_inference::ONNX_COMPILED
                && st
                    .provisioner
                    .as_ref()
                    .is_some_and(|p| ragnarok_inference::Provisioner::ready_in(p.dir()))
            {
                ragnarok_core::InferenceBackend::Onnx
            } else {
                ragnarok_core::InferenceBackend::Hashing
            }
        }
        b => b,
    };
    Ok(Json(serde_json::json!({
        "ok": true,
        "backend": cfg.inference.backend,
        "rerank": cfg.inference.rerank,
        "model": cfg.inference.model,
        "needsRestart": req.backend.is_some_and(|b| effective(b) != st.inference_backend)
            || req.rerank.is_some_and(|r| r != st.inference_rerank)
            || req.model.as_deref().is_some_and(|m| m != st.inference_model)
            // remote settings only bind at boot — any change restarts
            || req.remote_url.is_some()
            || req.remote_model.is_some()
            || req.remote_dimensions.is_some()
            || req.remote_api_key.as_ref().is_some_and(|k| !k.trim().is_empty())
            || req.remote_query_prefix.is_some()
            || req.remote_document_prefix.is_some(),
    })))
}

/// `GET /api/v1/documents/{document_id}/stream`
///
/// Streams the raw document bytes: from the filesystem for FS sources,
/// from the metadata blob table for virtual documents (IMAP messages).
/// Out-of-scope documents answer 404 — the id must not leak existence.
pub async fn stream_document(
    State(st): State<Arc<AppState>>,
    auth: SessionAuth,
    Path(id): Path<String>,
) -> std::result::Result<impl IntoResponse, ApiError> {
    let doc_id: DocumentId = id
        .parse()
        .map_err(|_| Error::InvalidInput(format!("bad document id: {id}")))?;
    let perm =
        effective_search_scope(&st.engine.meta, &auth.0, auth.1.as_deref(), None, None).await?;
    if !perm.allows(&doc_id.to_string()) {
        return Err(Error::DocumentNotFound(id).into());
    }
    let rec = st
        .engine
        .meta
        .get_document(doc_id)
        .await?
        .ok_or_else(|| Error::DocumentNotFound(id.clone()))?;

    // `parent#att:{name}` children store no bytes — the container is
    // re-fetched and re-parsed on demand so huge attachments never sit
    // in our database.
    if let Some((parent_path, att_name)) = rec.path.split_once("#att:") {
        let parent = st
            .engine
            .meta
            .get_document_by_path(&rec.source_id, parent_path)
            .await?
            .ok_or_else(|| Error::DocumentNotFound(id.clone()))?;
        // the parent may itself be a `#msg:` child — resolve its bytes
        // through the mbox container recursively
        let parent_bytes = member_bytes(&st, &parent).await?;
        // `#msg:` parents carry no extension — parse them as email
        let parse_path = if parent_path.contains("#msg:") {
            format!("{parent_path}.eml")
        } else {
            parent_path.to_string()
        };
        let parsed = st
            .pipeline
            .parse_bytes(std::path::Path::new(&parse_path), &parent_bytes)
            .map_err(|_| Error::DocumentNotFound(id.clone()))?;
        let att = parsed
            .attachments
            .into_iter()
            .find(|a| a.filename == att_name)
            .ok_or_else(|| Error::DocumentNotFound(id.clone()))?;
        let mime = if att.mime.is_empty() {
            mime_for_path(&att.filename)
        } else {
            att.mime
        };
        return Ok(stream_response(&inline_mime(&mime), att.bytes));
    }

    // `parent#msg:{n}` mbox-message children (R3.8) store no bytes —
    // re-split the container on demand, same lazy pattern as `#att:`.
    if let Some((mbox_path, rest)) = rec.path.split_once("#msg:") {
        let idx: usize = rest
            .split('#')
            .next()
            .unwrap_or("")
            .parse()
            .map_err(|_| Error::DocumentNotFound(id.clone()))?;
        let mbox_rec = st
            .engine
            .meta
            .get_document_by_path(&rec.source_id, mbox_path)
            .await?
            .ok_or_else(|| Error::DocumentNotFound(id.clone()))?;
        let (_mime, mbox_bytes) = fetch_document_bytes(&st, &mbox_rec).await?;
        let msg = ragnarok_crawler::mbox::split(&mbox_bytes)
            .into_iter()
            .find(|m| m.index == idx)
            .ok_or_else(|| Error::DocumentNotFound(id.clone()))?;
        return Ok(stream_response(&inline_mime("message/rfc822"), msg.bytes));
    }

    let (mime, bytes) = fetch_document_bytes(&st, &rec).await?;
    Ok(stream_response(&inline_mime(&mime), bytes))
}

/// Byte resolution for container children that own no storage: `#msg:`
/// members come out of the mbox split, `#att:` members out of a
/// re-parse of their parent (which may itself be a `#msg:` child).
async fn member_bytes(
    st: &AppState,
    rec: &ragnarok_core::model::DocumentRecord,
) -> std::result::Result<Vec<u8>, ApiError> {
    if rec.path.contains("#msg:") {
        // resolve through the mbox container (the `#msg:` stream branch
        // in stream_document does the same lookup)
        if let Some((mbox_path, rest)) = rec.path.split_once("#msg:") {
            let idx: usize = rest
                .split('#')
                .next()
                .unwrap_or("")
                .parse()
                .map_err(|_| Error::DocumentNotFound(rec.id.to_string()))?;
            let mbox_rec = st
                .engine
                .meta
                .get_document_by_path(&rec.source_id, mbox_path)
                .await?
                .ok_or_else(|| Error::DocumentNotFound(rec.id.to_string()))?;
            let (_m, mbox_bytes) = fetch_document_bytes(st, &mbox_rec).await?;
            return ragnarok_crawler::mbox::split(&mbox_bytes)
                .into_iter()
                .find(|m| m.index == idx)
                .map(|m| m.bytes)
                .ok_or_else(|| Error::DocumentNotFound(rec.id.to_string()).into());
        }
    }
    fetch_document_bytes(st, rec).await.map(|(_m, b)| b)
}

/// Three-tier byte resolution shared by `stream_document` and `#att:`
/// parent lookups: metadata blob → filesystem → remote on-demand fetch.
async fn fetch_document_bytes(
    st: &AppState,
    rec: &ragnarok_core::model::DocumentRecord,
) -> std::result::Result<(String, Vec<u8>), ApiError> {
    if let Some(blob) = st.engine.meta.get_blob(rec.id).await? {
        return Ok((mime_for_path(&rec.path), blob));
    }
    let p = std::path::Path::new(&rec.path);
    match tokio::fs::read(p).await {
        Ok(b) => Ok((mime_for_path(&rec.path), b)),
        Err(e) if e.kind() != std::io::ErrorKind::NotFound => Err(Error::Io(e).into()),
        Err(_) => {
            // Not on disk — remote sources serve originals on demand.
            let src = st
                .engine
                .meta
                .list_sources()
                .await?
                .into_iter()
                .find(|s| s.id == rec.source_id)
                .ok_or_else(|| Error::DocumentNotFound(rec.id.to_string()))?;
            let (bytes, remote_mime) = ragnarok_crawler::remote::fetch_for_record(&src.config, rec)
                .await
                .map_err(|e| match e {
                    Error::Config(_) | Error::Internal(_) => {
                        Error::DocumentNotFound(rec.id.to_string())
                    }
                    other => other,
                })?;
            Ok((remote_mime, bytes))
        }
    }
}

/// Response builder for raw document streams — the sandbox CSP
/// opaque-origins the document so a stored page cannot run script in
/// the app origin (it would read the session token).
fn stream_response(mime: &str, bytes: Vec<u8>) -> axum::response::Response {
    (
        [
            (header::CONTENT_TYPE, mime.to_string()),
            (header::CONTENT_DISPOSITION, "inline".to_string()),
            (header::CONTENT_SECURITY_POLICY, "sandbox".to_string()),
            (header::X_CONTENT_TYPE_OPTIONS, "nosniff".to_string()),
        ],
        bytes,
    )
        .into_response()
}

fn mime_for_path(path: &str) -> String {
    let clean = path.split('?').next().unwrap_or(path);
    // virtual imap://…/N.eml paths resolve through the extension as well
    mime_guess::from_path(clean)
        .first_or_octet_stream()
        .to_string()
}

/// Adjusts a fetched/guessed mime for inline display: browsers cannot
/// render `message/rfc822` (blank iframe) and guess Latin-1 for bare
/// `text/*` — mails show their raw source as text, UTF-8 text keeps its
/// encoding.
fn inline_mime(mime: &str) -> String {
    let base = mime.split(';').next().unwrap_or(mime).trim();
    match base {
        "message/rfc822" | "application/vnd.ms-outlook" => "text/plain; charset=utf-8".to_string(),
        b if b.starts_with("text/") && !mime.contains("charset") => {
            format!("{b}; charset=utf-8")
        }
        _ => mime.to_string(),
    }
}

/// SPA handler: embedded assets with `index.html` fallback for client
/// routes.
pub async fn spa(Path(path): Path<String>) -> impl IntoResponse {
    serve_asset(&path)
}

pub async fn spa_root() -> impl IntoResponse {
    serve_asset("")
}

fn serve_asset(path: &str) -> Response {
    if let Some((bytes, mime)) = ragnarok_ui::asset(path) {
        return ([(header::CONTENT_TYPE, mime)], bytes).into_response();
    }
    match ragnarok_ui::index() {
        Some((bytes, mime)) => ([(header::CONTENT_TYPE, mime)], bytes).into_response(),
        None => StatusCode::NOT_FOUND.into_response(),
    }
}

#[cfg(test)]
mod tests {
    use super::inline_mime;

    #[test]
    fn inline_mime_adjusts_for_display() {
        assert_eq!(inline_mime("message/rfc822"), "text/plain; charset=utf-8");
        assert_eq!(
            inline_mime("application/vnd.ms-outlook"),
            "text/plain; charset=utf-8"
        );
        assert_eq!(inline_mime("text/markdown"), "text/markdown; charset=utf-8");
        assert_eq!(
            inline_mime("text/plain; charset=latin-1"),
            "text/plain; charset=latin-1"
        );
        assert_eq!(inline_mime("application/pdf"), "application/pdf");
    }
}

#[cfg(test)]
mod context_tests {
    use crate::tests::*;
    use axum::http::StatusCode;
    use serde_json::json;

    #[tokio::test]
    async fn document_context_window_and_bounds() {
        let dir = tempfile::tempdir().unwrap();
        let (st, app, cancel) = app(dir.path()).await;
        // long doc → several chunks
        let text = (0..400).map(|i| format!("Absatz {i} lorem ipsum dolor sit amet consectetur adipiscing elit sed do eiusmod")).collect::<Vec<_>>().join("\n\n");
        st.pipeline
            .ingest_virtual(
                &ragnarok_core::SourceId::from("s1"),
                "/docs/long.txt",
                text.as_bytes(),
            )
            .await
            .unwrap();
        let docs = st
            .engine
            .meta
            .list_documents_filtered(&ragnarok_store::metadata::DocumentListFilter {
                source_id: None,
                doc_type: None,
                query: Some("/docs/long.txt"),
                sort: "indexed_at",
                desc: true,
            })
            .await
            .unwrap();
        let id = docs[0].id.to_string();
        let n = docs[0].chunk_count as usize;
        assert!(n >= 3, "need ≥3 chunks, got {n}");

        // center window
        let (code, v) = get_auth(
            &app,
            &format!("/api/v1/documents/{id}/context?chunk=1&before=1&after=1"),
            TEST_BEARER,
        )
        .await;
        assert_eq!(code, StatusCode::OK);
        let idx: Vec<u64> = v["chunks"]
            .as_array()
            .unwrap()
            .iter()
            .map(|c| c["chunkIndex"].as_u64().unwrap())
            .collect();
        assert_eq!(idx, vec![0, 1, 2]);
        assert!(v["stitched"].as_str().unwrap().len() > 10);

        // boundary clamp: chunk=0 before=5 → starts at 0
        let (_c, v) = get_auth(
            &app,
            &format!("/api/v1/documents/{id}/context?chunk=0&before=5&after=0"),
            TEST_BEARER,
        )
        .await;
        let idx: Vec<u64> = v["chunks"]
            .as_array()
            .unwrap()
            .iter()
            .map(|c| c["chunkIndex"].as_u64().unwrap())
            .collect();
        assert_eq!(idx, vec![0]);

        // missing chunk param → 400
        let (code, _) = get_auth(
            &app,
            &format!("/api/v1/documents/{id}/context"),
            TEST_BEARER,
        )
        .await;
        assert_eq!(code, StatusCode::BAD_REQUEST);

        // out-of-scope user → 404
        let max = make_session(&st, "u-ctx", "user").await;
        st.engine
            .meta
            .create_filter("fx", "nix", Some("u-ctx"), r#"{"path": "/nowhere/*"}"#)
            .await
            .unwrap();
        st.engine
            .meta
            .set_grants("u-ctx", &[("fx".into(), "allow".into())])
            .await
            .unwrap();
        let (code, _) = get_auth(
            &app,
            &format!("/api/v1/documents/{id}/context?chunk=0"),
            &max,
        )
        .await;
        assert_eq!(code, StatusCode::NOT_FOUND);
        let _ = json!(v);
        cancel.cancel();
    }
}

/// `GET /api/v1/audit?action=&actor=&limit=&offset=` — admin audit view.
pub async fn audit_list(
    State(st): State<Arc<AppState>>,
    _a: AdminAuth,
    axum::extract::Query(q): axum::extract::Query<std::collections::HashMap<String, String>>,
) -> std::result::Result<impl IntoResponse, ApiError> {
    let limit: usize = q
        .get("limit")
        .and_then(|v| v.parse().ok())
        .unwrap_or(100)
        .min(500);
    let offset: usize = q.get("offset").and_then(|v| v.parse().ok()).unwrap_or(0);
    let (rows, total) = st
        .engine
        .meta
        .audit_list(
            q.get("action").map(String::as_str),
            q.get("actor").map(String::as_str),
            limit,
            offset,
        )
        .await?;
    Ok(Json(serde_json::json!({"rows": rows, "total": total})))
}

#[cfg(test)]
mod audit_tests {
    use crate::tests::*;
    use axum::http::StatusCode;
    use serde_json::json;
    use tower::ServiceExt;

    #[tokio::test]
    async fn audit_records_actor_action_and_paginates() {
        let dir = tempfile::tempdir().unwrap();
        let (st, app, cancel) = app(dir.path()).await;
        index_test_doc(&st, "/docs/aud.md", "audit probe").await;

        // failed login → recorded
        let _ = post(
            &app,
            "/api/v1/auth/login",
            json!({"username": "tester", "password": "wrong"}),
        )
        .await;
        // search → recorded
        let _ = post(&app, "/api/v1/search", json!({"query": "probe"})).await;
        // settings PUT → recorded
        let (_c, rt) = get_auth(&app, "/api/v1/settings/runtime", TEST_BEARER).await;
        let _ = app
            .clone()
            .oneshot(
                axum::http::Request::put("/api/v1/settings/runtime")
                    .header("content-type", "application/json")
                    .header("authorization", TEST_BEARER)
                    .body(axum::body::Body::from(rt.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();

        let (code, v) = get_auth(&app, "/api/v1/audit", TEST_BEARER).await;
        assert_eq!(code, StatusCode::OK);
        let rows = v["rows"].as_array().unwrap();
        let actions: Vec<&str> = rows.iter().filter_map(|r| r["action"].as_str()).collect();
        assert!(actions.contains(&"login.failed"), "{actions:?}");
        assert!(actions.contains(&"search"), "{actions:?}");
        assert!(actions.contains(&"settings.runtime"), "{actions:?}");
        let search_row = rows.iter().find(|r| r["action"] == "search").unwrap();
        assert_eq!(search_row["actor"], "tester");
        assert_eq!(search_row["actorKind"], "session");
        assert!(search_row["detail"].as_str().unwrap().contains("probe"));

        // filter + pagination
        let (_c, v) = get_auth(&app, "/api/v1/audit?action=search&limit=1", TEST_BEARER).await;
        assert_eq!(v["rows"].as_array().unwrap().len(), 1);
        assert_eq!(v["rows"][0]["action"], "search");

        // non-admin → 403
        let max = make_session(&st, "u-aud", "user").await;
        let (code, _) = get_auth(&app, "/api/v1/audit", &max).await;
        assert_eq!(code, StatusCode::FORBIDDEN);
        cancel.cancel();
    }
}

/// HyDE: ask the configured chat provider for a short hypothetical
/// answer, return it for query augmentation. `None` when no provider is
/// configured or the call fails — HyDE must never break search.
async fn hyde_expand(st: &AppState, query: &str) -> Option<String> {
    let s = st.engine.meta.chat_settings().await.ok()?;
    if s.base_url.trim().is_empty() || s.model.trim().is_empty() {
        return None;
    }
    let body = serde_json::json!({
        "model": s.model,
        "messages": [
            {"role": "system", "content": "Beantworte die Frage mit einem kurzen fiktiven Dokumentabsatz (max 80 Wörter)."},
            {"role": "user", "content": query},
        ],
        "max_tokens": 160,
        "stream": false,
    });
    let resp = reqwest::Client::new()
        .post(format!(
            "{}/chat/completions",
            s.base_url.trim_end_matches('/')
        ))
        .bearer_auth(&s.api_key)
        .json(&body)
        .timeout(std::time::Duration::from_secs(30))
        .send()
        .await
        .ok()?;
    if !resp.status().is_success() {
        return None;
    }
    let v: serde_json::Value = resp.json().await.ok()?;
    v["choices"][0]["message"]["content"]
        .as_str()
        .map(str::trim)
        .filter(|t| !t.is_empty())
        .map(str::to_owned)
}

/// `GET /healthz` — unauthenticated liveness probe for reverse proxies and
/// orchestrators. Always 200 while the process serves HTTP.
pub async fn healthz() -> impl IntoResponse {
    Json(serde_json::json!({ "status": "ok" }))
}

/// `GET /readyz` — unauthenticated readiness probe. Returns 200 once the
/// engine can serve searches: the metadata DB answers a trivial query and,
/// on the ONNX backend, the embedding model provisioner reports `Ready`.
/// Hashing/remote need no local model; the reranker falls back to hybrid
/// order while unprovisioned, so neither gates. 503 while an ONNX model
/// is still downloading or after a provisioning failure.
pub async fn readyz(State(st): State<Arc<AppState>>) -> impl IntoResponse {
    let db_ok = st.engine.stats().await.is_ok();
    let state_of = |p: &Option<Arc<ragnarok_inference::Provisioner>>| {
        p.as_ref().map(|p| p.status().read().unwrap().state)
    };
    // Only the ONNX backend gates readiness on the embedding model —
    // hashing needs no files and remote calls out over HTTP, so a fresh
    // install on either must report ready without a model download.
    // The reranker never gates: `inference.rerank` defaults on, a missing
    // cross-encoder just falls back to hybrid order, and searches keep
    // working while it downloads.
    let model = state_of(&st.provisioner);
    let rerank = if st.inference_rerank {
        state_of(&st.reranker_provisioner)
    } else {
        None
    };
    let models_ready = st.inference_backend != ragnarok_core::InferenceBackend::Onnx
        || model.is_none_or(|s| matches!(s, ragnarok_inference::ModelState::Ready));
    let ready = db_ok && models_ready;
    (
        if ready {
            StatusCode::OK
        } else {
            StatusCode::SERVICE_UNAVAILABLE
        },
        Json(serde_json::json!({
            "ready": ready,
            "database": db_ok,
            "model": model.map(|s| format!("{s:?}").to_lowercase()),
            "reranker": rerank.map(|s| format!("{s:?}").to_lowercase()),
        })),
    )
}

// ------------------------------------------------------------------
// saved searches — named SearchRequest presets per user
// ------------------------------------------------------------------

/// `GET /api/v1/saved-searches` — the caller's saved searches, newest first.
pub async fn saved_list(
    State(st): State<Arc<AppState>>,
    auth: SessionAuth,
) -> std::result::Result<impl IntoResponse, ApiError> {
    let rows = st.engine.meta.list_saved_searches(&auth.0.id).await?;
    let items: Vec<serde_json::Value> = rows
        .into_iter()
        .map(|r| {
            serde_json::json!({
                "id": r.id,
                "name": r.name,
                "request": serde_json::from_str::<serde_json::Value>(&r.request_json)
                    .unwrap_or_default(),
                "createdAt": r.created_at,
            })
        })
        .collect();
    Ok(Json(serde_json::json!({ "searches": items })))
}

/// `POST /api/v1/saved-searches` — `{"name", "request"}`; upserts per
/// (owner, name). The request must deserialize as a valid `SearchRequest`.
pub async fn saved_create(
    State(st): State<Arc<AppState>>,
    auth: SessionAuth,
    Json(body): Json<serde_json::Value>,
) -> std::result::Result<impl IntoResponse, ApiError> {
    let name = body["name"]
        .as_str()
        .map(str::trim)
        .filter(|s| !s.is_empty() && s.len() <= 120)
        .ok_or_else(|| Error::InvalidInput("name required (<=120 chars)".into()))?;
    let req_val = body.get("request").cloned().unwrap_or_default();
    serde_json::from_value::<SearchRequest>(req_val.clone())
        .map_err(|e| Error::InvalidInput(format!("request is not a SearchRequest: {e}")))?;
    let id = uuid::Uuid::new_v4().to_string();
    st.engine
        .meta
        .save_search(&id, &auth.0.id, name, &req_val)
        .await?;
    audit_session(&st, &auth, "saved_search.save", Some(name), None).await;
    Ok((
        StatusCode::CREATED,
        Json(serde_json::json!({ "id": id, "name": name })),
    ))
}

/// `DELETE /api/v1/saved-searches/{id}` — owner-scoped.
pub async fn saved_delete(
    State(st): State<Arc<AppState>>,
    auth: SessionAuth,
    Path(id): Path<String>,
) -> std::result::Result<impl IntoResponse, ApiError> {
    if !st.engine.meta.delete_saved_search(&id, &auth.0.id).await? {
        return Err(Error::InvalidInput(format!("saved search {id} not found")).into());
    }
    audit_session(&st, &auth, "saved_search.delete", Some(&id), None).await;
    Ok(Json(serde_json::json!({ "deleted": id })))
}

/// `POST /api/v1/saved-searches/{id}/run` — executes the stored request
/// under the *caller's* scope (not the owner's): running a shared link
/// can never leak documents the caller may not see.
pub async fn saved_run(
    State(st): State<Arc<AppState>>,
    auth: SessionAuth,
    Path(id): Path<String>,
) -> std::result::Result<impl IntoResponse, ApiError> {
    let row = st
        .engine
        .meta
        .get_saved_search(&id, &auth.0.id)
        .await?
        .ok_or_else(|| Error::InvalidInput(format!("saved search {id} not found")))?;
    let req: SearchRequest = serde_json::from_str(&row.request_json)
        .map_err(|e| Error::Internal(format!("stored search {id} corrupt: {e}")))?;
    Ok(Json(run_search(&st, &auth, req).await?))
}
