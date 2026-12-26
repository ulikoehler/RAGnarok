//! Admin backup endpoints — consistent snapshots of the whole metadata
//! database (documents, chunks, blobs, users, sessions, chat state,
//! filters/grants, audit log) plus list/download/delete management.
//!
//! Two file formats, chosen by the active metadata backend:
//! - **sqlite** (`*.db`): `VACUUM INTO` — a byte-identical sqlite image.
//!   Transitional until epic S9 removes the backend; restored by
//!   replacing the database file while the daemon is stopped.
//! - **postgres** (`*.pgdump.gz`): application-side portable dump —
//!   gzip JSONL of every user table from one repeatable-read
//!   transaction (see `ragnarok_store::pgbackup`). Restored via
//!   `ragnarok restore-backup`.
//!
//! The vector store is intentionally excluded in both cases: it is a
//! derived index, rebuilt from the indexed content via a reindex.

use crate::auth::AdminAuth;
use crate::routes::{audit_admin, ApiError};
use crate::state::AppState;
use axum::body::Body;
use axum::extract::{Path, State};
use axum::http::{header, StatusCode};
use axum::response::IntoResponse;
use axum::Json;
use ragnarok_store::MetadataStore;
use std::path::PathBuf;
use std::sync::Arc;

const PREFIX: &str = "ragnarok-backup-";

/// Backup file extension for the active metadata backend.
fn backup_ext(st: &AppState) -> &'static str {
    match &*st.engine.meta {
        MetadataStore::Postgres(_) => ".pgdump.gz",
        MetadataStore::Sqlite(_) => ".db",
    }
}

fn backups_dir(st: &AppState) -> PathBuf {
    if st.data_dir.as_os_str().is_empty() {
        // bare test harnesses without with_data_dir: keep the old
        // db-adjacent location
        return st
            .engine
            .meta
            .path()
            .parent()
            .map(std::path::Path::to_path_buf)
            .unwrap_or_else(|| PathBuf::from("."))
            .join("backups");
    }
    st.data_dir.join("backups")
}

/// Validate a client-supplied backup filename: only files we created,
/// no path traversal.
fn safe_name(name: &str) -> Result<String, ApiError> {
    let known_ext = name.ends_with(".db") || name.ends_with(".pgdump.gz");
    if name.starts_with(PREFIX) && known_ext && !name.contains(['/', '\\']) && !name.contains("..") {
        Ok(name.to_owned())
    } else {
        Err(ragnarok_core::Error::InvalidInput(format!("invalid backup name {name:?}")).into())
    }
}

fn is_backup_name(name: &str) -> bool {
    name.starts_with(PREFIX) && (name.ends_with(".db") || name.ends_with(".pgdump.gz"))
}

fn entry(dir: &std::path::Path, name: &str) -> Option<serde_json::Value> {
    let md = std::fs::metadata(dir.join(name)).ok()?;
    Some(serde_json::json!({
        "name": name,
        "bytes": md.len(),
        "modified": md.modified().ok()
            .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
            .map(|d| d.as_secs() as i64),
    }))
}

/// `POST /api/v1/admin/backup` — snapshot the database to
/// `<data_dir>/backups/ragnarok-backup-<unix_ts>.<ext>` and return its info.
pub async fn create(
    State(st): State<Arc<AppState>>,
    a: AdminAuth,
) -> Result<impl IntoResponse, ApiError> {
    // sqlite `:memory:` has no file to VACUUM INTO; postgres always works
    if matches!(&*st.engine.meta, MetadataStore::Sqlite(_))
        && st.engine.meta.path().as_os_str() == ":memory:"
    {
        return Err(ragnarok_core::Error::InvalidInput(
            "backup requires a file-backed database".into(),
        )
        .into());
    }
    let dir = backups_dir(&st);
    let ts = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();
    let name = format!("{PREFIX}{ts}{}", backup_ext(&st));
    let dest = dir.join(&name);
    st.engine.meta.backup_to(&dest).await?;
    let bytes = std::fs::metadata(&dest).map(|m| m.len()).unwrap_or(0);
    audit_admin(&st, &a, "backup.create", Some(&name), None).await;
    Ok((
        StatusCode::CREATED,
        Json(serde_json::json!({ "name": name, "bytes": bytes })),
    ))
}

/// `GET /api/v1/admin/backups` — newest first.
pub async fn list(
    State(st): State<Arc<AppState>>,
    _a: AdminAuth,
) -> Result<impl IntoResponse, ApiError> {
    let dir = backups_dir(&st);
    let mut items: Vec<serde_json::Value> = Vec::new();
    if let Ok(rd) = std::fs::read_dir(&dir) {
        for e in rd.flatten() {
            if let Some(name) = e.file_name().to_str() {
                if is_backup_name(name) {
                    if let Some(v) = entry(&dir, name) {
                        items.push(v);
                    }
                }
            }
        }
    }
    items.sort_by(|a, b| b["name"].as_str().cmp(&a["name"].as_str()));
    Ok(Json(serde_json::json!({ "backups": items })))
}

/// `GET /api/v1/admin/backups/{name}` — download one snapshot file.
pub async fn download(
    State(st): State<Arc<AppState>>,
    Path(name): Path<String>,
    _a: AdminAuth,
) -> Result<impl IntoResponse, ApiError> {
    let name = safe_name(&name)?;
    let path = backups_dir(&st).join(&name);
    if !path.exists() {
        return Err(ragnarok_core::Error::InvalidInput(format!("backup {name} not found")).into());
    }
    let file = tokio::fs::File::open(&path)
        .await
        .map_err(ragnarok_core::Error::from)?;
    let stream = tokio_util::io::ReaderStream::new(file);
    Ok((
        StatusCode::OK,
        [
            (header::CONTENT_TYPE, "application/octet-stream".to_owned()),
            (
                header::CONTENT_DISPOSITION,
                format!("attachment; filename=\"{name}\""),
            ),
        ],
        Body::from_stream(stream),
    ))
}

/// `DELETE /api/v1/admin/backups/{name}` — remove a snapshot file.
pub async fn delete(
    State(st): State<Arc<AppState>>,
    Path(name): Path<String>,
    a: AdminAuth,
) -> Result<impl IntoResponse, ApiError> {
    let name = safe_name(&name)?;
    let path = backups_dir(&st).join(&name);
    if !path.exists() {
        return Err(ragnarok_core::Error::InvalidInput(format!("backup {name} not found")).into());
    }
    std::fs::remove_file(&path).map_err(ragnarok_core::Error::from)?;
    audit_admin(&st, &a, "backup.delete", Some(&name), None).await;
    Ok(Json(serde_json::json!({ "deleted": name })))
}
