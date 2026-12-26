//! Admin backup endpoints — consistent snapshots of the whole metadata
//! database (documents, chunks, blobs, users, sessions, chat state,
//! filters/grants, api keys, audit log, saved searches, settings) plus
//! list/download/delete management.
//!
//! Postgres is the only metadata backend since S9: snapshots are
//! `ragnarok-backup-<ts>.pgdump.gz` — the application-side portable
//! dump from `ragnarok_store::pgbackup` (gzip JSONL of every user table
//! inside one repeatable-read transaction). Restore via
//! `ragnarok restore-backup`.
//!
//! The vector store is intentionally excluded: it is a derived index,
//! rebuilt from the indexed content via a reindex.

use crate::auth::AdminAuth;
use crate::routes::{audit_admin, ApiError};
use crate::state::AppState;
use axum::body::Body;
use axum::extract::{Path, State};
use axum::http::{header, StatusCode};
use axum::response::IntoResponse;
use axum::Json;
use std::path::PathBuf;
use std::sync::Arc;

const PREFIX: &str = "ragnarok-backup-";
const EXTS: [&str; 2] = [".pgdump.gz", ".db"]; // .db: pre-S9 files may still exist

fn backups_dir(st: &AppState) -> PathBuf {
    if st.data_dir.as_os_str().is_empty() {
        // bare test harnesses without with_data_dir
        return PathBuf::from("backups");
    }
    st.data_dir.join("backups")
}

/// Validate a client-supplied backup filename: only files we created,
/// no path traversal.
fn safe_name(name: &str) -> Result<String, ApiError> {
    let known_ext = EXTS.iter().any(|e| name.ends_with(e));
    if name.starts_with(PREFIX) && known_ext && !name.contains(['/', '\\']) && !name.contains("..")
    {
        Ok(name.to_owned())
    } else {
        Err(ragnarok_core::Error::InvalidInput(format!("invalid backup name {name:?}")).into())
    }
}

fn is_backup_name(name: &str) -> bool {
    name.starts_with(PREFIX) && EXTS.iter().any(|e| name.ends_with(e))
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
/// `<data_dir>/backups/ragnarok-backup-<unix_ts>.pgdump.gz` and return
/// its info.
pub async fn create(
    State(st): State<Arc<AppState>>,
    a: AdminAuth,
) -> Result<impl IntoResponse, ApiError> {
    let dir = backups_dir(&st);
    let ts = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();
    let name = format!("{PREFIX}{ts}.pgdump.gz");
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
