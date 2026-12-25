//! Multi-user authentication and authorization.
//!
//! * Passwords are hashed with **argon2id** (PHC string) — the hash never
//!   leaves [`SqliteMetadataDb`]; `UserRow` carries no secret material.
//! * Sessions are opaque bearer tokens (`Authorization: Bearer …` or a
//!   `?token=` query param for transports that cannot set headers, i.e.
//!   WebSocket/EventSource) with sliding expiry.
//! * [`SessionAuth`] is an axum extractor: every protected route declares
//!   it as a parameter and gets the resolved [`UserRow`]. [`AdminAuth`]
//!   additionally requires `role == "admin"`.
//! * [`bootstrap_admin`] creates the first admin on an empty user table —
//!   password from `RAGNAROK_ADMIN_PASSWORD` or a generated one logged once.

use crate::state::AppState;
use axum::extract::{FromRequestParts, Query, State};
use axum::http::request::Parts;
use axum::http::{header, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::Json;
use ragnarok_core::{Error, Result};
use ragnarok_store::metadata::UserRow;
use ragnarok_store::MetadataStore;
use serde::{Deserialize, Serialize};
use std::sync::Arc;

const SESSION_TTL_SECS: i64 = 30 * 24 * 3600;

pub fn hash_password(pw: &str) -> Result<String> {
    use argon2::password_hash::{rand_core::OsRng, PasswordHasher, SaltString};
    let salt = SaltString::generate(&mut OsRng);
    argon2::Argon2::default()
        .hash_password(pw.as_bytes(), &salt)
        .map(|h| h.to_string())
        .map_err(|e| Error::Internal(format!("argon2: {e}")))
}

pub fn verify_password(hash: &str, pw: &str) -> bool {
    use argon2::password_hash::{PasswordHash, PasswordVerifier};
    let Ok(parsed) = PasswordHash::new(hash) else {
        return false;
    };
    argon2::Argon2::default()
        .verify_password(pw.as_bytes(), &parsed)
        .is_ok()
}

fn new_token() -> String {
    use rand::RngCore;
    let mut b = [0u8; 32];
    rand::thread_rng().fill_bytes(&mut b);
    hex::encode(b)
}

/// First-boot: with zero users, create `admin` so the daemon is usable.
/// `RAGNAROK_ADMIN_PASSWORD` wins; otherwise a random password is
/// generated and logged exactly once.
pub async fn bootstrap_admin(meta: &MetadataStore) -> Result<()> {
    if meta.user_count().await? > 0 {
        return Ok(());
    }
    let password = std::env::var("RAGNAROK_ADMIN_PASSWORD").unwrap_or_else(|_| {
        use rand::RngCore;
        let mut b = [0u8; 12];
        rand::thread_rng().fill_bytes(&mut b);
        hex::encode(b)
    });
    let from_env = std::env::var("RAGNAROK_ADMIN_PASSWORD").is_ok();
    meta.create_user(
        &uuid::Uuid::new_v4().to_string(),
        "admin",
        &hash_password(&password)?,
        "admin",
    )
    .await?;
    if from_env {
        tracing::info!("bootstrap admin 'admin' created (password from RAGNAROK_ADMIN_PASSWORD)");
    } else {
        tracing::warn!(password = %password, "bootstrap admin 'admin' created — store this password, it is shown once");
        eprintln!("BOOTSTRAP admin password: {password}");
    }
    Ok(())
}

// ------------------------------------------------------------------
// extractors
// ------------------------------------------------------------------

/// Authenticated user, resolved from `Authorization: Bearer <token>` or
/// a `?token=` query parameter (WS/SSE transports). Field 1 carries the
/// API-key-bound scope JSON (`ragk_…` keys only) — handlers intersect it
/// with the user's own grants, so a key can narrow, never widen.
#[derive(Debug, Clone)]
pub struct SessionAuth(pub UserRow, pub Option<String>);

impl SessionAuth {
    pub fn is_admin(&self) -> bool {
        self.0.role == "admin"
    }
}

/// Role check: `SessionAuth` + `role == "admin"`.
#[derive(Debug, Clone)]
pub struct AdminAuth(pub UserRow);

fn unauthorized() -> Response {
    (
        StatusCode::UNAUTHORIZED,
        Json(serde_json::json!({"error": "authentication required"})),
    )
        .into_response()
}

fn forbidden() -> Response {
    (
        StatusCode::FORBIDDEN,
        Json(serde_json::json!({"error": "admin role required"})),
    )
        .into_response()
}

#[derive(Deserialize)]
pub struct TokenQuery {
    pub token: Option<String>,
}

/// `Authorization: Bearer <token>` — the auth scheme is case-insensitive
/// per RFC 7235 (`bearer`, `BEARER` are equally valid).
fn bearer_token(v: &header::HeaderValue) -> Option<&str> {
    let s = v.to_str().ok()?;
    let (scheme, rest) = s.split_once(' ')?;
    scheme
        .eq_ignore_ascii_case("bearer")
        .then(|| rest.trim())
        .filter(|t| !t.is_empty())
}

fn extract_token(parts: &mut Parts) -> Option<String> {
    if let Some(v) = parts
        .headers
        .get(header::AUTHORIZATION)
        .and_then(bearer_token)
    {
        return Some(v.to_string());
    }
    // query token fallback (WebSocket/EventSource can't set headers)
    parts
        .uri
        .query()
        .and_then(|q| serde_urlencoded_simple(q).get("token").cloned())
}

fn serde_urlencoded_simple(q: &str) -> std::collections::HashMap<String, String> {
    q.split('&')
        .filter_map(|kv| kv.split_once('='))
        .map(|(k, v)| (k.to_string(), urlencoding_decode(v)))
        .collect()
}

fn urlencoding_decode(s: &str) -> String {
    let mut out = Vec::with_capacity(s.len());
    let b = s.as_bytes();
    let mut i = 0;
    while i < b.len() {
        match b[i] {
            b'%' if i + 2 < b.len() => {
                let hex = std::str::from_utf8(&b[i + 1..i + 3]).unwrap_or("");
                if let Ok(v) = u8::from_str_radix(hex, 16) {
                    out.push(v);
                    i += 3;
                } else {
                    out.push(b[i]);
                    i += 1;
                }
            }
            b'+' => {
                out.push(b' ');
                i += 1;
            }
            c => {
                out.push(c);
                i += 1;
            }
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// `ragk_` prefix marks API keys — they hash to `api_keys.key_hash`;
/// everything else is a session token.
pub const API_KEY_PREFIX: &str = "ragk_";

async fn user_for_token(state: &AppState, token: &str) -> Option<(UserRow, Option<String>)> {
    if token.starts_with(API_KEY_PREFIX) {
        state
            .engine
            .meta
            .api_key_user(&ragnarok_core::ids::content_hash(token.as_bytes()))
            .await
            .ok()
            .flatten()
    } else {
        state
            .engine
            .meta
            .session_user(token)
            .await
            .ok()
            .flatten()
            .map(|u| (u, None))
    }
}

/// Test fixture: admin user + live session; returns the bearer token.
#[cfg(test)]
pub(crate) async fn seed_test_session(state: &AppState) -> &'static str {
    const TOKEN: &str = "test-session-token";
    let meta = &state.engine.meta;
    if meta.user_by_id("u-test").await.ok().flatten().is_none() {
        meta.create_user("u-test", "tester", "x", "admin")
            .await
            .unwrap();
        meta.create_session(TOKEN, "u-test", 3600).await.unwrap();
    }
    TOKEN
}

#[allow(clippy::result_large_err)]
async fn resolve_session(
    parts: &mut Parts,
    app: &AppState,
) -> std::result::Result<(UserRow, Option<String>), Response> {
    let token = extract_token(parts).ok_or_else(unauthorized)?;
    user_for_token(app, &token).await.ok_or_else(unauthorized)
}

// The extractors must be implemented for every router state type they
// run under: the main router's `Arc<AppState>` and the chat sub-router's
// `Arc<ChatState>` (which wraps the app state).

impl FromRequestParts<Arc<AppState>> for SessionAuth {
    type Rejection = Response;

    async fn from_request_parts(
        parts: &mut Parts,
        state: &Arc<AppState>,
    ) -> std::result::Result<Self, Self::Rejection> {
        resolve_session(parts, state)
            .await
            .map(|(u, s)| SessionAuth(u, s))
    }
}

impl FromRequestParts<Arc<AppState>> for AdminAuth {
    type Rejection = Response;

    async fn from_request_parts(
        parts: &mut Parts,
        state: &Arc<AppState>,
    ) -> std::result::Result<Self, Self::Rejection> {
        let (user, _) = resolve_session(parts, state).await?;
        if user.role == "admin" {
            Ok(AdminAuth(user))
        } else {
            Err(forbidden())
        }
    }
}

impl FromRequestParts<Arc<crate::chat::ChatState>> for SessionAuth {
    type Rejection = Response;

    async fn from_request_parts(
        parts: &mut Parts,
        state: &Arc<crate::chat::ChatState>,
    ) -> std::result::Result<Self, Self::Rejection> {
        resolve_session(parts, &state.app)
            .await
            .map(|(u, s)| SessionAuth(u, s))
    }
}

impl FromRequestParts<Arc<crate::chat::ChatState>> for AdminAuth {
    type Rejection = Response;

    async fn from_request_parts(
        parts: &mut Parts,
        state: &Arc<crate::chat::ChatState>,
    ) -> std::result::Result<Self, Self::Rejection> {
        let (user, _) = resolve_session(parts, &state.app).await?;
        if user.role == "admin" {
            Ok(AdminAuth(user))
        } else {
            Err(forbidden())
        }
    }
}

// ------------------------------------------------------------------
// routes
// ------------------------------------------------------------------

#[derive(Deserialize)]
pub struct LoginReq {
    pub username: String,
    pub password: String,
}

#[derive(Serialize)]
pub struct SessionOut {
    pub token: String,
    pub user: UserRow,
}

/// `POST /api/v1/auth/login` — public.
#[allow(clippy::result_large_err)]
pub async fn login(
    State(st): State<Arc<AppState>>,
    Json(req): Json<LoginReq>,
) -> std::result::Result<impl IntoResponse, Response> {
    let Some((user, pass_hash)) = st
        .engine
        .meta
        .user_by_username(&req.username)
        .await
        .map_err(|e| crate::routes::ApiError::from(e).into_response())?
    else {
        st.engine
            .meta
            .audit(&req.username, "anonymous", "login.failed", None, None)
            .await;
        return Err(unauthorized());
    };
    if user.disabled || !verify_password(&pass_hash, &req.password) {
        st.engine
            .meta
            .audit(&req.username, "anonymous", "login.failed", None, None)
            .await;
        return Err(unauthorized());
    }
    st.engine
        .meta
        .audit(&user.username, "session", "login", None, None)
        .await;
    let token = new_token();
    st.engine
        .meta
        .create_session(&token, &user.id, SESSION_TTL_SECS)
        .await
        .map_err(|e| crate::routes::ApiError::from(e).into_response())?;
    Ok(Json(SessionOut { token, user }))
}

/// `POST /api/v1/auth/logout`
pub async fn logout(
    State(st): State<Arc<AppState>>,
    auth: SessionAuth,
    headers: axum::http::HeaderMap,
    Query(q): Query<TokenQuery>,
) -> impl IntoResponse {
    let token = headers
        .get(header::AUTHORIZATION)
        .and_then(bearer_token)
        .map(str::to_string)
        .or(q.token);
    if let Some(t) = token {
        let _ = st.engine.meta.delete_session(&t).await;
    }
    let _ = auth; // validated by the extractor already
    StatusCode::NO_CONTENT
}

/// `GET /api/v1/auth/me`
pub async fn me(auth: SessionAuth) -> Json<UserRow> {
    Json(auth.0)
}

// ------------------------------------------------------------------
// api keys — admin-managed service tokens for headless clients
// ------------------------------------------------------------------

#[derive(Deserialize)]
pub struct ApiKeyReq {
    pub name: String,
    /// Defaults to the creating admin. The key authenticates *as* this
    /// user — their grants apply, `scope` narrows further.
    pub user_id: Option<String>,
    /// Optional `ScopeFilter` JSON intersected into every request.
    pub scope: Option<serde_json::Value>,
}

/// `POST /api/v1/apikeys` — mint a service key. The raw `ragk_…` secret
/// is returned once; only its SHA-256 hash is stored.
#[allow(clippy::result_large_err)]
pub async fn create_api_key(
    State(st): State<Arc<AppState>>,
    auth: AdminAuth,
    Json(req): Json<ApiKeyReq>,
) -> std::result::Result<impl IntoResponse, Response> {
    let name = req.name.trim();
    if name.is_empty() || name.len() > 80 {
        return Err(
            crate::routes::ApiError::from(Error::InvalidInput("name: 1..80 chars".into()))
                .into_response(),
        );
    }
    let uid = req.user_id.unwrap_or_else(|| auth.0.id.clone());
    let Some(user) = st
        .engine
        .meta
        .user_by_id(&uid)
        .await
        .map_err(|e| crate::routes::ApiError::from(e).into_response())?
    else {
        return Err(crate::routes::ApiError::from(Error::InvalidInput(format!(
            "unknown user_id: {uid}"
        )))
        .into_response());
    };
    let scope_json = match req.scope {
        Some(v) => {
            // reject keys that can never be authorized — a typo'd scope
            // would silently evaluate as "nothing permitted" otherwise
            ragnarok_core::scope::ScopeFilter::from_value(&v).map_err(|e| {
                crate::routes::ApiError::from(Error::InvalidInput(format!("scope: {e}")))
                    .into_response()
            })?;
            Some(v.to_string())
        }
        None => None,
    };
    let key = format!("{}{}", API_KEY_PREFIX, new_token());
    let id = uuid::Uuid::new_v4().to_string();
    st.engine
        .meta
        .create_api_key(
            &id,
            name,
            &ragnarok_core::ids::content_hash(key.as_bytes()),
            &key[..API_KEY_PREFIX.len() + 8],
            &uid,
            scope_json.as_deref(),
        )
        .await
        .map_err(|e| crate::routes::ApiError::from(e).into_response())?;
    st.engine
        .meta
        .audit(
            &auth.0.username,
            "admin",
            "apikey.create",
            Some(&id),
            Some(&format!("{name} → {}", user.username)),
        )
        .await;
    Ok(Json(serde_json::json!({
        "id": id,
        "key": key,
        "name": name,
        "username": user.username,
    })))
}

/// `GET /api/v1/apikeys` — admin list, hashes never exposed.
#[allow(clippy::result_large_err)]
pub async fn list_api_keys(
    State(st): State<Arc<AppState>>,
    _auth: AdminAuth,
) -> std::result::Result<impl IntoResponse, Response> {
    let keys = st
        .engine
        .meta
        .list_api_keys()
        .await
        .map_err(|e| crate::routes::ApiError::from(e).into_response())?;
    Ok(Json(keys))
}

/// `DELETE /api/v1/apikeys/{id}` — revoke (hard delete).
#[allow(clippy::result_large_err)]
pub async fn delete_api_key(
    State(st): State<Arc<AppState>>,
    auth: AdminAuth,
    axum::extract::Path(id): axum::extract::Path<String>,
) -> std::result::Result<impl IntoResponse, Response> {
    if st
        .engine
        .meta
        .delete_api_key(&id)
        .await
        .map_err(|e| crate::routes::ApiError::from(e).into_response())?
    {
        st.engine
            .meta
            .audit(&auth.0.username, "admin", "apikey.delete", Some(&id), None)
            .await;
        Ok(StatusCode::NO_CONTENT)
    } else {
        Err(
            crate::routes::ApiError::from(Error::InvalidInput(format!("unknown api key: {id}")))
                .into_response(),
        )
    }
}
