//! Shared row/filter types for the metadata store. The storage engine
//! itself is [`crate::pgmeta::MetadataDb`] (postgres) — S9 removed the
//! sqlite backend; these types are the API boundary both the store and
//! the server crate speak.

use ragnarok_core::SourceId;

/// `(id, title, created_at, updated_at, running, awaiting, message_count,
/// last_message)` — one `chat_threads` list row.
pub type ChatThreadRow = (String, String, i64, i64, bool, bool, i64, Option<String>);
/// `(id, seq, role, content, citations, reasoning, model, created_at)`
/// — one `chat_messages` row.
pub type ChatMessageRow = (String, i64, String, String, String, String, String, i64);

/// Filter for `list_documents_filtered` — the `/documents` browsing
/// API. `sort` is an allowlist column name (`path`, `indexed_at`,
/// `modified`, `size`, `doc_type`).
#[derive(Debug, Default)]
pub struct DocumentListFilter<'a> {
    pub source_id: Option<&'a SourceId>,
    pub doc_type: Option<&'a str>,
    /// Case-insensitive substring on the path.
    pub query: Option<&'a str>,
    pub sort: &'a str,
    pub desc: bool,
}

// ---------------------------------------------------------------------------
// user/session/filter rows
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, serde::Serialize)]
pub struct UserRow {
    pub id: String,
    pub username: String,
    /// `admin` or `user`.
    pub role: String,
    pub disabled: bool,
    pub created_at: i64,
}

/// Admin-visible projection of an `api_keys` row — no secret material.
#[derive(Debug, Clone, serde::Serialize)]
pub struct ApiKeyRow {
    pub id: String,
    pub name: String,
    /// First chars of the presented key (`ragk_ab12…`) for recognition.
    pub prefix: String,
    /// Username the key authenticates as.
    pub username: String,
    pub scope_json: Option<String>,
    pub created_at: i64,
    pub last_used_at: Option<i64>,
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct FilterRow {
    pub id: String,
    pub name: String,
    /// `None` = global/system filter (created via admin without owner).
    pub owner_id: Option<String>,
    /// Serialized `ScopeFilter` JSON.
    pub expr: String,
    pub created_at: i64,
    pub updated_at: i64,
}

/// One `saved_searches` row: a full `SearchRequest` JSON owned by a user.
#[derive(Debug, Clone)]
pub struct SavedSearchRow {
    pub id: String,
    pub owner_id: String,
    pub name: String,
    /// Serialized `SearchRequest` as received from the client.
    pub request_json: String,
    pub created_at: i64,
}

/// `(title, running, awaiting, model, reasoning_effort, live_state, todos)`.
pub type ChatThreadInfo = (
    String,
    bool,
    bool,
    Option<String>,
    Option<String>,
    Option<String>,
    Option<String>,
);
/// `(seq, name, arguments, status, duration_ms, message_id, pos, ref)`.
pub type ChatToolCallRow = (
    i64,
    String,
    Option<String>,
    String,
    Option<i64>,
    String,
    Option<i64>,
    Option<String>,
);

/// One tool-call row to insert (results stay TEXT JSON, elided by caller).
pub struct ChatToolCallInsert<'a> {
    pub message_id: &'a str,
    pub seq: i64,
    pub name: &'a str,
    pub arguments: Option<String>,
    pub result: Option<String>,
    pub status: &'a str,
    pub duration_ms: Option<i64>,
    pub pos: Option<i64>,
    pub ref_json: Option<String>,
}

/// Single-row LLM provider settings (`chat_settings id=1`).
#[derive(Debug, Clone, Default)]
pub struct ChatSettingsRow {
    pub base_url: String,
    pub api_key: String,
    pub model: String,
    pub reasoning_effort: String,
    pub max_steps: i64,
    pub context_tokens: i64,
    pub chat_max_tokens: i64,
    pub provider_max_tokens: i64,
}

impl From<ChatSettingsTuple> for ChatSettingsRow {
    fn from(t: ChatSettingsTuple) -> Self {
        Self {
            base_url: t.0,
            api_key: t.1,
            model: t.2,
            reasoning_effort: t.3,
            max_steps: t.4,
            context_tokens: t.5,
            chat_max_tokens: t.6,
            provider_max_tokens: t.7,
        }
    }
}
type ChatSettingsTuple = (String, String, String, String, i64, i64, i64, i64);
