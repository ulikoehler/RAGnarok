//! Transitional metadata backend: sqlite today, postgres when
//! `storage.postgres` is configured. Methods are `async` on both
//! arms — the sqlite arm simply runs its synchronous body inline.
//! Removed entirely in epic R4 when sqlite is deleted.

use crate::metadata::{
    ApiKeyRow, ChatMessageRow, ChatSettingsRow, ChatThreadInfo, ChatThreadRow, ChatToolCallInsert,
    ChatToolCallRow, DocumentListFilter, FilterRow, SavedSearchRow, SqliteMetadataDb, UserRow,
};
use crate::pgmeta::MetadataDb;
use ragnarok_core::scope::DocScopeFields;
use ragnarok_core::{Chunk, ChunkId, DocumentId, DocumentRecord, Error, Result, Source, SourceId};
use std::collections::HashMap;
use std::path::Path;

/// Metadata backend selected at boot.
pub enum MetadataStore {
    /// SQLite (rusqlite, single writer) — transitional.
    Sqlite(SqliteMetadataDb),
    /// Postgres (tokio-postgres pool) — the target backend.
    Postgres(MetadataDb),
}

impl MetadataStore {
    /// Open the sqlite backend at `path` (`:memory:` allowed).
    pub fn sqlite(path: &Path) -> Result<Self> {
        Ok(Self::Sqlite(SqliteMetadataDb::open(path)?))
    }

    /// In-memory sqlite — tests only.
    pub fn sqlite_memory() -> Result<Self> {
        Ok(Self::Sqlite(SqliteMetadataDb::in_memory()?))
    }

    /// Connect to postgres and run pending migrations.
    pub async fn postgres(url: &str, pool_size: usize) -> Result<Self> {
        Ok(Self::Postgres(MetadataDb::connect(url, pool_size).await?))
    }

    /// Filesystem path of the sqlite file; postgres reports a
    /// sentinel so file-copy backups refuse safely (pg_dump owns
    /// postgres backups — epic S8).
    pub fn path(&self) -> &Path {
        match self {
            Self::Sqlite(m) => m.path(),
            Self::Postgres(m) => m.path(),
        }
    }

    /// Backend label for logs — `sqlite` or `postgres`.
    pub fn backend_name(&self) -> &'static str {
        match self {
            Self::Sqlite(_) => "sqlite",
            Self::Postgres(_) => "postgres",
        }
    }

    /// Postgres `server_version` (e.g. "17.2") when on the postgres
    /// backend; `None` on sqlite. Never contains credentials.
    pub fn pg_server_version(&self) -> Option<&str> {
        match self {
            Self::Postgres(m) => Some(m.pg().server_version()),
            Self::Sqlite(_) => None,
        }
    }
}

impl MetadataStore {
    pub async fn upsert_source(&self, src: &Source) -> Result<()> {
        match self {
            Self::Sqlite(m) => m.upsert_source(src),
            Self::Postgres(m) => m.upsert_source(src).await,
        }
    }

    pub async fn delete_source(&self, id: &SourceId) -> Result<()> {
        match self {
            Self::Sqlite(m) => m.delete_source(id),
            Self::Postgres(m) => m.delete_source(id).await,
        }
    }

    pub async fn list_sources(&self) -> Result<Vec<Source>> {
        match self {
            Self::Sqlite(m) => m.list_sources(),
            Self::Postgres(m) => m.list_sources().await,
        }
    }

    pub async fn upsert_document(&self, doc: &DocumentRecord) -> Result<()> {
        match self {
            Self::Sqlite(m) => m.upsert_document(doc),
            Self::Postgres(m) => m.upsert_document(doc).await,
        }
    }

    pub async fn get_document(&self, id: DocumentId) -> Result<Option<DocumentRecord>> {
        match self {
            Self::Sqlite(m) => m.get_document(id),
            Self::Postgres(m) => m.get_document(id).await,
        }
    }

    pub async fn get_document_by_path(
        &self,
        source_id: &SourceId,
        path: &str,
    ) -> Result<Option<DocumentRecord>> {
        match self {
            Self::Sqlite(m) => m.get_document_by_path(source_id, path),
            Self::Postgres(m) => m.get_document_by_path(source_id, path).await,
        }
    }

    pub async fn find_by_hash(
        &self,
        source_id: &SourceId,
        hash: &str,
    ) -> Result<Option<DocumentRecord>> {
        match self {
            Self::Sqlite(m) => m.find_by_hash(source_id, hash),
            Self::Postgres(m) => m.find_by_hash(source_id, hash).await,
        }
    }

    pub async fn list_documents(
        &self,
        source_id: Option<&SourceId>,
    ) -> Result<Vec<DocumentRecord>> {
        match self {
            Self::Sqlite(m) => m.list_documents(source_id),
            Self::Postgres(m) => m.list_documents(source_id).await,
        }
    }

    pub async fn list_documents_filtered(
        &self,
        filter: &DocumentListFilter<'_>,
    ) -> Result<Vec<DocumentRecord>> {
        match self {
            Self::Sqlite(m) => m.list_documents_filtered(filter),
            Self::Postgres(m) => m.list_documents_filtered(filter).await,
        }
    }

    pub async fn delete_document(&self, id: DocumentId) -> Result<Vec<ChunkId>> {
        match self {
            Self::Sqlite(m) => m.delete_document(id),
            Self::Postgres(m) => m.delete_document(id).await,
        }
    }

    pub async fn replace_chunks(&self, document_id: DocumentId, chunks: &[Chunk]) -> Result<()> {
        match self {
            Self::Sqlite(m) => m.replace_chunks(document_id, chunks),
            Self::Postgres(m) => m.replace_chunks(document_id, chunks).await,
        }
    }

    pub async fn lexical_search(&self, _query: &str, _limit: usize) -> Result<Vec<(ChunkId, f32)>> {
        match self {
            Self::Sqlite(m) => m.lexical_search(_query, _limit),
            Self::Postgres(m) => m.lexical_search(_query, _limit).await,
        }
    }

    pub async fn chunks_for_document(&self, document_id: DocumentId) -> Result<Vec<Chunk>> {
        match self {
            Self::Sqlite(m) => m.chunks_for_document(document_id),
            Self::Postgres(m) => m.chunks_for_document(document_id).await,
        }
    }

    pub async fn get_chunk_with_doc(
        &self,
        chunk_id: ChunkId,
    ) -> Result<Option<(Chunk, DocumentRecord)>> {
        match self {
            Self::Sqlite(m) => m.get_chunk_with_doc(chunk_id),
            Self::Postgres(m) => m.get_chunk_with_doc(chunk_id).await,
        }
    }

    pub async fn doc_count(&self) -> Result<u64> {
        match self {
            Self::Sqlite(m) => m.doc_count(),
            Self::Postgres(m) => m.doc_count().await,
        }
    }

    pub async fn chunk_count(&self) -> Result<u64> {
        match self {
            Self::Sqlite(m) => m.chunk_count(),
            Self::Postgres(m) => m.chunk_count().await,
        }
    }

    pub async fn imap_get(
        &self,
        source_id: &SourceId,
        mailbox: &str,
    ) -> Result<Option<(u32, u32)>> {
        match self {
            Self::Sqlite(m) => m.imap_get(source_id, mailbox),
            Self::Postgres(m) => m.imap_get(source_id, mailbox).await,
        }
    }

    pub async fn imap_update(
        &self,
        source_id: &SourceId,
        mailbox: &str,
        uidvalidity: u32,
        last_uid: u32,
    ) -> Result<()> {
        match self {
            Self::Sqlite(m) => m.imap_update(source_id, mailbox, uidvalidity, last_uid),
            Self::Postgres(m) => {
                m.imap_update(source_id, mailbox, uidvalidity, last_uid)
                    .await
            }
        }
    }

    pub async fn put_blob(&self, document_id: DocumentId, bytes: &[u8]) -> Result<()> {
        match self {
            Self::Sqlite(m) => m.put_blob(document_id, bytes),
            Self::Postgres(m) => m.put_blob(document_id, bytes).await,
        }
    }

    pub async fn get_blob(&self, document_id: DocumentId) -> Result<Option<Vec<u8>>> {
        match self {
            Self::Sqlite(m) => m.get_blob(document_id),
            Self::Postgres(m) => m.get_blob(document_id).await,
        }
    }

    pub async fn chat_create_thread(&self, id: &str, title: &str, user_id: &str) -> Result<()> {
        match self {
            Self::Sqlite(m) => m.chat_create_thread(id, title, user_id),
            Self::Postgres(m) => m.chat_create_thread(id, title, user_id).await,
        }
    }

    pub async fn chat_threads(&self, q: &str, user_id: Option<&str>) -> Result<Vec<ChatThreadRow>> {
        match self {
            Self::Sqlite(m) => m.chat_threads(q, user_id),
            Self::Postgres(m) => m.chat_threads(q, user_id).await,
        }
    }

    pub async fn chat_thread_exists(&self, id: &str) -> Result<bool> {
        match self {
            Self::Sqlite(m) => m.chat_thread_exists(id),
            Self::Postgres(m) => m.chat_thread_exists(id).await,
        }
    }

    pub async fn chat_thread_user(&self, id: &str) -> Result<Option<String>> {
        match self {
            Self::Sqlite(m) => m.chat_thread_user(id),
            Self::Postgres(m) => m.chat_thread_user(id).await,
        }
    }

    pub async fn chat_thread_row(&self, id: &str) -> Result<Option<ChatThreadInfo>> {
        match self {
            Self::Sqlite(m) => m.chat_thread_row(id),
            Self::Postgres(m) => m.chat_thread_row(id).await,
        }
    }

    pub async fn chat_update_thread_model(
        &self,
        id: &str,
        model: Option<&str>,
        effort: Option<&str>,
    ) -> Result<()> {
        match self {
            Self::Sqlite(m) => m.chat_update_thread_model(id, model, effort),
            Self::Postgres(m) => m.chat_update_thread_model(id, model, effort).await,
        }
    }

    pub async fn chat_patch_thread_model(
        &self,
        id: &str,
        model: Option<Option<&str>>,
        effort: Option<Option<&str>>,
    ) -> Result<()> {
        match self {
            Self::Sqlite(m) => m.chat_patch_thread_model(id, model, effort),
            Self::Postgres(m) => m.chat_patch_thread_model(id, model, effort).await,
        }
    }

    pub async fn chat_thread_flags(&self, id: &str) -> Result<(bool, bool)> {
        match self {
            Self::Sqlite(m) => m.chat_thread_flags(id),
            Self::Postgres(m) => m.chat_thread_flags(id).await,
        }
    }

    pub async fn chat_delete_thread(&self, id: &str) -> Result<()> {
        match self {
            Self::Sqlite(m) => m.chat_delete_thread(id),
            Self::Postgres(m) => m.chat_delete_thread(id).await,
        }
    }

    pub async fn chat_claim_run(&self, id: &str, title: &str, stale_secs: i64) -> Result<bool> {
        match self {
            Self::Sqlite(m) => m.chat_claim_run(id, title, stale_secs),
            Self::Postgres(m) => m.chat_claim_run(id, title, stale_secs).await,
        }
    }

    pub async fn chat_claim_continue(&self, id: &str, stale_secs: i64) -> Result<Option<String>> {
        match self {
            Self::Sqlite(m) => m.chat_claim_continue(id, stale_secs),
            Self::Postgres(m) => m.chat_claim_continue(id, stale_secs).await,
        }
    }

    pub async fn chat_heartbeat(&self, id: &str) {
        match self {
            Self::Sqlite(m) => m.chat_heartbeat(id),
            Self::Postgres(m) => m.chat_heartbeat(id).await,
        }
    }

    pub async fn chat_set_cancel(&self, id: &str) -> Result<bool> {
        match self {
            Self::Sqlite(m) => m.chat_set_cancel(id),
            Self::Postgres(m) => m.chat_set_cancel(id).await,
        }
    }

    pub async fn chat_append_steer(&self, id: &str, content: &str) -> Result<bool> {
        match self {
            Self::Sqlite(m) => m.chat_append_steer(id, content),
            Self::Postgres(m) => m.chat_append_steer(id, content).await,
        }
    }

    pub async fn chat_poll_control(&self, id: &str) -> (bool, Vec<String>) {
        match self {
            Self::Sqlite(m) => m.chat_poll_control(id),
            Self::Postgres(m) => m.chat_poll_control(id).await,
        }
    }

    pub async fn chat_is_cancel(&self, id: &str) -> bool {
        match self {
            Self::Sqlite(m) => m.chat_is_cancel(id),
            Self::Postgres(m) => m.chat_is_cancel(id).await,
        }
    }

    pub async fn chat_checkpoint(&self, id: &str, pending: &str, live: &str) {
        match self {
            Self::Sqlite(m) => m.chat_checkpoint(id, pending, live),
            Self::Postgres(m) => m.chat_checkpoint(id, pending, live).await,
        }
    }

    pub async fn chat_save_live(&self, id: &str, live: &str) {
        match self {
            Self::Sqlite(m) => m.chat_save_live(id, live),
            Self::Postgres(m) => m.chat_save_live(id, live).await,
        }
    }

    pub async fn chat_park_run(&self, id: &str, pending: &str, live: &str) {
        match self {
            Self::Sqlite(m) => m.chat_park_run(id, pending, live),
            Self::Postgres(m) => m.chat_park_run(id, pending, live).await,
        }
    }

    pub async fn chat_fail_run(&self, id: &str) -> Result<()> {
        match self {
            Self::Sqlite(m) => m.chat_fail_run(id),
            Self::Postgres(m) => m.chat_fail_run(id).await,
        }
    }

    pub async fn chat_finish_run(&self, id: &str, todos: &str) -> Result<()> {
        match self {
            Self::Sqlite(m) => m.chat_finish_run(id, todos),
            Self::Postgres(m) => m.chat_finish_run(id, todos).await,
        }
    }

    pub async fn chat_release_dead_claims(&self) -> Result<usize> {
        match self {
            Self::Sqlite(m) => m.chat_release_dead_claims(),
            Self::Postgres(m) => m.chat_release_dead_claims().await,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub async fn chat_add_message(
        &self,
        thread_id: &str,
        id: &str,
        role: &str,
        content: &str,
        citations: &str,
        reasoning: &str,
        model: &str,
    ) -> Result<i64> {
        match self {
            Self::Sqlite(m) => {
                m.chat_add_message(thread_id, id, role, content, citations, reasoning, model)
            }
            Self::Postgres(m) => {
                m.chat_add_message(thread_id, id, role, content, citations, reasoning, model)
                    .await
            }
        }
    }

    pub async fn chat_messages(&self, thread_id: &str) -> Result<Vec<ChatMessageRow>> {
        match self {
            Self::Sqlite(m) => m.chat_messages(thread_id),
            Self::Postgres(m) => m.chat_messages(thread_id).await,
        }
    }

    pub async fn chat_history(&self, thread_id: &str, limit: i64) -> Result<Vec<ChatMessageRow>> {
        match self {
            Self::Sqlite(m) => m.chat_history(thread_id, limit),
            Self::Postgres(m) => m.chat_history(thread_id, limit).await,
        }
    }

    pub async fn chat_add_tool_call(&self, call: &ChatToolCallInsert<'_>) -> Result<()> {
        match self {
            Self::Sqlite(m) => m.chat_add_tool_call(call),
            Self::Postgres(m) => m.chat_add_tool_call(call).await,
        }
    }

    pub async fn chat_tool_calls(&self, thread_id: &str) -> Result<Vec<ChatToolCallRow>> {
        match self {
            Self::Sqlite(m) => m.chat_tool_calls(thread_id),
            Self::Postgres(m) => m.chat_tool_calls(thread_id).await,
        }
    }

    pub async fn get_setting(&self, key: &str) -> Result<Option<String>> {
        match self {
            Self::Sqlite(m) => m.get_setting(key),
            Self::Postgres(m) => m.get_setting(key).await,
        }
    }

    pub async fn set_setting(&self, key: &str, value: &str) -> Result<()> {
        match self {
            Self::Sqlite(m) => m.set_setting(key, value),
            Self::Postgres(m) => m.set_setting(key, value).await,
        }
    }

    pub async fn chat_settings(&self) -> Result<ChatSettingsRow> {
        match self {
            Self::Sqlite(m) => m.chat_settings(),
            Self::Postgres(m) => m.chat_settings().await,
        }
    }

    pub async fn chat_put_settings(&self, s: &ChatSettingsRow) -> Result<()> {
        match self {
            Self::Sqlite(m) => m.chat_put_settings(s),
            Self::Postgres(m) => m.chat_put_settings(s).await,
        }
    }

    pub async fn user_count(&self) -> Result<i64> {
        match self {
            Self::Sqlite(m) => m.user_count(),
            Self::Postgres(m) => m.user_count().await,
        }
    }

    pub async fn create_user(
        &self,
        id: &str,
        username: &str,
        pass_hash: &str,
        role: &str,
    ) -> Result<()> {
        match self {
            Self::Sqlite(m) => m.create_user(id, username, pass_hash, role),
            Self::Postgres(m) => m.create_user(id, username, pass_hash, role).await,
        }
    }

    pub async fn user_by_username(&self, username: &str) -> Result<Option<(UserRow, String)>> {
        match self {
            Self::Sqlite(m) => m.user_by_username(username),
            Self::Postgres(m) => m.user_by_username(username).await,
        }
    }

    pub async fn user_by_id(&self, id: &str) -> Result<Option<UserRow>> {
        match self {
            Self::Sqlite(m) => m.user_by_id(id),
            Self::Postgres(m) => m.user_by_id(id).await,
        }
    }

    pub async fn list_users(&self) -> Result<Vec<UserRow>> {
        match self {
            Self::Sqlite(m) => m.list_users(),
            Self::Postgres(m) => m.list_users().await,
        }
    }

    pub async fn update_user(
        &self,
        id: &str,
        role: Option<&str>,
        disabled: Option<bool>,
        pass_hash: Option<&str>,
    ) -> Result<()> {
        match self {
            Self::Sqlite(m) => m.update_user(id, role, disabled, pass_hash),
            Self::Postgres(m) => m.update_user(id, role, disabled, pass_hash).await,
        }
    }

    pub async fn delete_user(&self, id: &str) -> Result<()> {
        match self {
            Self::Sqlite(m) => m.delete_user(id),
            Self::Postgres(m) => m.delete_user(id).await,
        }
    }

    pub async fn create_session(&self, token: &str, user_id: &str, ttl_secs: i64) -> Result<()> {
        match self {
            Self::Sqlite(m) => m.create_session(token, user_id, ttl_secs),
            Self::Postgres(m) => m.create_session(token, user_id, ttl_secs).await,
        }
    }

    pub async fn session_user(&self, token: &str) -> Result<Option<UserRow>> {
        match self {
            Self::Sqlite(m) => m.session_user(token),
            Self::Postgres(m) => m.session_user(token).await,
        }
    }

    pub async fn create_api_key(
        &self,
        id: &str,
        name: &str,
        key_hash: &str,
        prefix: &str,
        user_id: &str,
        scope_json: Option<&str>,
    ) -> Result<()> {
        match self {
            Self::Sqlite(m) => m.create_api_key(id, name, key_hash, prefix, user_id, scope_json),
            Self::Postgres(m) => {
                m.create_api_key(id, name, key_hash, prefix, user_id, scope_json)
                    .await
            }
        }
    }

    pub async fn api_key_user(&self, key_hash: &str) -> Result<Option<(UserRow, Option<String>)>> {
        match self {
            Self::Sqlite(m) => m.api_key_user(key_hash),
            Self::Postgres(m) => m.api_key_user(key_hash).await,
        }
    }

    pub async fn list_api_keys(&self) -> Result<Vec<ApiKeyRow>> {
        match self {
            Self::Sqlite(m) => m.list_api_keys(),
            Self::Postgres(m) => m.list_api_keys().await,
        }
    }

    pub async fn delete_api_key(&self, id: &str) -> Result<bool> {
        match self {
            Self::Sqlite(m) => m.delete_api_key(id),
            Self::Postgres(m) => m.delete_api_key(id).await,
        }
    }

    pub async fn delete_user_sessions(&self, user_id: &str) -> Result<usize> {
        match self {
            Self::Sqlite(m) => m.delete_user_sessions(user_id),
            Self::Postgres(m) => m.delete_user_sessions(user_id).await,
        }
    }

    pub async fn delete_session(&self, token: &str) -> Result<()> {
        match self {
            Self::Sqlite(m) => m.delete_session(token),
            Self::Postgres(m) => m.delete_session(token).await,
        }
    }

    pub async fn purge_expired_sessions(&self) -> Result<usize> {
        match self {
            Self::Sqlite(m) => m.purge_expired_sessions(),
            Self::Postgres(m) => m.purge_expired_sessions().await,
        }
    }

    pub async fn create_filter(
        &self,
        id: &str,
        name: &str,
        owner_id: Option<&str>,
        expr: &str,
    ) -> Result<()> {
        match self {
            Self::Sqlite(m) => m.create_filter(id, name, owner_id, expr),
            Self::Postgres(m) => m.create_filter(id, name, owner_id, expr).await,
        }
    }

    pub async fn update_filter(&self, id: &str, name: &str, expr: &str) -> Result<()> {
        match self {
            Self::Sqlite(m) => m.update_filter(id, name, expr),
            Self::Postgres(m) => m.update_filter(id, name, expr).await,
        }
    }

    pub async fn delete_filter(&self, id: &str) -> Result<()> {
        match self {
            Self::Sqlite(m) => m.delete_filter(id),
            Self::Postgres(m) => m.delete_filter(id).await,
        }
    }

    pub async fn save_search(
        &self,
        id: &str,
        owner_id: &str,
        name: &str,
        request: &serde_json::Value,
    ) -> Result<()> {
        match self {
            Self::Sqlite(m) => m.save_search(id, owner_id, name, request),
            Self::Postgres(m) => m.save_search(id, owner_id, name, request).await,
        }
    }

    pub async fn list_saved_searches(&self, owner_id: &str) -> Result<Vec<SavedSearchRow>> {
        match self {
            Self::Sqlite(m) => m.list_saved_searches(owner_id),
            Self::Postgres(m) => m.list_saved_searches(owner_id).await,
        }
    }

    pub async fn get_saved_search(
        &self,
        id: &str,
        owner_id: &str,
    ) -> Result<Option<SavedSearchRow>> {
        match self {
            Self::Sqlite(m) => m.get_saved_search(id, owner_id),
            Self::Postgres(m) => m.get_saved_search(id, owner_id).await,
        }
    }

    pub async fn delete_saved_search(&self, id: &str, owner_id: &str) -> Result<bool> {
        match self {
            Self::Sqlite(m) => m.delete_saved_search(id, owner_id),
            Self::Postgres(m) => m.delete_saved_search(id, owner_id).await,
        }
    }

    pub async fn get_filter(&self, id: &str) -> Result<Option<FilterRow>> {
        match self {
            Self::Sqlite(m) => m.get_filter(id),
            Self::Postgres(m) => m.get_filter(id).await,
        }
    }

    pub async fn filters_for_user(&self, uid: Option<&str>) -> Result<Vec<FilterRow>> {
        match self {
            Self::Sqlite(m) => m.filters_for_user(uid),
            Self::Postgres(m) => m.filters_for_user(uid).await,
        }
    }

    pub async fn filters_by_ids(&self, ids: &[String]) -> Result<Vec<FilterRow>> {
        match self {
            Self::Sqlite(m) => m.filters_by_ids(ids),
            Self::Postgres(m) => m.filters_by_ids(ids).await,
        }
    }

    pub async fn audit(
        &self,
        actor: &str,
        kind: &str,
        action: &str,
        target: Option<&str>,
        detail: Option<&str>,
    ) {
        match self {
            Self::Sqlite(m) => m.audit(actor, kind, action, target, detail),
            Self::Postgres(m) => m.audit(actor, kind, action, target, detail).await,
        }
    }

    pub async fn audit_list(
        &self,
        action: Option<&str>,
        actor: Option<&str>,
        limit: usize,
        offset: usize,
    ) -> Result<(Vec<serde_json::Value>, usize)> {
        match self {
            Self::Sqlite(m) => m.audit_list(action, actor, limit, offset),
            Self::Postgres(m) => m.audit_list(action, actor, limit, offset).await,
        }
    }

    pub async fn grants_for_user(&self, user_id: &str) -> Result<Vec<(String, String)>> {
        match self {
            Self::Sqlite(m) => m.grants_for_user(user_id),
            Self::Postgres(m) => m.grants_for_user(user_id).await,
        }
    }

    pub async fn set_grants(&self, user_id: &str, grants: &[(String, String)]) -> Result<()> {
        match self {
            Self::Sqlite(m) => m.set_grants(user_id, grants),
            Self::Postgres(m) => m.set_grants(user_id, grants).await,
        }
    }

    pub async fn doc_scope_rows(&self) -> Result<Vec<DocScopeFields>> {
        match self {
            Self::Sqlite(m) => m.doc_scope_rows(),
            Self::Postgres(m) => m.doc_scope_rows().await,
        }
    }

    pub async fn doc_ids_for_chunks(
        &self,
        ids: &[ragnarok_core::ChunkId],
    ) -> Result<HashMap<ragnarok_core::ChunkId, String>> {
        match self {
            Self::Sqlite(m) => m.doc_ids_for_chunks(ids),
            Self::Postgres(m) => m.doc_ids_for_chunks(ids).await,
        }
    }

    pub async fn backup_to(&self, _dest: &std::path::Path) -> Result<()> {
        match self {
            Self::Sqlite(m) => m.backup_to(_dest),
            Self::Postgres(m) => m.backup_to(_dest).await,
        }
    }

    /// Restore a backup file produced by [`Self::backup_to`]. Only the
    /// postgres backend supports logical restore here — sqlite `.db`
    /// snapshots are restored by replacing the database file while the
    /// daemon is stopped (see `ragnarok restore-backup`).
    pub async fn restore_from(
        &self,
        src: &std::path::Path,
    ) -> Result<crate::pgbackup::RestoreReport> {
        match self {
            Self::Sqlite(_) => Err(Error::Config(
                "sqlite backups restore by replacing the database file — \
                 stop the daemon and use `ragnarok restore-backup`"
                    .into(),
            )),
            Self::Postgres(m) => m.restore_from(src).await,
        }
    }

    /// deadpool occupancy for `/metrics` — `Some` only on postgres.
    pub fn pg_pool_stats(&self) -> Option<crate::pg::PgPoolStats> {
        match self {
            Self::Sqlite(_) => None,
            Self::Postgres(m) => Some(m.pg_pool_stats()),
        }
    }
}
