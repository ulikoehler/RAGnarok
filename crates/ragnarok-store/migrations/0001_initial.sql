-- v3 initial schema: system of record on PostgreSQL.
-- Ported from the sqlite schema (metadata.rs migrate() incl. its ALTER
-- patches) with deliberate changes: documents.metadata JSONB (scope
-- predicates become indexable later), BOOLEAN flags, BYTEA blobs,
-- IDENTITY PKs, composite PK for grants, surrogate key for
-- chat_tool_calls. No chunks_fts — lexical retrieval is epic R1.
-- Timestamps stay BIGINT unix seconds (app-level convention preserved).
-- Other JSON payloads (citations, expr, scope_json, request_json)
-- stay TEXT: they round-trip as opaque strings at the API boundary.

CREATE TABLE _schema_migrations (
    version INTEGER PRIMARY KEY,
    applied_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE documents (
    id TEXT PRIMARY KEY,
    source_id TEXT NOT NULL,
    path TEXT NOT NULL,
    hash TEXT NOT NULL,
    doc_type TEXT NOT NULL,
    size BIGINT NOT NULL,
    modified BIGINT,
    indexed_at BIGINT NOT NULL,
    chunk_count INTEGER NOT NULL DEFAULT 0,
    metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
    UNIQUE(source_id, path)
);
CREATE INDEX idx_documents_hash ON documents(hash);
CREATE INDEX idx_documents_source ON documents(source_id);

CREATE TABLE chunks (
    id TEXT PRIMARY KEY,
    document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    chunk_index INTEGER NOT NULL,
    page INTEGER NOT NULL,
    x0 DOUBLE PRECISION, y0 DOUBLE PRECISION, x1 DOUBLE PRECISION, y1 DOUBLE PRECISION,
    line_start INTEGER, line_end INTEGER,
    text TEXT NOT NULL,
    token_count INTEGER NOT NULL
);
CREATE INDEX idx_chunks_doc ON chunks(document_id);

CREATE TABLE sources (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    config_json TEXT NOT NULL
);

CREATE TABLE imap_state (
    mailbox TEXT PRIMARY KEY,
    uidvalidity BIGINT NOT NULL,
    last_uid BIGINT NOT NULL,
    last_sync BIGINT NOT NULL
);

CREATE TABLE blobs (
    document_id TEXT PRIMARY KEY REFERENCES documents(id) ON DELETE CASCADE,
    bytes BYTEA NOT NULL
);

CREATE TABLE chat_threads (
    id TEXT PRIMARY KEY,
    title TEXT NOT NULL DEFAULT '',
    created_at BIGINT NOT NULL,
    updated_at BIGINT NOT NULL,
    running BOOLEAN NOT NULL DEFAULT false,
    last_beat BIGINT NOT NULL DEFAULT 0,
    pending_state TEXT,
    live_state TEXT,
    todos TEXT NOT NULL DEFAULT '[]',
    cancel_requested BOOLEAN NOT NULL DEFAULT false,
    steer_queue TEXT NOT NULL DEFAULT '[]',
    model TEXT,
    reasoning_effort TEXT,
    user_id TEXT
);

CREATE TABLE chat_messages (
    id TEXT PRIMARY KEY,
    thread_id TEXT NOT NULL REFERENCES chat_threads(id) ON DELETE CASCADE,
    seq INTEGER NOT NULL,
    role TEXT NOT NULL,
    content TEXT NOT NULL,
    citations TEXT NOT NULL DEFAULT '[]',
    reasoning TEXT NOT NULL DEFAULT '',
    model TEXT NOT NULL DEFAULT '',
    created_at BIGINT NOT NULL,
    UNIQUE(thread_id, seq)
);
CREATE INDEX idx_chat_messages_thread ON chat_messages(thread_id);

CREATE TABLE chat_tool_calls (
    id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    message_id TEXT NOT NULL REFERENCES chat_messages(id) ON DELETE CASCADE,
    seq INTEGER NOT NULL,
    name TEXT NOT NULL,
    arguments TEXT,
    result TEXT,
    status TEXT NOT NULL,
    duration_ms INTEGER,
    pos INTEGER,
    ref TEXT
);
CREATE INDEX idx_tool_calls_msg ON chat_tool_calls(message_id);

CREATE TABLE chat_settings (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    base_url TEXT NOT NULL DEFAULT '',
    api_key TEXT NOT NULL DEFAULT '',
    model TEXT NOT NULL DEFAULT '',
    reasoning_effort TEXT NOT NULL DEFAULT '',
    max_steps INTEGER NOT NULL DEFAULT 12,
    context_tokens INTEGER NOT NULL DEFAULT 128000,
    chat_max_tokens INTEGER NOT NULL DEFAULT 0,
    provider_max_tokens INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE runtime_settings (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE users (
    id TEXT PRIMARY KEY,
    username TEXT NOT NULL UNIQUE,
    pass_hash TEXT NOT NULL,
    role TEXT NOT NULL DEFAULT 'user' CHECK(role IN ('admin','user')),
    disabled BOOLEAN NOT NULL DEFAULT false,
    created_at BIGINT NOT NULL
);

CREATE TABLE sessions (
    token TEXT PRIMARY KEY,
    user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    created_at BIGINT NOT NULL,
    expires_at BIGINT NOT NULL
);
CREATE INDEX idx_sessions_user ON sessions(user_id);
CREATE INDEX idx_sessions_expires ON sessions(expires_at);

CREATE TABLE filters (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    owner_id TEXT REFERENCES users(id) ON DELETE CASCADE,
    expr TEXT NOT NULL DEFAULT '{}',
    created_at BIGINT NOT NULL,
    updated_at BIGINT NOT NULL,
    UNIQUE(owner_id, name)
);

CREATE TABLE grants (
    user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    filter_id TEXT NOT NULL REFERENCES filters(id) ON DELETE CASCADE,
    mode TEXT NOT NULL CHECK(mode IN ('allow','deny')),
    PRIMARY KEY (user_id, filter_id)
);
CREATE INDEX idx_grants_filter ON grants(filter_id);

CREATE TABLE api_keys (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    key_hash TEXT NOT NULL UNIQUE,
    prefix TEXT NOT NULL,
    user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    scope_json TEXT,
    created_at BIGINT NOT NULL,
    last_used_at BIGINT
);
CREATE INDEX idx_api_keys_user ON api_keys(user_id);

CREATE TABLE audit_log (
    id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    ts BIGINT NOT NULL,
    actor TEXT NOT NULL,
    actor_kind TEXT NOT NULL,
    action TEXT NOT NULL,
    target TEXT,
    detail TEXT
);
CREATE INDEX idx_audit_ts ON audit_log(ts);

CREATE TABLE saved_searches (
    id TEXT PRIMARY KEY,
    owner_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    name TEXT NOT NULL,
    request_json TEXT NOT NULL,
    created_at BIGINT NOT NULL,
    UNIQUE(owner_id, name)
);
