use crate::ids::{ChunkId, DocumentId, SourceId};
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::PathBuf;

/// Bounding box normalized to page dimensions `[0.0, 1.0]`.
/// Origin is the top-left corner, x grows right, y grows down.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BoundingBox {
    pub x0: f32,
    pub y0: f32,
    pub x1: f32,
    pub y1: f32,
}

impl BoundingBox {
    /// Create a box, swapping inverted corners and clamping into `[0, 1]`.
    pub fn new(x0: f32, y0: f32, x1: f32, y1: f32) -> Self {
        let (x0, x1) = if x0 <= x1 { (x0, x1) } else { (x1, x0) };
        let (y0, y1) = if y0 <= y1 { (y0, y1) } else { (y1, y0) };
        Self {
            x0: x0.clamp(0.0, 1.0),
            y0: y0.clamp(0.0, 1.0),
            x1: x1.clamp(0.0, 1.0),
            y1: y1.clamp(0.0, 1.0),
        }
    }

    pub fn area(&self) -> f32 {
        (self.x1 - self.x0).max(0.0) * (self.y1 - self.y0).max(0.0)
    }

    /// Smallest box containing both `self` and `other`.
    pub fn union(&self, other: &BoundingBox) -> BoundingBox {
        BoundingBox {
            x0: self.x0.min(other.x0),
            y0: self.y0.min(other.y0),
            x1: self.x1.max(other.x1),
            y1: self.y1.max(other.y1),
        }
    }

    pub fn intersects(&self, other: &BoundingBox) -> bool {
        self.x0 < other.x1 && self.x1 > other.x0 && self.y0 < other.y1 && self.y1 > other.y0
    }
}

/// Document category derived from file extension / mime type.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DocType {
    Pdf,
    Email,
    Word,
    Spreadsheet,
    Presentation,
    Text,
    Markdown,
    Html,
    Code,
    /// Raster image indexed through OCR (scan/photo/screenshot).
    Image,
    Unknown,
}

impl DocType {
    pub fn from_extension(ext: &str) -> Self {
        match ext.to_ascii_lowercase().as_str() {
            "pdf" => DocType::Pdf,
            "eml" | "msg" | "mbox" => DocType::Email,
            "doc" | "docx" | "odt" | "rtf" => DocType::Word,
            "xls" | "xlsx" | "ods" | "csv" => DocType::Spreadsheet,
            "ppt" | "pptx" | "odp" => DocType::Presentation,
            "md" | "markdown" => DocType::Markdown,
            "htm" | "html" | "xhtml" => DocType::Html,
            "rs" | "py" | "js" | "ts" | "c" | "cpp" | "h" | "hpp" | "java" | "go" | "rb" | "sh"
            | "toml" | "json" | "yaml" | "yml" | "xml" | "sql" | "css" => DocType::Code,
            "png" | "jpg" | "jpeg" | "tif" | "tiff" | "bmp" | "webp" => DocType::Image,
            "txt" | "log" | "text" => DocType::Text,
            _ => DocType::Unknown,
        }
    }

    /// Stable snake_case key — matches the serde name and the
    /// `[multivec.doc_types]` config table keys (R2.6).
    pub fn config_key(&self) -> &'static str {
        match self {
            DocType::Pdf => "pdf",
            DocType::Email => "email",
            DocType::Word => "word",
            DocType::Spreadsheet => "spreadsheet",
            DocType::Presentation => "presentation",
            DocType::Text => "text",
            DocType::Markdown => "markdown",
            DocType::Html => "html",
            DocType::Code => "code",
            DocType::Image => "image",
            DocType::Unknown => "unknown",
        }
    }

    /// Every valid `[multivec.doc_types]` key (R2.6) — `default` is a
    /// policy key, not a doc type, and is added by the config layer.
    pub const KEYS: [&'static str; 11] = [
        "pdf",
        "email",
        "word",
        "spreadsheet",
        "presentation",
        "text",
        "markdown",
        "html",
        "code",
        "image",
        "unknown",
    ];
}

/// A contiguous block of extracted text with optional positional metadata.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TextBlock {
    /// 0-indexed page number; `0` for unpaginated formats.
    pub page: u32,
    /// Normalized bounding box on the page, when the format exposes geometry.
    pub bbox: Option<BoundingBox>,
    /// 0-indexed `[start, end)` line range for plain-text style documents.
    pub line_range: Option<(u32, u32)>,
    pub text: String,
    /// R3.3 dedup: masked embedding text — SAME byte length as `text`
    /// with deduplicated paragraph spans blanked to spaces. `None`
    /// means "embed `text`" (every non-email doc). Only the email dedup
    /// transform sets this; the chunker propagates it to
    /// [`Chunk::embed_text`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub embed_text: Option<String>,
}

impl TextBlock {
    pub fn plain(text: impl Into<String>) -> Self {
        TextBlock {
            page: 0,
            bbox: None,
            line_range: None,
            text: text.into(),
            embed_text: None,
        }
    }
}

/// Attachment discovered inside a container document (e.g. an e-mail).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AttachmentRef {
    pub filename: String,
    pub mime: String,
    pub size: usize,
    /// Decoded payload — filled by parsers so the pipeline can ingest the
    /// attachment as a child document (`{parent}#att:{name}`). Skipped in
    /// serde: ParsedDocument is an internal handoff, never persisted.
    #[serde(default, skip_serializing)]
    pub bytes: Vec<u8>,
}

/// Output of the parsing stage: raw structural content of one file/message.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ParsedDocument {
    /// Path on disk or a virtual identifier (e.g. `imap://mailbox/uid`).
    pub path: String,
    pub doc_type: DocType,
    pub blocks: Vec<TextBlock>,
    pub metadata: HashMap<String, String>,
    pub attachments: Vec<AttachmentRef>,
}

impl ParsedDocument {
    pub fn new(path: impl Into<String>, doc_type: DocType) -> Self {
        ParsedDocument {
            path: path.into(),
            doc_type,
            blocks: Vec::new(),
            metadata: HashMap::new(),
            attachments: Vec::new(),
        }
    }

    pub fn full_text(&self) -> String {
        self.blocks
            .iter()
            .map(|b| b.text.as_str())
            .collect::<Vec<_>>()
            .join("\n\n")
    }
}

/// Indexable unit produced by the chunker from a `ParsedDocument`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Chunk {
    pub id: ChunkId,
    pub document_id: DocumentId,
    pub chunk_index: u32,
    pub page: u32,
    pub bbox: Option<BoundingBox>,
    pub line_range: Option<(u32, u32)>,
    pub text: String,
    pub token_count: usize,
    /// R3.3 dedup: masked embedding text propagated from the blocks.
    /// `None` → embed `text`. `Some` → embed this instead; a blank
    /// value means the chunk is entirely deduplicated content and gets
    /// NO vector points (its text stays stored for display).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub embed_text: Option<String>,
}

impl Chunk {
    /// The text this chunk should be embedded/indexed lexically under
    /// (R3.3): `embed_text` when the dedup transform masked it,
    /// `text` otherwise. `None` = fully deduplicated chunk — store the
    /// text but skip every vector channel.
    pub fn embed_source(&self) -> Option<&str> {
        match &self.embed_text {
            None => Some(self.text.as_str()),
            Some(s) if s.trim().is_empty() => None,
            Some(s) => Some(s.as_str()),
        }
    }
}

/// Token-level embedding rows for late-interaction (MaxSim) retrieval.
/// One row per selected token; row count is variable (R2.3 owns the
/// selection/budget policy). Rows are L2-normalized, 128d.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct TokenEmbeddings {
    pub rows: Vec<Vec<f32>>,
}

/// Embedding produced for every chunk/query (BGE-M3 style, contract v2).
#[derive(Debug, Clone, Default)]
pub struct EmbeddingOutput {
    /// Dense semantic vector, model-dependent dim, L2-normalized.
    pub dense: Vec<f32>,
    /// Token-level rows for MaxSim late interaction — `None` when the
    /// backend cannot produce them (remote APIs) or `[multivec]
    /// enabled = false`.
    pub tokens: Option<TokenEmbeddings>,
}

/// Configuration of a single crawl source. `Deserialize` is manual so
/// unknown keys are rejected per variant — a `crawl = true` typo must
/// fail loudly instead of silently falling back to `follow_links = false`.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum SourceConfig {
    FileSystem {
        path: PathBuf,
        #[serde(default = "default_true")]
        recursive: bool,
        #[serde(default)]
        include: Vec<String>,
        #[serde(default)]
        exclude: Vec<String>,
        #[serde(default = "default_true")]
        watch: bool,
    },
    /// Strictly read-only IMAP source. `password_env` names an environment
    /// variable holding the credential — secrets never live in the config file.
    Imap {
        host: String,
        #[serde(default = "default_imap_port")]
        port: u16,
        #[serde(default = "default_mailbox")]
        mailbox: String,
        #[serde(default = "default_true")]
        tls: bool,
        username: String,
        password_env: String,
        #[serde(default = "default_poll_interval")]
        poll_interval_secs: u64,
    },
    /// Paperless-NGX REST API. Documents are indexed from the server-side
    /// OCR text; originals are fetched on demand — never copied locally.
    /// `token_env` names an env var holding the API token.
    Paperless {
        /// Base URL, e.g. `https://paperless.example.com`.
        url: String,
        token_env: String,
        /// Paperless full-text `?query=` filter.
        #[serde(default)]
        query: Option<String>,
        /// Restrict to documents carrying ALL of these tag ids.
        #[serde(default)]
        tags: Vec<i64>,
        /// Restrict to one correspondent id.
        #[serde(default)]
        correspondent: Option<i64>,
        /// Restrict to one document type id.
        #[serde(default)]
        document_type: Option<i64>,
        #[serde(default = "default_poll_interval")]
        poll_interval_secs: u64,
    },
    /// WebDAV collection (Nextcloud/ownCloud/Synology/…). Files are
    /// streamed over `GET` on demand — never copied locally.
    WebDav {
        /// Collection URL, e.g. `https://cloud.example.com/remote.php/dav/files/alice/docs/`.
        url: String,
        /// Basic-auth user; `password_env` names the env var with the password.
        /// Both optional for public/anonymous collections.
        #[serde(default)]
        username: Option<String>,
        #[serde(default)]
        password_env: Option<String>,
        #[serde(default = "default_true")]
        recursive: bool,
        /// Glob patterns on the collection-relative path (e.g. `*.pdf`).
        #[serde(default)]
        include: Vec<String>,
        #[serde(default)]
        exclude: Vec<String>,
        #[serde(default = "default_poll_interval")]
        poll_interval_secs: u64,
    },
    /// Web pages: a list of URLs fetched and stripped to text; pages are
    /// re-fetched on demand when viewed — never copied locally.
    Web {
        urls: Vec<String>,
        /// Follow same-host links one level deep (bounded to 50 pages).
        #[serde(default)]
        follow_links: bool,
        #[serde(default = "default_poll_interval")]
        poll_interval_secs: u64,
    },
    /// RSS 2.0 / Atom feed — every item becomes a document.
    Feed {
        url: String,
        /// Fetch and index the linked article instead of the entry summary.
        #[serde(default)]
        full_text: bool,
        #[serde(default = "default_poll_interval")]
        poll_interval_secs: u64,
    },
    /// S3-compatible object storage (AWS S3, MinIO, Garage, …). Objects
    /// are listed via `ListObjectsV2` and fetched over `GET` on demand —
    /// never copied locally. Credentials come from env vars.
    S3 {
        /// e.g. `https://s3.eu-central-1.amazonaws.com` or `http://minio:9000`.
        endpoint: String,
        bucket: String,
        #[serde(default = "default_s3_region")]
        region: String,
        /// Only objects under this key prefix are indexed.
        #[serde(default)]
        prefix: String,
        /// Env var names for the SigV4 key pair.
        access_key_env: String,
        secret_key_env: String,
        /// MinIO/custom endpoints need `/{bucket}/{key}` URLs.
        #[serde(default = "default_true")]
        path_style: bool,
        /// Glob filters on the object key (after `prefix`).
        #[serde(default)]
        include: Vec<String>,
        #[serde(default)]
        exclude: Vec<String>,
        #[serde(default = "default_poll_interval")]
        poll_interval_secs: u64,
    },
    /// Git host over REST (GitHub, Gitea, Forgejo — same API shape):
    /// the repo tree is listed via `git/trees?recursive=1`, blobs are
    /// fetched on demand — no local clone, nothing copied.
    Git {
        /// API base: `https://api.github.com` or `https://gitea.host/api/v1`.
        api_base: String,
        /// `owner/repo`.
        repo: String,
        /// Branch, tag or commit sha to index.
        #[serde(default = "default_git_ref", rename = "ref")]
        ref_name: String,
        /// Env var with a read access token (optional for public repos).
        #[serde(default)]
        token_env: Option<String>,
        /// Glob filters on the repo-relative path.
        #[serde(default)]
        include: Vec<String>,
        #[serde(default)]
        exclude: Vec<String>,
        #[serde(default = "default_poll_interval")]
        poll_interval_secs: u64,
    },
    /// CalDAV calendar (`VEVENT`) or CardDAV addressbook (`VCARD`)
    /// collection — REPORT lists entries, originals are fetched on
    /// demand. `kind` selects the query/report shape.
    CalDav {
        /// Collection URL, e.g. `https://dav.example.com/calendars/user/work/`.
        url: String,
        #[serde(default)]
        username: Option<String>,
        #[serde(default)]
        password_env: Option<String>,
        /// `caldav` (default) or `carddav`.
        #[serde(default = "default_dav_kind")]
        kind: String,
        #[serde(default = "default_poll_interval")]
        poll_interval_secs: u64,
    },
    /// Maildir mailbox directory (Dovecot, isync/mbsync, OfflineIMAP,
    /// KMail, notmuch …). Every file in `new`/`cur` is one RFC-822
    /// message; `tmp` and courier/dovecot state are ignored. Messages
    /// stay in place — indexing reads them, streaming re-reads on
    /// demand.
    Maildir {
        path: PathBuf,
        /// Also scan Maildir++ subfolders (`.<name>/{new,cur}`).
        #[serde(default = "default_true")]
        include_subfolders: bool,
        #[serde(default = "default_poll_interval")]
        poll_interval_secs: u64,
    },
}

impl<'de> Deserialize<'de> for SourceConfig {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        // capture the map generically so per-variant unknown keys can be
        // rejected — serde's deny_unknown_fields cannot work on
        // internally-tagged enums
        let v = serde_json::Value::deserialize(deserializer)?;
        let ty = v
            .get("type")
            .and_then(|t| t.as_str())
            .ok_or_else(|| serde::de::Error::missing_field("type"))?;
        let allowed: &[&str] = match ty {
            "file_system" => &["type", "path", "recursive", "include", "exclude", "watch"],
            "imap" => &[
                "type",
                "host",
                "port",
                "mailbox",
                "tls",
                "username",
                "password_env",
                "poll_interval_secs",
            ],
            "paperless" => &[
                "type",
                "url",
                "token_env",
                "query",
                "tags",
                "correspondent",
                "document_type",
                "poll_interval_secs",
            ],
            "web_dav" => &[
                "type",
                "url",
                "username",
                "password_env",
                "recursive",
                "include",
                "exclude",
                "poll_interval_secs",
            ],
            "web" => &["type", "urls", "follow_links", "poll_interval_secs"],
            "feed" => &["type", "url", "full_text", "poll_interval_secs"],
            "s3" => &[
                "type",
                "endpoint",
                "bucket",
                "region",
                "prefix",
                "access_key_env",
                "secret_key_env",
                "path_style",
                "include",
                "exclude",
                "poll_interval_secs",
            ],
            "git" => &[
                "type",
                "api_base",
                "repo",
                "ref",
                "token_env",
                "include",
                "exclude",
                "poll_interval_secs",
            ],
            "cal_dav" => &[
                "type",
                "url",
                "username",
                "password_env",
                "kind",
                "poll_interval_secs",
            ],
            "maildir" => &["type", "path", "include_subfolders", "poll_interval_secs"],
            other => {
                return Err(serde::de::Error::custom(format!(
                    "unknown source type `{other}`"
                )))
            }
        };
        if let Some(obj) = v.as_object() {
            for k in obj.keys() {
                if !allowed.contains(&k.as_str()) {
                    return Err(serde::de::Error::custom(format!(
                        "unknown field `{k}` for source type `{ty}`"
                    )));
                }
            }
        }
        #[derive(Deserialize)]
        #[serde(tag = "type", rename_all = "snake_case")]
        enum Raw {
            FileSystem {
                path: PathBuf,
                #[serde(default = "default_true")]
                recursive: bool,
                #[serde(default)]
                include: Vec<String>,
                #[serde(default)]
                exclude: Vec<String>,
                #[serde(default = "default_true")]
                watch: bool,
            },
            Imap {
                host: String,
                #[serde(default = "default_imap_port")]
                port: u16,
                #[serde(default = "default_mailbox")]
                mailbox: String,
                #[serde(default = "default_true")]
                tls: bool,
                username: String,
                password_env: String,
                #[serde(default = "default_poll_interval")]
                poll_interval_secs: u64,
            },
            Paperless {
                url: String,
                token_env: String,
                #[serde(default)]
                query: Option<String>,
                #[serde(default)]
                tags: Vec<i64>,
                #[serde(default)]
                correspondent: Option<i64>,
                #[serde(default)]
                document_type: Option<i64>,
                #[serde(default = "default_poll_interval")]
                poll_interval_secs: u64,
            },
            WebDav {
                url: String,
                #[serde(default)]
                username: Option<String>,
                #[serde(default)]
                password_env: Option<String>,
                #[serde(default = "default_true")]
                recursive: bool,
                #[serde(default)]
                include: Vec<String>,
                #[serde(default)]
                exclude: Vec<String>,
                #[serde(default = "default_poll_interval")]
                poll_interval_secs: u64,
            },
            Web {
                urls: Vec<String>,
                #[serde(default)]
                follow_links: bool,
                #[serde(default = "default_poll_interval")]
                poll_interval_secs: u64,
            },
            Feed {
                url: String,
                #[serde(default)]
                full_text: bool,
                #[serde(default = "default_poll_interval")]
                poll_interval_secs: u64,
            },
            S3 {
                endpoint: String,
                bucket: String,
                #[serde(default = "default_s3_region")]
                region: String,
                #[serde(default)]
                prefix: String,
                access_key_env: String,
                secret_key_env: String,
                #[serde(default = "default_true")]
                path_style: bool,
                #[serde(default)]
                include: Vec<String>,
                #[serde(default)]
                exclude: Vec<String>,
                #[serde(default = "default_poll_interval")]
                poll_interval_secs: u64,
            },
            Git {
                api_base: String,
                repo: String,
                #[serde(default = "default_git_ref", rename = "ref")]
                ref_name: String,
                #[serde(default)]
                token_env: Option<String>,
                #[serde(default)]
                include: Vec<String>,
                #[serde(default)]
                exclude: Vec<String>,
                #[serde(default = "default_poll_interval")]
                poll_interval_secs: u64,
            },
            CalDav {
                url: String,
                #[serde(default)]
                username: Option<String>,
                #[serde(default)]
                password_env: Option<String>,
                #[serde(default = "default_dav_kind")]
                kind: String,
                #[serde(default = "default_poll_interval")]
                poll_interval_secs: u64,
            },
            Maildir {
                path: PathBuf,
                #[serde(default = "default_true")]
                include_subfolders: bool,
                #[serde(default = "default_poll_interval")]
                poll_interval_secs: u64,
            },
        }
        let raw: Raw = serde_json::from_value(v).map_err(serde::de::Error::custom)?;
        Ok(match raw {
            Raw::FileSystem {
                path,
                recursive,
                include,
                exclude,
                watch,
            } => SourceConfig::FileSystem {
                path,
                recursive,
                include,
                exclude,
                watch,
            },
            Raw::Imap {
                host,
                port,
                mailbox,
                tls,
                username,
                password_env,
                poll_interval_secs,
            } => SourceConfig::Imap {
                host,
                port,
                mailbox,
                tls,
                username,
                password_env,
                poll_interval_secs,
            },
            Raw::Paperless {
                url,
                token_env,
                query,
                tags,
                correspondent,
                document_type,
                poll_interval_secs,
            } => SourceConfig::Paperless {
                url,
                token_env,
                query,
                tags,
                correspondent,
                document_type,
                poll_interval_secs,
            },
            Raw::WebDav {
                url,
                username,
                password_env,
                recursive,
                include,
                exclude,
                poll_interval_secs,
            } => SourceConfig::WebDav {
                url,
                username,
                password_env,
                recursive,
                include,
                exclude,
                poll_interval_secs,
            },
            Raw::Web {
                urls,
                follow_links,
                poll_interval_secs,
            } => SourceConfig::Web {
                urls,
                follow_links,
                poll_interval_secs,
            },
            Raw::Feed {
                url,
                full_text,
                poll_interval_secs,
            } => SourceConfig::Feed {
                url,
                full_text,
                poll_interval_secs,
            },
            Raw::S3 {
                endpoint,
                bucket,
                region,
                prefix,
                access_key_env,
                secret_key_env,
                path_style,
                include,
                exclude,
                poll_interval_secs,
            } => SourceConfig::S3 {
                endpoint,
                bucket,
                region,
                prefix,
                access_key_env,
                secret_key_env,
                path_style,
                include,
                exclude,
                poll_interval_secs,
            },
            Raw::Git {
                api_base,
                repo,
                ref_name,
                token_env,
                include,
                exclude,
                poll_interval_secs,
            } => SourceConfig::Git {
                api_base,
                repo,
                ref_name,
                token_env,
                include,
                exclude,
                poll_interval_secs,
            },
            Raw::CalDav {
                url,
                username,
                password_env,
                kind,
                poll_interval_secs,
            } => SourceConfig::CalDav {
                url,
                username,
                password_env,
                kind,
                poll_interval_secs,
            },
            Raw::Maildir {
                path,
                include_subfolders,
                poll_interval_secs,
            } => SourceConfig::Maildir {
                path,
                include_subfolders,
                poll_interval_secs,
            },
        })
    }
}

fn default_true() -> bool {
    true
}
fn default_imap_port() -> u16 {
    993
}
fn default_mailbox() -> String {
    "INBOX".into()
}
fn default_poll_interval() -> u64 {
    300
}
fn default_s3_region() -> String {
    "us-east-1".into()
}
fn default_git_ref() -> String {
    "HEAD".into()
}
fn default_dav_kind() -> String {
    "caldav".into()
}

/// A registered source with its identity.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Source {
    pub id: SourceId,
    pub name: String,
    pub config: SourceConfig,
}

impl Source {
    pub fn new(name: impl Into<String>, config: SourceConfig) -> Self {
        Source {
            id: SourceId::new(),
            name: name.into(),
            config,
        }
    }
}

/// Live sync status of a source.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SyncStatus {
    Pending,
    Scanning,
    Watching,
    Syncing,
    Idle,
    Error,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SourceState {
    pub source_id: SourceId,
    pub status: SyncStatus,
    pub files_total: u64,
    pub files_indexed: u64,
    pub last_sync: Option<DateTime<Utc>>,
    pub last_error: Option<String>,
}

impl SourceState {
    pub fn new(source_id: SourceId) -> Self {
        SourceState {
            source_id,
            status: SyncStatus::Pending,
            files_total: 0,
            files_indexed: 0,
            last_sync: None,
            last_error: None,
        }
    }
}

/// Backpressure level reported by the resource manager.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PressureLevel {
    Normal,
    Soft,
    Hard,
}

/// Search request parameters for the hybrid pipeline.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SearchRequest {
    pub query: String,
    #[serde(default = "default_limit")]
    pub limit: usize,
    /// Candidate count fetched per representation before fusion.
    /// `None` = engine default (`[retrieval] prefetch_factor` × limit,
    /// floor 64). `Some(0)` disables that channel's fetch.
    #[serde(default)]
    pub dense_candidates: Option<usize>,
    /// BM25 keyword candidates fused into RRF — hardens exact-term
    /// retrieval against embedding drift. `None` = engine default,
    /// `Some(0)` disables the channel.
    #[serde(default)]
    pub fts_candidates: Option<usize>,
    /// Reciprocal-rank-fusion constant. `None` = `[retrieval] rrf_k`.
    #[serde(default)]
    pub rrf_k: Option<f32>,
    /// Per-request fusion weight overrides (R1.4) — `None` falls back
    /// to `[retrieval] dense_weight`/`bm25_weight`; `0` disables the
    /// channel for this request. Precedence: request > config > 1.0.
    #[serde(default)]
    pub dense_weight: Option<f32>,
    #[serde(default)]
    pub bm25_weight: Option<f32>,
    /// Weight of the ColBERT MaxSim rescore in the final blended score
    /// (R2.5): `final = (1-w)·rrf_norm + w·maxsim_norm` over the rescore
    /// window. `None` = `[multivec] weight`; `0` disables the rescore
    /// stage (and its extra query); only active when `[multivec]`
    /// is enabled and the embedder returns token rows.
    #[serde(default)]
    pub colbert_weight: Option<f32>,
    /// How many fused candidates the cross-encoder reranker re-orders
    /// (0 disables the stage even when a reranker is attached).
    #[serde(default = "default_rerank_top")]
    pub rerank_top: usize,
    /// Ad-hoc document scope: include/exclude expression narrowing the
    /// result set. Intersected with the caller's granted scope — it can
    /// only ever *shrink* what the user may see.
    #[serde(default)]
    pub scope: Option<crate::scope::ScopeFilter>,
    /// Resolve the request scope from a stored filter id instead of an
    /// inline expression (the filter must be owned by or granted to the
    /// caller).
    #[serde(default, rename = "filterId", alias = "filter_id")]
    pub filter_id: Option<String>,
    /// MMR diversification strength — `0` preserves the plain reranked
    /// order exactly; `1` = pure relevance (also plain order), values in
    /// between trade relevance against dense-vector redundancy.
    #[serde(default)]
    pub mmr_lambda: f32,
    /// Query expansion: `"prf"` runs pseudo-relevance feedback — top
    /// terms of the round-1 hits join the query for a merged round 2.
    #[serde(default)]
    pub expand: Option<String>,
    /// HyDE: the server expands the query with a hypothetical answer
    /// document from the chat provider when one is configured.
    #[serde(default)]
    pub hyde: bool,
    /// Literal-match boost: query terms occurring verbatim in a chunk's
    /// text multiply its score by `1 + exact_boost * (fraction of terms
    /// matched + phrase bonus)`. `0` disables; default rewards exact
    /// wording over purely semantic neighbours.
    #[serde(default = "default_exact_boost")]
    pub exact_boost: f32,
    /// Search mode: `None`/`"hybrid"` runs the full dense+sparse+ColBERT
    /// pipeline; `"lexical"` skips every embedder and answers purely from
    /// the keyword index (BM25) — fast, deterministic, no model.
    #[serde(default)]
    pub mode: Option<String>,
}

fn default_limit() -> usize {
    10
}
fn default_rerank_top() -> usize {
    20
}
fn default_exact_boost() -> f32 {
    0.35
}

impl SearchRequest {
    pub fn new(query: impl Into<String>) -> Self {
        SearchRequest {
            query: query.into(),
            limit: default_limit(),
            dense_candidates: None,
            fts_candidates: None,
            rrf_k: None,
            dense_weight: None,
            bm25_weight: None,
            mmr_lambda: 0.0,
            expand: None,
            hyde: false,
            colbert_weight: None,
            rerank_top: default_rerank_top(),
            scope: None,
            filter_id: None,
            exact_boost: default_exact_boost(),
            mode: None,
        }
    }
}

/// One ranked result of the hybrid pipeline.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SearchHit {
    pub chunk_id: ChunkId,
    /// Position of the chunk inside its document — the context endpoint
    /// and the agent's `read_document` window key off this.
    pub chunk_index: u32,
    pub document_id: DocumentId,
    pub path: String,
    pub doc_type: DocType,
    pub page: u32,
    pub bbox: Option<BoundingBox>,
    pub line_range: Option<(u32, u32)>,
    pub text: String,
    /// Fused + rescored relevance score (higher is better).
    pub score: f32,
    pub rank: usize,
}

/// Metadata record for an indexed document.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DocumentRecord {
    pub id: DocumentId,
    pub source_id: SourceId,
    pub path: String,
    pub hash: String,
    pub doc_type: DocType,
    pub size: u64,
    pub modified: Option<DateTime<Utc>>,
    pub indexed_at: DateTime<Utc>,
    pub chunk_count: u32,
    pub metadata: HashMap<String, String>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bbox_normalizes_and_unions() {
        let b = BoundingBox::new(0.9, 0.8, 0.1, 0.2); // inverted
        assert_eq!(b.x0, 0.1);
        assert_eq!(b.y1, 0.8);
        let c = BoundingBox::new(1.5, -0.5, 2.0, 0.5); // clamped
        assert_eq!(c.x0, 1.0);
        assert_eq!(c.y0, 0.0);
        let u = b.union(&c);
        assert_eq!(u.x0, 0.1);
        assert_eq!(u.y0, 0.0);
        assert!(u.area() > 0.0);
        assert!(b.intersects(&u));
        assert!(!b.intersects(&BoundingBox::new(0.0, 0.9, 0.05, 1.0)));
    }

    #[test]
    fn doc_type_detection() {
        assert_eq!(DocType::from_extension("PDF"), DocType::Pdf);
        assert_eq!(DocType::from_extension("eml"), DocType::Email);
        assert_eq!(DocType::from_extension("docx"), DocType::Word);
        assert_eq!(DocType::from_extension("rs"), DocType::Code);
        assert_eq!(DocType::from_extension("xyz"), DocType::Unknown);
    }

    #[test]
    fn parsed_document_full_text() {
        let mut d = ParsedDocument::new("/a.pdf", DocType::Pdf);
        d.blocks.push(TextBlock::plain("hello"));
        d.blocks.push(TextBlock::plain("world"));
        assert_eq!(d.full_text(), "hello\n\nworld");
    }

    #[test]
    fn source_config_serde() {
        let fs = SourceConfig::FileSystem {
            path: PathBuf::from("/tmp/docs"),
            recursive: true,
            include: vec![],
            exclude: vec![],
            watch: true,
        };
        let json = serde_json::to_string(&fs).unwrap();
        assert!(json.contains("file_system"));
        let back: SourceConfig = serde_json::from_str(&json).unwrap();
        assert_eq!(back, fs);

        let imap_json =
            r#"{"type":"imap","host":"mail.example.com","username":"u","password_env":"PW"}"#;
        let imap: SourceConfig = serde_json::from_str(imap_json).unwrap();
        match imap {
            SourceConfig::Imap {
                port,
                mailbox,
                tls,
                poll_interval_secs,
                ..
            } => {
                assert_eq!(port, 993);
                assert_eq!(mailbox, "INBOX");
                assert!(tls);
                assert_eq!(poll_interval_secs, 300);
            }
            _ => panic!("wrong variant"),
        }
    }

    #[test]
    fn search_request_defaults() {
        let r = SearchRequest::new("hello");
        assert_eq!(r.limit, 10);
        // candidate counts / rrf_k / weights are Option — None means
        // "use the [retrieval] config default" (R1.4)
        assert_eq!(r.dense_candidates, None);
        assert_eq!(r.fts_candidates, None);
        assert_eq!(r.rrf_k, None);
        assert_eq!(r.dense_weight, None);
        assert_eq!(r.bm25_weight, None);
        let r2: SearchRequest = serde_json::from_str(r#"{"query":"x"}"#).unwrap();
        assert_eq!(r2.fts_candidates, None);
        // legacy serialized values still parse into Some(...)
        let r3: SearchRequest =
            serde_json::from_str(r#"{"query":"x","dense_candidates":32,"rrf_k":42.0}"#).unwrap();
        assert_eq!(r3.dense_candidates, Some(32));
        assert_eq!(r3.rrf_k, Some(42.0));
    }

    #[test]
    fn pressure_ordering() {
        assert!(PressureLevel::Hard > PressureLevel::Soft);
        assert!(PressureLevel::Soft > PressureLevel::Normal);
    }

    #[test]
    fn source_config_rejects_unknown_fields() {
        // the `crawl` typo must fail instead of silently keeping
        // follow_links = false
        let err = serde_json::from_str::<SourceConfig>(
            r#"{"type":"web","urls":["http://a.de"],"crawl":true}"#,
        )
        .unwrap_err();
        assert!(err.to_string().contains("crawl"), "{err}");

        // valid payload still parses
        let cfg = serde_json::from_str::<SourceConfig>(
            r#"{"type":"web","urls":["http://a.de"],"follow_links":true}"#,
        )
        .unwrap();
        match cfg {
            SourceConfig::Web { follow_links, .. } => assert!(follow_links),
            _ => panic!("wrong variant"),
        }
    }

    #[test]
    fn source_config_new_remote_variants() {
        let s3: SourceConfig = serde_json::from_str(
            r#"{"type":"s3","endpoint":"http://minio:9000","bucket":"docs",
                "access_key_env":"S3_AK","secret_key_env":"S3_SK"}"#,
        )
        .unwrap();
        match &s3 {
            SourceConfig::S3 {
                region,
                path_style,
                poll_interval_secs,
                ..
            } => {
                assert_eq!(region, "us-east-1");
                assert!(path_style);
                assert_eq!(*poll_interval_secs, 300);
            }
            _ => panic!("wrong variant"),
        }
        let git: SourceConfig = serde_json::from_str(
            r#"{"type":"git","api_base":"https://api.github.com","repo":"a/b","ref":"main"}"#,
        )
        .unwrap();
        match git {
            SourceConfig::Git { ref_name, .. } => assert_eq!(ref_name, "main"),
            _ => panic!("wrong variant"),
        }
        let cal: SourceConfig = serde_json::from_str(
            r#"{"type":"cal_dav","url":"https://dav.example.com/cal/","kind":"carddav"}"#,
        )
        .unwrap();
        match cal {
            SourceConfig::CalDav { kind, .. } => assert_eq!(kind, "carddav"),
            _ => panic!("wrong variant"),
        }
        // serialize round-trip keeps the tag
        let json = serde_json::to_string(&s3).unwrap();
        assert!(json.contains(r#""type":"s3""#), "{json}");
        let back: SourceConfig = serde_json::from_str(&json).unwrap();
        assert_eq!(back, s3);

        // unknown fields on the new variants are rejected too
        let err = serde_json::from_str::<SourceConfig>(
            r#"{"type":"s3","endpoint":"x","bucket":"b","access_key_env":"A","secret_key_env":"S","access_key":"raw"}"#,
        )
        .unwrap_err();
        assert!(err.to_string().contains("access_key"), "{err}");
        let err = serde_json::from_str::<SourceConfig>(
            r#"{"type":"git","api_base":"x","repo":"a/b","clone":true}"#,
        )
        .unwrap_err();
        assert!(err.to_string().contains("clone"), "{err}");
    }
}
