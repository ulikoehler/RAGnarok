use crate::error::{Error, Result};
use crate::model::Source;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

/// Root daemon configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct RagnarokConfig {
    /// Base directory for all persisted state (backups, models, telemetry).
    pub data_dir: PathBuf,
    pub server: ServerConfig,
    pub resources: ResourceConfig,
    pub crawler: CrawlerConfig,
    pub inference: InferenceConfig,
    pub storage: StorageConfig,
    pub retrieval: RetrievalConfig,
    pub multivec: MultivecConfig,
    pub email_dedup: EmailDedupConfig,
    #[serde(default)]
    pub sources: Vec<Source>,
}

/// Registry scheme tag stamped on `dedup_paragraphs.scheme` rows and
/// `documents.metadata["dedup.scheme"]` (R3.3/R4.1 staleness probe).
pub const EMAIL_DEDUP_SCHEME: &str = "dedup_v1";

/// Cross-document email quote dedup (`[email_dedup]`, epic R3 / R3.3).
/// When enabled, quoted paragraphs of `DocType::Email` documents that
/// are byte-identical (after conservative normalization) to content
/// already registered corpus-wide are excluded from the embedding
/// input — they stay in stored chunk text for display but produce no
/// vector points. The safety invariant: only exact duplicates are ever
/// skipped; unregistered or uncertain content is always indexed.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct EmailDedupConfig {
    /// Master switch — `false` reproduces pre-R3 indexing exactly.
    /// Default ON per the R3 design doc's rollout section
    /// (`quote_mode = "dedup"` is the documented default).
    pub enabled: bool,
    /// Quote depth at which registry dedup applies. Depth-0 quoted
    /// material (signatures, list footers) is always registry-checked —
    /// boilerplate dedup is the point — this bound only gates real
    /// `>`-style quote regions.
    pub min_quote_depth: u8,
    /// Quoted paragraphs longer than this many chars bypass dedup
    /// entirely (always embedded, never registered). `0` = no cap.
    /// The design doc does not specify a value; the cap exists so a
    /// pathological single-paragraph paste can't dominate registry
    /// decisions — default off until measured otherwise.
    pub max_paragraph_chars: usize,
    /// R3.5: prepend a bounded `» `-prefixed excerpt of the nearest
    /// preceding quoted paragraph to each *inline* reply segment
    /// (new text strictly between quoted segments). Content-free
    /// answers like "Ja, genau so." stay interpretable after dedup
    /// masks the quote. Hashes are computed on pure text before
    /// attachment, so excerpt cuts never fragment the registry.
    pub inline_context: bool,
    /// Per-excerpt character bound for [`Self::inline_context`] —
    /// char-counted like the chunker's token estimate, cut at a word
    /// boundary with an ellipsis. `0` disables excerpts.
    pub inline_context_max_chars: usize,
}

impl Default for EmailDedupConfig {
    fn default() -> Self {
        EmailDedupConfig {
            enabled: true,
            min_quote_depth: 1,
            max_paragraph_chars: 0,
            inline_context: true,
            inline_context_max_chars: 320,
        }
    }
}

impl EmailDedupConfig {
    /// Stable fingerprint of the index-time dedup policy (#66):
    /// everything that changes chunking or embedding input — the
    /// scheme version, the master switch (enable/disable transitions),
    /// eligibility gates and inline-context settings. Stamped per
    /// email document as `metadata["dedup.fp"]`; the unified staleness
    /// probe compares it against the live policy.
    pub fn index_fingerprint(&self) -> String {
        #[derive(serde::Serialize)]
        struct DedupPolicy<'a> {
            scheme: &'a str,
            enabled: bool,
            min_quote_depth: u8,
            max_paragraph_chars: usize,
            inline_context: bool,
            inline_context_max_chars: usize,
        }
        serde_json::to_string(&DedupPolicy {
            scheme: EMAIL_DEDUP_SCHEME,
            enabled: self.enabled,
            min_quote_depth: self.min_quote_depth,
            max_paragraph_chars: self.max_paragraph_chars,
            inline_context: self.inline_context,
            inline_context_max_chars: self.inline_context_max_chars,
        })
        .unwrap_or_default()
    }
}

/// Which token rows survive the row budget (R2.3). See
/// `ragnarok_inference::tokenselect` for semantics.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum TokenSelection {
    /// First `row_budget` rows — the control group.
    First,
    /// Evenly-spaced rows — coverage without a model signal. Default:
    /// the R2.1/R2.3 sweeps pick the shipped default from measurements.
    #[default]
    Uniform,
    /// Top rows by pre-normalization hidden-state L2 norm.
    Attention,
}

/// Multi-token (late-interaction) representation settings (`[multivec]`,
/// epic R2). `enabled` is the master switch: when false, embedders skip
/// token-row computation entirely (real savings — the ONNX forward pass
/// still runs for dense, but row extraction is skipped) and remote
/// backends are unaffected. Opt-in until R2.4/R2.5 land the storage and
/// rescore paths; `enabled = true` + a remote embedder is refused at
/// boot (remote APIs return dense only).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct MultivecConfig {
    pub enabled: bool,
    /// Row-selection strategy for document token rows (R2.3).
    pub selection: TokenSelection,
    /// Rows kept per document after selection — the CAP of the
    /// adaptive budget (R2.6): the effective per-chunk budget is
    /// `clamp(chunk_tokens * budget_ratio_percent / 100, min_rows,
    /// row_budget)` via `tokenselect::row_budget_for`. Minimum 8 —
    /// below that late interaction degenerates toward a single-vector
    /// model.
    pub row_budget: usize,
    /// Adaptive budget ratio (R2.6): rows ≈ token_count *
    /// `budget_ratio_percent` / 100, clamped to `[min_rows, row_budget]`.
    /// `100` + `min_rows = row_budget` reproduces the old fixed budget.
    pub budget_ratio_percent: u32,
    /// Floor of the adaptive budget — a chunk never gets fewer rows
    /// than this (when the doc type has multivec enabled at all).
    pub min_rows: usize,
    /// Per-document-type enablement (`[multivec.doc_types]`, R2.6):
    /// keys are `DocType` snake_case names (`pdf`, `email`, `code`, …)
    /// plus `default`; a type without its own key falls back to
    /// `default` (absent → `true`). Disabled types produce NO token
    /// rows — the embedder skips row extraction entirely, so they
    /// save both storage and the selection work. Unknown keys are a
    /// config error (validated in `RagnarokConfig::validate`).
    ///
    /// The shipped default enables EVERY type (empty table): the R2.6
    /// golden-set A/B showed disabling `code` cost far more quality
    /// than it saved — fs-doc nDCG 0.107 with code rows vs 0.029
    /// without. Disable a type only with corpus-specific evidence.
    #[serde(default)]
    pub doc_types: std::collections::BTreeMap<String, bool>,
    /// Default blend weight of the MaxSim rescore in the final score
    /// (R2.5): `final = (1 - w) * rrf_norm + w * maxsim_norm`, both
    /// signals top-anchored normalized to [0,1] over the rescore window.
    /// `0` disables the rescore stage (the extra multivec query is
    /// skipped); a request's `colbert_weight` overrides this.
    pub weight: f32,
    /// Fused candidates rescored per final hit — the window is
    /// `limit * rescore_factor`, floored at `rescore_min`.
    pub rescore_factor: usize,
    /// Minimum rescore window regardless of `limit * rescore_factor`.
    pub rescore_min: usize,
}

impl Default for MultivecConfig {
    fn default() -> Self {
        MultivecConfig {
            enabled: false,
            selection: TokenSelection::default(),
            row_budget: 64,
            budget_ratio_percent: 25,
            min_rows: 8,
            doc_types: std::collections::BTreeMap::new(),
            weight: 0.5,
            rescore_factor: 4,
            rescore_min: 32,
        }
    }
}

/// runtime_settings key holding the multivec index-policy fingerprint
/// (R2.6) — written by the ingest path, compared at boot.
pub const MULTIVEC_FP_KEY: &str = "multivec_index_fp";

/// Token-row representation version baked into the multivec policy
/// fingerprint (#60). ONNX token rows are native hidden-dim vectors
/// (no strided resampling); any future representation change must bump
/// this so `only_stale` reindex catches old rows.
pub const MULTIVEC_TOKEN_ROWS_REPRESENTATION: &str = "native_token_rows_v1";

impl MultivecConfig {
    /// Whether token rows are produced for `doc_type` (R2.6): the
    /// master `enabled` switch AND the per-type table (own key, else
    /// `default`, else true).
    pub fn enabled_for(&self, doc_type: crate::DocType) -> bool {
        if !self.enabled {
            return false;
        }
        self.doc_types
            .get(doc_type.config_key())
            .or_else(|| self.doc_types.get("default"))
            .copied()
            .unwrap_or(true)
    }

    /// Stable fingerprint of the INDEX-TIME policy (R2.6): everything
    /// that changes which/how-many rows get stored. Query-time knobs
    /// (`weight`, `rescore_*`) are deliberately excluded — changing
    /// them needs no reindex. Compared against the value persisted in
    /// `runtime_settings` at boot to warn about corpus drift.
    pub fn index_fingerprint(&self) -> String {
        #[derive(serde::Serialize)]
        struct IndexPolicy<'a> {
            /// Token-row representation version (#60): ONNX rows are
            /// native hidden-dim vectors, never strided 128d resamples.
            /// Bumping this flags pre-#60 multivec documents stale.
            token_rows: &'static str,
            enabled: bool,
            selection: TokenSelection,
            row_budget: usize,
            budget_ratio_percent: u32,
            min_rows: usize,
            doc_types: &'a std::collections::BTreeMap<String, bool>,
        }
        serde_json::to_string(&IndexPolicy {
            token_rows: MULTIVEC_TOKEN_ROWS_REPRESENTATION,
            enabled: self.enabled,
            selection: self.selection,
            row_budget: self.row_budget,
            budget_ratio_percent: self.budget_ratio_percent,
            min_rows: self.min_rows,
            doc_types: &self.doc_types,
        })
        .unwrap_or_default()
    }
}

/// External storage backends. `[storage.postgres]` is REQUIRED —
/// postgres is the only metadata system of record since S9 (epic S);
/// a missing section falls back to `RAGNAROK_PG_URL`, and boot fails
/// when neither resolves.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct StorageConfig {
    pub postgres: Option<PostgresConfig>,
    /// Qdrant server endpoint for the vector store (S5). Unlike postgres
    /// this is not opt-in — qdrant server is the only vector backend, so
    /// an absent section resolves to localhost defaults.
    pub qdrant: Option<QdrantConfig>,
}

impl StorageConfig {
    /// Effective qdrant settings: the `[storage.qdrant]` table when
    /// present, otherwise defaults (localhost gRPC, `chunks` collection).
    pub fn qdrant_config(&self) -> QdrantConfig {
        self.qdrant.clone().unwrap_or_default()
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct PostgresConfig {
    /// `postgres://user:pass@host:port/db` — contains credentials and is
    /// NEVER logged. Falls back to the `RAGNAROK_PG_URL` env var when
    /// unset; the config-file value wins over the env var.
    pub url: Option<String>,
    /// Maximum connections in the deadpool pool.
    pub pool_size: usize,
}

impl Default for PostgresConfig {
    fn default() -> Self {
        PostgresConfig {
            url: None,
            pool_size: 8,
        }
    }
}

impl PostgresConfig {
    /// Effective connection URL: config value first, then
    /// `RAGNAROK_PG_URL`. `None` when neither is set.
    pub fn resolved_url(&self) -> Option<String> {
        self.url
            .clone()
            .filter(|u| !u.trim().is_empty())
            .or_else(|| {
                std::env::var("RAGNAROK_PG_URL")
                    .ok()
                    .filter(|u| !u.trim().is_empty())
            })
    }
}

/// Qdrant server connection settings (`[storage.qdrant]`).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct QdrantConfig {
    /// gRPC endpoint, e.g. `http://127.0.0.1:6334` (qdrant's gRPC port —
    /// REST is 6333). Falls back to `RAGNAROK_QDRANT_URL`, then
    /// `http://127.0.0.1:6334`.
    pub url: Option<String>,
    /// Collection holding the chunk vectors. Default `chunks`.
    pub collection: Option<String>,
}

impl QdrantConfig {
    /// Effective gRPC URL: config value, then `RAGNAROK_QDRANT_URL`,
    /// then the localhost default. Always `Some` — qdrant server is a
    /// hard dependency since S5.
    pub fn resolved_url(&self) -> String {
        self.url
            .clone()
            .filter(|u| !u.trim().is_empty())
            .or_else(|| {
                std::env::var("RAGNAROK_QDRANT_URL")
                    .ok()
                    .filter(|u| !u.trim().is_empty())
            })
            .unwrap_or_else(|| "http://127.0.0.1:6334".to_string())
    }

    /// Effective collection name (default `chunks`).
    pub fn resolved_collection(&self) -> String {
        self.collection
            .clone()
            .filter(|c| !c.trim().is_empty())
            .unwrap_or_else(|| "chunks".to_string())
    }

    /// `scheme://host:port` rendering of the resolved URL for logs —
    /// strips any userinfo so credentials can never leak into output.
    pub fn endpoint_label(&self) -> String {
        let url = self.resolved_url();
        let after_scheme = url.split("://").nth(1).unwrap_or(&url);
        let authority = after_scheme.split('/').next().unwrap_or(after_scheme);
        let host_port = authority.rsplit('@').next().unwrap_or(authority);
        let scheme = url.split("://").next().unwrap_or("http");
        format!("{scheme}://{host_port}")
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ServerConfig {
    /// Bind address for the HTTP/WebSocket daemon.
    pub bind: String,
    /// Telemetry push interval in milliseconds.
    pub telemetry_interval_ms: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ResourceConfig {
    /// Fraction of total physical RAM strictly reserved for OS/user [0,1].
    pub reserve_fraction: f32,
    /// Upper bound on daemon usage as a fraction of total RAM [0,1].
    pub cap_fraction: f32,
    /// Absolute headroom: budget never exceeds `available - headroom`.
    pub headroom_bytes: u64,
    /// Bytes reserved for co-located services the daemon does not own
    /// (postgres + qdrant on the same host, compose stack) — subtracted
    /// from the final RAM budget so their growth can't starve the OS.
    pub external_reserve_bytes: u64,
    /// Usage fraction of budget where soft throttling engages.
    pub soft_fraction: f32,
    /// Usage fraction of budget where ingestion pauses entirely.
    pub hard_fraction: f32,
    /// Telemetry sampling interval.
    pub monitor_interval_ms: u64,
    /// Base number of concurrent ingestion permits.
    pub base_permits: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct CrawlerConfig {
    /// Filesystem event debounce window.
    pub debounce_ms: u64,
    /// Target chunk size bounds in approximate tokens.
    pub chunk_min_tokens: usize,
    pub chunk_max_tokens: usize,
    /// Fractional overlap between consecutive chunks [0,1).
    pub chunk_overlap: f32,
    /// File size cap; larger files are skipped.
    pub max_file_bytes: u64,
    /// Tesseract OCR for scans and images.
    pub ocr: OcrConfig,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct OcrConfig {
    /// Master switch — run tesseract for `image/*` docs and PDFs whose
    /// text layer is thinner than `pdf_text_threshold`.
    pub enabled: bool,
    /// tesseract binary (PATH lookup by default).
    pub binary: String,
    /// pdftoppm binary for PDF page rasterization.
    pub pdftoppm: String,
    /// Language packs, e.g. `eng` or `deu+eng`.
    pub lang: String,
    /// Render DPI for pdftoppm rasterization.
    pub dpi: u32,
    /// Per-page / per-image OCR timeout.
    pub timeout_secs: u64,
    /// PDFs whose extractable text is shorter than this are treated as
    /// scans and OCRed page by page.
    pub pdf_text_threshold: usize,
    /// Max pages to OCR in a single scanned PDF.
    pub max_pages: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct InferenceConfig {
    /// Which backend produces embeddings. `auto` (default) picks `onnx`
    /// when the feature is compiled and the model is already provisioned,
    /// `hashing` otherwise — no download is triggered implicitly.
    pub backend: InferenceBackend,
    /// ONNX Runtime execution provider for the `onnx` backend: `auto`
    /// (default — GPU when usable: CoreML on Apple Silicon, WebGPU/Dawn
    /// over Vulkan elsewhere; CPU otherwise), `cpu`, or an explicit
    /// provider name (`vulkan`, `webgpu`, `coreml`). Explicit names are
    /// hard-checked — an unavailable provider fails model load.
    pub provider: String,
    /// Embedding model id from the registry (`bge-m3`, `bge-m3-int8`,
    /// `multilingual-e5-small`, …). Determines the provisioned files,
    /// dense dimension, pooling and prompt prefixes. Changing models
    /// changes the embedding space — the index must be rebuilt.
    #[serde(default = "default_model_id")]
    pub model: String,
    /// Directory containing the ONNX model + tokenizer (backend = onnx).
    /// Defaults to `data_dir/models/{model}`.
    pub model_dir: Option<PathBuf>,
    /// Base URL model files are provisioned from — the file layout of the
    /// `BAAI/bge-m3` `onnx/` export is expected (`{base}/onnx/model.onnx`
    /// etc.). Empty = pinned default (HuggingFace).
    pub model_url: Option<String>,
    /// Optional SHA-256 pin for `model.onnx` when mirroring from a custom
    /// `model_url`. The built-in default base pins every file already.
    pub model_sha256: Option<String>,
    /// Download missing model files automatically at startup (backend =
    /// onnx) and via `POST /inference/model/download`.
    #[serde(default = "default_true")]
    pub auto_provision: bool,
    /// Cross-encoder rerank stage after fusion (top `rerank_top`
    /// candidates per query). Needs the `onnx` feature and the
    /// `Xenova/bge-reranker-base` int8 model — provisioned under
    /// `reranker_dir` (default `data_dir/models/bge-reranker`).
    #[serde(default = "default_true")]
    pub rerank: bool,
    /// Reranker model directory override.
    pub reranker_dir: Option<PathBuf>,
    /// Mirror base URL for the reranker manifest.
    pub reranker_url: Option<String>,
    /// Optional SHA-256 pin for the reranker `model.onnx`.
    pub reranker_sha256: Option<String>,
    /// Base URL of an OpenAI-compatible embeddings API (backend =
    /// remote) — `{remote_url}/embeddings` is POSTed. Default
    /// `https://api.openai.com/v1`; point at a local server
    /// (Ollama/LM Studio/vLLM) to keep text on the machine.
    pub remote_url: Option<String>,
    /// Model name sent as `model` in the embeddings request — required
    /// when `backend = remote` (`text-embedding-3-small`, `nomic-embed-text`, …).
    pub remote_model: Option<String>,
    /// Optional `dimensions` parameter passed through to the API (only
    /// OpenAI v3 models support it). Unset = provider default; the true
    /// dimension is learned from the first response either way.
    pub remote_dimensions: Option<usize>,
    /// API key sent as `Authorization: Bearer …` — empty/absent means
    /// no auth header (local servers need none). Precedence at boot:
    /// this field → `remote_api_key_env` → `remote_embed_key`
    /// runtime setting (written by the UI via PUT /inference).
    pub remote_api_key: Option<String>,
    /// Env var to read the API key from when `remote_api_key` is unset
    /// (default `OPENAI_API_KEY`).
    pub remote_api_key_env: Option<String>,
    /// Prepended to query texts before embedding (some servers expose
    /// models that need a task prefix, e.g. `search_query:` for
    /// nomic-embed-text on Ollama).
    pub remote_query_prefix: Option<String>,
    /// Prepended to document texts (e.g. `search_document:`).
    pub remote_document_prefix: Option<String>,
    /// Number of concurrent inference workers.
    pub workers: usize,
    /// Maximum texts per internal batch.
    pub batch_size: usize,
    /// Cap on candidate token rows materialized per text — the pool
    /// `[multivec] row_budget` selects from (R2.3). Must be >=
    /// `multivec.row_budget` when multivec is enabled.
    pub max_colbert_tokens: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InferenceBackend {
    /// Resolve at boot: `onnx` when compiled + model ready, else `hashing`.
    Auto,
    /// Deterministic local embedder (no model download; development/testing).
    Hashing,
    /// BGE-M3 via ONNX Runtime (requires model files in `model_dir`).
    Onnx,
    /// Remote embedding over an OpenAI-compatible HTTP API
    /// (`POST {remote_url}/embeddings`) — OpenAI, OpenRouter, Ollama,
    /// LM Studio, vLLM, … Document text leaves the machine.
    Remote,
}

impl Default for RagnarokConfig {
    fn default() -> Self {
        RagnarokConfig {
            data_dir: default_data_dir(),
            server: ServerConfig::default(),
            resources: ResourceConfig::default(),
            crawler: CrawlerConfig::default(),
            inference: InferenceConfig::default(),
            storage: StorageConfig::default(),
            retrieval: RetrievalConfig::default(),
            multivec: MultivecConfig::default(),
            email_dedup: EmailDedupConfig::default(),
            sources: Vec::new(),
        }
    }
}

impl Default for ServerConfig {
    fn default() -> Self {
        ServerConfig {
            bind: "127.0.0.1:7878".into(),
            telemetry_interval_ms: 250,
        }
    }
}

impl Default for ResourceConfig {
    fn default() -> Self {
        ResourceConfig {
            reserve_fraction: 0.30,
            cap_fraction: 0.70,
            headroom_bytes: 2 * 1024 * 1024 * 1024, // 2 GiB
            external_reserve_bytes: 1024 * 1024 * 1024, // 1 GiB
            soft_fraction: 0.75,
            hard_fraction: 0.90,
            monitor_interval_ms: 1000,
            base_permits: 8,
        }
    }
}

impl Default for CrawlerConfig {
    fn default() -> Self {
        CrawlerConfig {
            debounce_ms: 500,
            chunk_min_tokens: 256,
            chunk_max_tokens: 512,
            chunk_overlap: 0.15,
            max_file_bytes: 512 * 1024 * 1024,
            ocr: OcrConfig::default(),
        }
    }
}

impl Default for OcrConfig {
    fn default() -> Self {
        OcrConfig {
            enabled: true,
            binary: "tesseract".into(),
            pdftoppm: "pdftoppm".into(),
            lang: "eng".into(),
            dpi: 300,
            timeout_secs: 60,
            pdf_text_threshold: 32,
            max_pages: 50,
        }
    }
}

/// Retrieval-channel settings (`[retrieval]`). Channel composition and
/// fusion weights are configuration (R1.4).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct RetrievalConfig {
    /// Fusion strategy over per-channel candidate lists.
    pub fusion: FusionMode,
    /// Reciprocal-rank-fusion constant (`score += w / (k + rank)`).
    pub rrf_k: f32,
    /// Fusion weight of the dense ANN channel; `0` disables it.
    pub dense_weight: f32,
    /// Fusion weight of the BM25 lexical channel; `0` disables it.
    pub bm25_weight: f32,
    /// Per-channel candidate overfetch vs the final top-k — the
    /// request's `dense_candidates`/`fts_candidates` override this
    /// (floor: 64 candidates so small limits still fuse well).
    pub prefetch_factor: usize,
    pub bm25: Bm25Config,
}

impl Default for RetrievalConfig {
    fn default() -> Self {
        RetrievalConfig {
            fusion: FusionMode::default(),
            rrf_k: 60.0,
            dense_weight: 1.0,
            bm25_weight: 1.0,
            prefetch_factor: 4,
            bm25: Bm25Config::default(),
        }
    }
}

/// Fusion strategy — strict-parsed. R1.6 evaluated qdrant's
/// server-side prefetch+RRF and kept application-side fusion
/// (`docs/redesign/spikes/R1.6-fusion-location.md`); `server` is
/// rejected.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FusionMode {
    /// Application-side weighted reciprocal rank fusion (R1.4).
    #[default]
    Rrf,
}

/// BM25 lexical-channel parameters (`[retrieval.bm25]`).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Bm25Config {
    /// Sparse-vector flavor: `sparse` = application-computed BM25 weights
    /// stored as a named sparse vector (R1.2, the default); `fulltext`
    /// = qdrant payload text index scored server-side (R1.3). Switching
    /// flavors on an existing index is refused at engine open — points
    /// carry only one lexical representation, so a change requires a
    /// full reindex.
    pub flavor: Bm25Flavor,
    /// Snowball stemmer language for the `fulltext` flavor's payload
    /// text index (e.g. `"english"`, `"german"`); ignored by `sparse`.
    pub language: String,
    /// BM25 term-frequency saturation.
    pub k1: f32,
    /// BM25 document-length normalization strength.
    pub b: f32,
    /// Chunks per batch for the R1.7 IDF-refresh job.
    pub refresh_batch: usize,
    /// Automatic IDF refresh cadence in hours; `0` = manual only.
    pub auto_refresh_interval_hours: u64,
}

impl Default for Bm25Config {
    fn default() -> Self {
        Bm25Config {
            flavor: Bm25Flavor::Sparse,
            language: "english".into(),
            k1: 1.2,
            b: 0.75,
            refresh_batch: 500,
            auto_refresh_interval_hours: 0,
        }
    }
}

/// Snowball stemmer languages qdrant's `fulltext` BM25 index accepts
/// (rust-stemmers set). Validated at config load so a typo fails fast
/// instead of surfacing as a qdrant index-creation error at boot.
pub const SNOWBALL_LANGUAGES: &[&str] = &[
    "arabic",
    "danish",
    "dutch",
    "english",
    "finnish",
    "french",
    "german",
    "greek",
    "hungarian",
    "italian",
    "norwegian",
    "portuguese",
    "romanian",
    "russian",
    "spanish",
    "swedish",
    "tamil",
    "turkish",
];

/// BM25 backend flavor — strict-parsed: unknown values fail config load.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Bm25Flavor {
    /// App-side BM25 weights → qdrant named sparse vector `bm25`.
    #[default]
    Sparse,
    /// Qdrant payload `text` index with server-side BM25 scoring (R1.3).
    Fulltext,
}

/// Subset of crawler/resource settings that can be changed at runtime
/// via `PUT /api/v1/settings/runtime`; persisted as one JSON blob in
/// `runtime_settings`. Changes apply to *new* ingests — already indexed
/// chunks keep their original shape.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct RuntimeConfig {
    pub chunk_min_tokens: usize,
    pub chunk_max_tokens: usize,
    pub chunk_overlap: f32,
    pub max_file_bytes: u64,
    /// tesseract on/off — flips the image parser + PDF scan fallback.
    pub ocr_enabled: bool,
    /// tesseract language packs.
    pub ocr_lang: String,
    /// Resource pressure thresholds (0..1, soft < hard).
    pub soft_fraction: f32,
    pub hard_fraction: f32,
    /// Base ingestion permits.
    pub base_permits: usize,
    /// API rate limit in requests/minute per identity (0 = unlimited).
    pub rate_limit_per_min: u32,
}

impl RuntimeConfig {
    /// Derive the runtime surface from the boot configuration.
    pub fn from_config(c: &CrawlerConfig, r: &ResourceConfig) -> Self {
        RuntimeConfig {
            chunk_min_tokens: c.chunk_min_tokens,
            chunk_max_tokens: c.chunk_max_tokens,
            chunk_overlap: c.chunk_overlap,
            max_file_bytes: c.max_file_bytes,
            ocr_enabled: c.ocr.enabled,
            ocr_lang: c.ocr.lang.clone(),
            soft_fraction: r.soft_fraction,
            hard_fraction: r.hard_fraction,
            base_permits: r.base_permits,
            rate_limit_per_min: 0,
        }
    }

    pub fn validate(&self) -> Result<()> {
        if self.chunk_min_tokens == 0
            || self.chunk_min_tokens > self.chunk_max_tokens
            || self.chunk_max_tokens > 8192
        {
            return Err(Error::InvalidInput(
                "chunk token bounds must satisfy 0 < min <= max <= 8192".into(),
            ));
        }
        if !(0.0..1.0).contains(&self.chunk_overlap) {
            return Err(Error::InvalidInput("chunk_overlap must be in [0,1)".into()));
        }
        if self.max_file_bytes == 0 {
            return Err(Error::InvalidInput("max_file_bytes must be > 0".into()));
        }
        if self.ocr_lang.trim().is_empty() {
            return Err(Error::InvalidInput("ocr_lang must not be empty".into()));
        }
        if !(0.05..=0.98).contains(&self.soft_fraction)
            || !(0.05..=0.99).contains(&self.hard_fraction)
            || self.soft_fraction >= self.hard_fraction
        {
            return Err(Error::InvalidInput(
                "pressure fractions must satisfy 0.05 <= soft < hard <= 0.99".into(),
            ));
        }
        if self.rate_limit_per_min > 100_000 {
            return Err(Error::InvalidInput(
                "rate_limit_per_min must be <= 100000".into(),
            ));
        }
        if self.base_permits == 0 || self.base_permits > 256 {
            return Err(Error::InvalidInput(
                "base_permits must be in 1..=256".into(),
            ));
        }
        Ok(())
    }
}

impl Default for RuntimeConfig {
    fn default() -> Self {
        Self::from_config(&CrawlerConfig::default(), &ResourceConfig::default())
    }
}

impl Default for InferenceConfig {
    fn default() -> Self {
        InferenceConfig {
            backend: InferenceBackend::Auto,
            provider: "auto".into(),
            model: default_model_id(),
            model_dir: None,
            model_url: None,
            model_sha256: None,
            auto_provision: true,
            rerank: true,
            reranker_dir: None,
            reranker_url: None,
            reranker_sha256: None,
            remote_url: None,
            remote_model: None,
            remote_dimensions: None,
            remote_api_key: None,
            remote_api_key_env: None,
            remote_query_prefix: None,
            remote_document_prefix: None,
            workers: 2,
            batch_size: 8,
            max_colbert_tokens: 512,
        }
    }
}

fn default_true() -> bool {
    true
}

fn default_model_id() -> String {
    "bge-m3".into()
}

/// `~/.local/share/ragnarok` on Linux, platform equivalent elsewhere.
pub fn default_data_dir() -> PathBuf {
    dirs::data_local_dir()
        .unwrap_or_else(|| PathBuf::from("."))
        .join("ragnarok")
}

/// `~/.config/ragnarok/config.toml`.
pub fn default_config_path() -> PathBuf {
    dirs::config_dir()
        .unwrap_or_else(|| PathBuf::from("."))
        .join("ragnarok")
        .join("config.toml")
}

/// Known-misplaced config keys → targeted boot error (R4.2). Strict
/// `deny_unknown_fields` parsing would otherwise surface serde's generic
/// "unknown field" message; this pre-scan recognizes keys users
/// plausibly write for retired/relocated concepts and says where the
/// value actually lives. Format: `(table, leaf_key, hint)` — matched
/// against the `[table]` header in effect when `leaf_key =` appears.
/// The redesign series removed NO config keys (verified against the
/// pre-series config), so this list covers relocation traps, not true
/// removals; add real retired keys here when one lands.
const KEY_HINTS: &[(&str, &str, &str)] = &[
    (
        "retrieval",
        "sparse_weight",
        "the hashing-sparse channel was retired (R1.5) — lexical ranking \
         weight is `bm25_weight`",
    ),
    (
        "retrieval",
        "lexical_weight",
        "the lexical channel is BM25 — use `bm25_weight`",
    ),
    (
        "retrieval",
        "colbert_weight",
        "`colbert_weight` is a per-request search field, not config — the \
         config default lives at `[multivec] weight`",
    ),
];

/// Scan raw TOML for [`KEY_HINTS`] before strict deserialization so a
/// misplaced/retired key produces an actionable error instead of
/// serde's generic "unknown field".
fn scan_key_hints(text: &str) -> Result<()> {
    let mut table = String::new();
    for line in text.lines() {
        let t = line.trim();
        if t.starts_with('[') {
            // `[a.b]` or `[[a.b]]` — normalize to the dotted table path
            table = t
                .trim_start_matches('[')
                .trim_end_matches(']')
                .trim()
                .to_string();
            continue;
        }
        if t.is_empty() || t.starts_with('#') {
            continue;
        }
        let Some((key, _)) = t.split_once('=') else {
            continue;
        };
        let key = key.trim().trim_matches('"');
        for (sec, k, hint) in KEY_HINTS {
            if table == *sec && key == *k {
                return Err(Error::Config(format!(
                    "config key '{sec}.{k}' is not valid — {hint} \
                     (see docs/deployment.md)"
                )));
            }
        }
    }
    Ok(())
}

impl RagnarokConfig {
    pub fn load(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path)
            .map_err(|e| Error::Config(format!("cannot read {}: {e}", path.display())))?;
        scan_key_hints(&text)?;
        toml::from_str(&text)
            .map_err(|e| Error::Config(format!("invalid config {}: {e}", path.display())))
    }

    /// Load config if it exists, otherwise return defaults.
    pub fn load_or_default(path: &Path) -> Result<Self> {
        if path.exists() {
            Self::load(path)
        } else {
            Ok(Self::default())
        }
    }

    pub fn save(&self, path: &Path) -> Result<()> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let text = toml::to_string_pretty(self)
            .map_err(|e| Error::Config(format!("cannot serialize config: {e}")))?;
        std::fs::write(path, text)?;
        Ok(())
    }

    /// Validate numeric invariants; called once at startup.
    pub fn validate(&self) -> Result<()> {
        let r = &self.resources;
        if !(0.0..1.0).contains(&r.reserve_fraction) {
            return Err(Error::Config("reserve_fraction must be in [0,1)".into()));
        }
        if !(0.0..=1.0).contains(&r.cap_fraction) {
            return Err(Error::Config("cap_fraction must be in [0,1]".into()));
        }
        if r.soft_fraction >= r.hard_fraction {
            return Err(Error::Config(
                "soft_fraction must be < hard_fraction".into(),
            ));
        }
        let c = &self.crawler;
        if c.chunk_min_tokens == 0 || c.chunk_min_tokens >= c.chunk_max_tokens {
            return Err(Error::Config(
                "chunk_min_tokens must be > 0 and < chunk_max_tokens".into(),
            ));
        }
        if !(0.0..1.0).contains(&c.chunk_overlap) {
            return Err(Error::Config("chunk_overlap must be in [0,1)".into()));
        }
        if let Some(pg) = &self.storage.postgres {
            if pg.resolved_url().is_none() {
                return Err(Error::Config(
                    "[storage.postgres] requires `url` or the RAGNAROK_PG_URL env var \
                     — v2 stores metadata in postgres + vectors in qdrant (compose \
                     stack, see docs/deployment.md)"
                        .into(),
                ));
            }
            if pg.pool_size == 0 || pg.pool_size > 256 {
                return Err(Error::Config(
                    "storage.postgres.pool_size must be in 1..=256".into(),
                ));
            }
        }
        let ret = &self.retrieval;
        if !ret.rrf_k.is_finite() || ret.rrf_k <= 0.0 {
            return Err(Error::Config("retrieval.rrf_k must be > 0".into()));
        }
        for (name, w) in [
            ("dense_weight", ret.dense_weight),
            ("bm25_weight", ret.bm25_weight),
        ] {
            if !w.is_finite() || w < 0.0 {
                return Err(Error::Config(format!(
                    "retrieval.{name} must be a finite number >= 0"
                )));
            }
        }
        if ret.dense_weight == 0.0 && ret.bm25_weight == 0.0 {
            return Err(Error::Config(
                "retrieval: at least one channel weight must be > 0".into(),
            ));
        }
        if ret.prefetch_factor == 0 || ret.prefetch_factor > 1000 {
            return Err(Error::Config(
                "retrieval.prefetch_factor must be in 1..=1000".into(),
            ));
        }
        let lang = ret.bm25.language.as_str();
        if !SNOWBALL_LANGUAGES.contains(&lang) {
            return Err(Error::Config(format!(
                "retrieval.bm25.language '{lang}' is not a supported Snowball \
                 stemmer ({})",
                SNOWBALL_LANGUAGES.join(", ")
            )));
        }
        if self.multivec.enabled {
            if self.multivec.row_budget > self.inference.max_colbert_tokens
                || self.multivec.row_budget < 8
            {
                return Err(Error::Config(format!(
                    "multivec.row_budget {} outside 8..={} \
                     (>= 8 sane minimum; <= inference.max_colbert_tokens candidate pool)",
                    self.multivec.row_budget, self.inference.max_colbert_tokens
                )));
            }
            if !(0.0..=1.0).contains(&self.multivec.weight) {
                return Err(Error::Config(format!(
                    "multivec.weight {} outside 0.0..=1.0",
                    self.multivec.weight
                )));
            }
            if self.multivec.rescore_factor == 0 || self.multivec.rescore_factor > 1000 {
                return Err(Error::Config(
                    "multivec.rescore_factor must be in 1..=1000".into(),
                ));
            }
            if self.multivec.rescore_min == 0 || self.multivec.rescore_min > 100_000 {
                return Err(Error::Config(
                    "multivec.rescore_min must be in 1..=100000".into(),
                ));
            }
            if self.multivec.budget_ratio_percent > 100 {
                return Err(Error::Config(
                    "multivec.budget_ratio_percent must be in 0..=100".into(),
                ));
            }
            if self.multivec.min_rows == 0 || self.multivec.min_rows > self.multivec.row_budget {
                return Err(Error::Config(format!(
                    "multivec.min_rows {} outside 1..={} (must not exceed row_budget cap)",
                    self.multivec.min_rows, self.multivec.row_budget
                )));
            }
            for key in self.multivec.doc_types.keys() {
                if key != "default" && !crate::DocType::KEYS.contains(&key.as_str()) {
                    return Err(Error::Config(format!(
                        "multivec.doc_types key '{key}' is not a doc type \
                         ({} or 'default')",
                        crate::DocType::KEYS.join(", ")
                    )));
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_config_is_valid() {
        RagnarokConfig::default().validate().unwrap();
    }

    #[test]
    fn config_toml_roundtrip() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("config.toml");
        let mut cfg = RagnarokConfig::default();
        cfg.server.bind = "0.0.0.0:9999".into();
        cfg.crawler.chunk_max_tokens = 300;
        cfg.save(&path).unwrap();
        let loaded = RagnarokConfig::load(&path).unwrap();
        assert_eq!(loaded.server.bind, "0.0.0.0:9999");
        assert_eq!(loaded.crawler.chunk_max_tokens, 300);
        assert_eq!(loaded.resources.reserve_fraction, 0.30);
        assert_eq!(loaded.resources.headroom_bytes, 2 * 1024 * 1024 * 1024);
    }

    #[test]
    fn partial_toml_uses_defaults() {
        let cfg: RagnarokConfig = toml::from_str(
            r#"
            [server]
            bind = "127.0.0.1:1234"
            "#,
        )
        .unwrap();
        assert_eq!(cfg.server.bind, "127.0.0.1:1234");
        assert_eq!(cfg.crawler.debounce_ms, 500);
        assert!(cfg.sources.is_empty());
    }

    #[test]
    fn ocr_config_defaults_and_overrides() {
        let cfg: RagnarokConfig = toml::from_str("").unwrap();
        assert!(cfg.crawler.ocr.enabled);
        assert_eq!(cfg.crawler.ocr.binary, "tesseract");
        assert_eq!(cfg.crawler.ocr.pdf_text_threshold, 32);
        let cfg: RagnarokConfig = toml::from_str(
            r#"
            [crawler.ocr]
            enabled = false
            lang = "deu+eng"
            dpi = 200
            "#,
        )
        .unwrap();
        assert!(!cfg.crawler.ocr.enabled);
        assert_eq!(cfg.crawler.ocr.lang, "deu+eng");
        assert_eq!(cfg.crawler.ocr.dpi, 200);
        // unknown keys inside [crawler.ocr] are rejected too
        assert!(toml::from_str::<RagnarokConfig>("[crawler.ocr]\nfrobnicate=1\n").is_err());
    }

    #[test]
    fn bm25_defaults_and_strict_flavor() {
        // fresh deployment: sparse flavor is the effective default
        let cfg = RagnarokConfig::default();
        assert_eq!(cfg.retrieval.bm25.flavor, Bm25Flavor::Sparse);
        assert_eq!(cfg.retrieval.bm25.language, "english");
        assert_eq!(cfg.retrieval.bm25.k1, 1.2);
        assert_eq!(cfg.retrieval.bm25.b, 0.75);
        assert_eq!(cfg.retrieval.bm25.refresh_batch, 500);
        assert_eq!(cfg.retrieval.bm25.auto_refresh_interval_hours, 0);

        let cfg: RagnarokConfig = toml::from_str(
            r#"
            [retrieval.bm25]
            flavor = "fulltext"
            k1 = 1.5
            "#,
        )
        .unwrap();
        assert_eq!(cfg.retrieval.bm25.flavor, Bm25Flavor::Fulltext);
        assert_eq!(cfg.retrieval.bm25.k1, 1.5);

        // snowball language is configurable; unknown values fail at
        // validate() rather than at qdrant index creation
        let mut cfg = RagnarokConfig::default();
        cfg.retrieval.bm25.language = "german".into();
        cfg.validate().unwrap();
        cfg.retrieval.bm25.language = "klingon".into();
        assert!(cfg.validate().is_err());

        // unknown flavor values fail strict parsing
        assert!(
            toml::from_str::<RagnarokConfig>("[retrieval.bm25]\nflavor = \"bogus\"\n").is_err()
        );
        // unknown keys inside [retrieval.bm25] are rejected too
        assert!(toml::from_str::<RagnarokConfig>("[retrieval.bm25]\nfrobnicate = 1\n").is_err());

        // R1.6: server-side fusion was evaluated and rejected — the
        // enum rejects "server" strictly (see
        // docs/redesign/spikes/R1.6-fusion-location.md)
        let cfg = toml::from_str::<RagnarokConfig>("[retrieval]\nfusion = \"rrf\"\n").unwrap();
        assert_eq!(cfg.retrieval.fusion, FusionMode::Rrf);
        assert!(toml::from_str::<RagnarokConfig>("[retrieval]\nfusion = \"server\"\n").is_err());
    }

    #[test]
    fn validate_rejects_bad_values() {
        let mut cfg = RagnarokConfig::default();
        cfg.resources.soft_fraction = 0.95;
        cfg.resources.hard_fraction = 0.90;
        assert!(cfg.validate().is_err());

        let mut cfg = RagnarokConfig::default();
        cfg.crawler.chunk_min_tokens = 512;
        cfg.crawler.chunk_max_tokens = 256;
        assert!(cfg.validate().is_err());

        let mut cfg = RagnarokConfig::default();
        cfg.crawler.chunk_overlap = 1.5;
        assert!(cfg.validate().is_err());
    }

    #[test]
    fn multivec_row_budget_bounds() {
        // disabled: budget is irrelevant
        let mut cfg = RagnarokConfig::default();
        cfg.multivec.row_budget = 0;
        assert!(cfg.validate().is_ok());

        // enabled: below the sane minimum fails
        let mut cfg = RagnarokConfig::default();
        cfg.multivec.enabled = true;
        cfg.multivec.row_budget = 4;
        assert!(cfg.validate().is_err());

        // enabled: above the candidate pool fails
        let mut cfg = RagnarokConfig::default();
        cfg.multivec.enabled = true;
        cfg.multivec.row_budget = 4096;
        assert!(cfg.validate().is_err());

        // enabled: in-range passes
        let mut cfg = RagnarokConfig::default();
        cfg.multivec.enabled = true;
        cfg.multivec.row_budget = 64;
        assert!(cfg.validate().is_ok());
    }

    #[test]
    fn multivec_rescore_bounds() {
        // disabled: rescore knobs are irrelevant
        let mut cfg = RagnarokConfig::default();
        cfg.multivec.weight = 2.0;
        cfg.multivec.rescore_factor = 0;
        assert!(cfg.validate().is_ok());

        // enabled: weight outside [0,1] fails
        let mut cfg = RagnarokConfig::default();
        cfg.multivec.enabled = true;
        cfg.multivec.weight = 1.5;
        assert!(cfg.validate().is_err());

        // enabled: zero rescore_factor fails
        let mut cfg = RagnarokConfig::default();
        cfg.multivec.enabled = true;
        cfg.multivec.rescore_factor = 0;
        assert!(cfg.validate().is_err());

        // enabled: defaults pass
        let mut cfg = RagnarokConfig::default();
        cfg.multivec.enabled = true;
        assert!(cfg.validate().is_ok());
    }

    #[test]
    fn multivec_adaptive_budget_bounds() {
        // enabled: ratio above 100 fails
        let mut cfg = RagnarokConfig::default();
        cfg.multivec.enabled = true;
        cfg.multivec.budget_ratio_percent = 101;
        assert!(cfg.validate().is_err());

        // enabled: min_rows above the cap fails
        let mut cfg = RagnarokConfig::default();
        cfg.multivec.enabled = true;
        cfg.multivec.min_rows = 65; // row_budget default is 64
        assert!(cfg.validate().is_err());

        // enabled: min_rows = 0 fails
        let mut cfg = RagnarokConfig::default();
        cfg.multivec.enabled = true;
        cfg.multivec.min_rows = 0;
        assert!(cfg.validate().is_err());

        // enabled: boundary values pass (ratio 0 = floor-only mode)
        let mut cfg = RagnarokConfig::default();
        cfg.multivec.enabled = true;
        cfg.multivec.budget_ratio_percent = 0;
        cfg.multivec.min_rows = 8;
        assert!(cfg.validate().is_ok());
    }

    #[test]
    fn multivec_doc_types_table() {
        // parses: per-type keys + default
        let cfg: RagnarokConfig = toml::from_str(
            r#"
            [multivec]
            enabled = true
            [multivec.doc_types]
            code = false
            default = true
            "#,
        )
        .unwrap();
        assert_eq!(cfg.multivec.doc_types.get("code"), Some(&false));
        assert_eq!(cfg.multivec.doc_types.get("default"), Some(&true));
        assert!(cfg.validate().is_ok());
        assert!(!cfg.multivec.enabled_for(crate::DocType::Code));
        assert!(cfg.multivec.enabled_for(crate::DocType::Email));

        // unknown doc-type key fails validation (typo guard)
        let mut cfg = RagnarokConfig::default();
        cfg.multivec.enabled = true;
        cfg.multivec.doc_types.insert("c0de".into(), false);
        assert!(cfg.validate().is_err());
    }

    #[test]
    fn multivec_fingerprint_covers_index_policy_only() {
        let mut a = MultivecConfig {
            enabled: true,
            ..MultivecConfig::default()
        };
        let fp_a = a.index_fingerprint();
        // query-time knobs must NOT move the fingerprint
        a.weight = 0.9;
        a.rescore_factor = 9;
        a.rescore_min = 99;
        assert_eq!(a.index_fingerprint(), fp_a);
        // index-time knobs must
        a.row_budget = 32;
        assert_ne!(a.index_fingerprint(), fp_a);
        a.row_budget = 64;
        a.budget_ratio_percent = 50;
        assert_ne!(a.index_fingerprint(), fp_a);
        a.budget_ratio_percent = 25;
        a.doc_types.insert("email".into(), false);
        assert_ne!(a.index_fingerprint(), fp_a);
        // disabled vs enabled differ (enabling on an old corpus warns)
        a.enabled = false;
        assert_ne!(a.index_fingerprint(), fp_a);
        // #60: representation version is baked in so pre-native docs flag
        assert!(fp_a.contains(MULTIVEC_TOKEN_ROWS_REPRESENTATION));
    }

    #[test]
    fn dedup_fingerprint_covers_every_index_policy_knob() {
        let base = EmailDedupConfig::default();
        let fp = base.index_fingerprint();
        assert_eq!(fp, EmailDedupConfig::default().index_fingerprint());
        let mut c = base.clone();
        c.enabled = false;
        assert_ne!(c.index_fingerprint(), fp, "enable/disable transition");
        let mut c = base.clone();
        c.min_quote_depth = 2;
        assert_ne!(c.index_fingerprint(), fp);
        let mut c = base.clone();
        c.max_paragraph_chars = 500;
        assert_ne!(c.index_fingerprint(), fp);
        let mut c = base.clone();
        c.inline_context = false;
        assert_ne!(c.index_fingerprint(), fp);
        let mut c = base.clone();
        c.inline_context_max_chars = 120;
        assert_ne!(c.index_fingerprint(), fp);
        assert!(fp.contains(EMAIL_DEDUP_SCHEME), "scheme is fingerprinted");
    }

    #[test]
    fn multivec_unknown_selection_fails_parse() {
        let err = toml::from_str::<RagnarokConfig>(
            r#"
            [multivec]
            enabled = true
            selection = "bogus"
            "#,
        )
        .unwrap_err();
        assert!(
            err.to_string().contains("bogus") || err.to_string().contains("selection"),
            "{err}"
        );
    }

    #[test]
    fn unknown_keys_are_rejected() {
        // misplaced data_dir under [storage] must not be silently ignored
        let err = toml::from_str::<RagnarokConfig>(
            r#"
            [storage]
            data_dir = "/tmp/x"
            "#,
        )
        .unwrap_err();
        assert!(err.to_string().contains("unknown field"), "{err}");

        let err = toml::from_str::<RagnarokConfig>(
            r#"
            [resources]
            mem_soft_ratio = 0.5
            "#,
        )
        .unwrap_err();
        assert!(err.to_string().contains("mem_soft_ratio"), "{err}");
    }

    #[test]
    fn inference_provisioning_defaults() {
        // missing keys: auto_provision stays ON, urls/hashes stay None
        let cfg: RagnarokConfig = toml::from_str(
            r#"
            [inference]
            backend = "onnx"
            "#,
        )
        .unwrap();
        assert_eq!(cfg.inference.backend, InferenceBackend::Onnx);
        assert!(cfg.inference.auto_provision);
        assert!(cfg.inference.model_url.is_none());
        assert!(cfg.inference.model_sha256.is_none());

        // explicit override parses
        let cfg: RagnarokConfig = toml::from_str(
            r#"
            [inference]
            backend = "onnx"
            auto_provision = false
            model_url = "https://mirror.local/bge-m3"
            model_sha256 = "abc123"
            "#,
        )
        .unwrap();
        assert!(!cfg.inference.auto_provision);
        assert_eq!(
            cfg.inference.model_url.as_deref(),
            Some("https://mirror.local/bge-m3")
        );
    }

    #[test]
    fn storage_postgres_config() {
        // unknown keys inside [storage.postgres] are rejected
        let err = toml::from_str::<RagnarokConfig>(
            r#"
            [storage.postgres]
            typo_key = 1
            url = "postgres://u:p@127.0.0.1:5432/db"
            "#,
        )
        .unwrap_err();
        assert!(err.to_string().contains("unknown field"), "{err}");

        // section parses; pool_size defaults to 8
        let cfg: RagnarokConfig = toml::from_str(
            r#"
            [storage.postgres]
            url = "postgres://u:p@127.0.0.1:5432/db"
            "#,
        )
        .unwrap();
        let pg = cfg.storage.postgres.as_ref().unwrap();
        assert_eq!(pg.pool_size, 8);
        assert_eq!(
            pg.resolved_url().as_deref(),
            Some("postgres://u:p@127.0.0.1:5432/db")
        );
    }

    #[test]
    fn storage_qdrant_config() {
        let cfg: RagnarokConfig = toml::from_str(
            "[storage.qdrant]\nurl = \"http://qdrant:6334\"\ncollection = \"docs\"\n",
        )
        .unwrap();
        let q = cfg.storage.qdrant_config();
        assert_eq!(q.resolved_url(), "http://qdrant:6334");
        assert_eq!(q.resolved_collection(), "docs");

        // absent section → localhost gRPC default + `chunks` collection
        let cfg2: RagnarokConfig = toml::from_str("").unwrap();
        let q2 = cfg2.storage.qdrant_config();
        assert_eq!(q2.resolved_url(), "http://127.0.0.1:6334");
        assert_eq!(q2.resolved_collection(), "chunks");
    }

    #[test]
    fn storage_postgres_env_fallback() {
        // env supplies the URL when config omits it; config wins when both
        std::env::set_var("RAGNAROK_PG_URL", "postgres://e:p@h:5432/envdb");
        let cfg: RagnarokConfig = toml::from_str("[storage.postgres]\n").unwrap();
        let pg = cfg.storage.postgres.as_ref().unwrap();
        assert_eq!(
            pg.resolved_url().as_deref(),
            Some("postgres://e:p@h:5432/envdb")
        );
        cfg.validate().unwrap();

        let cfg2: RagnarokConfig =
            toml::from_str("[storage.postgres]\nurl = \"postgres://c:p@h:5432/cfgdb\"\n").unwrap();
        assert_eq!(
            cfg2.storage
                .postgres
                .as_ref()
                .unwrap()
                .resolved_url()
                .as_deref(),
            Some("postgres://c:p@h:5432/cfgdb")
        );
        std::env::remove_var("RAGNAROK_PG_URL");

        // section present but no url anywhere → validation error
        let cfg3: RagnarokConfig = toml::from_str("[storage.postgres]\n").unwrap();
        assert!(cfg3.validate().is_err());
    }

    #[test]
    fn derived_paths() {
        let cfg = RagnarokConfig::default();
        assert!(cfg.data_dir.ends_with("ragnarok"));
    }

    /// R4.2: known-misplaced keys produce targeted errors naming the
    /// real config home instead of serde's generic "unknown field".
    #[test]
    fn key_hints_produce_targeted_errors() {
        let dir = tempfile::tempdir().unwrap();
        for (toml, needle) in [
            (
                "[retrieval]\nsparse_weight = 0.5\n",
                "retrieval.sparse_weight",
            ),
            (
                "[retrieval]\nlexical_weight = 0.5\n",
                "retrieval.lexical_weight",
            ),
            (
                "[retrieval]\ncolbert_weight = 0.5\n",
                "retrieval.colbert_weight",
            ),
        ] {
            let p = dir
                .path()
                .join(format!("cfg-{}.toml", needle.replace('.', "_")));
            std::fs::write(&p, toml).unwrap();
            let err = RagnarokConfig::load(&p).unwrap_err().to_string();
            assert!(err.contains(needle), "{err} missing {needle}");
            assert!(err.contains("docs/deployment.md"), "{err}");
        }
        // the same leaf under a DIFFERENT table is not a hint hit —
        // it falls through to the generic strict-parse error
        let p = dir.path().join("cfg-other.toml");
        std::fs::write(&p, "[multivec]\ncolbert_weight = 0.5\n").unwrap();
        let err = RagnarokConfig::load(&p).unwrap_err().to_string();
        assert!(!err.contains("is not valid —"), "{err}");

        // a clean config still loads
        let p = dir.path().join("cfg-ok.toml");
        std::fs::write(&p, "[retrieval]\nbm25_weight = 1.0\n").unwrap();
        assert!(RagnarokConfig::load(&p).is_ok());
    }
}
