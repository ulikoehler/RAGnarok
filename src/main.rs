//! RAGnarök daemon entrypoint — CLI, lifecycle manager, graceful shutdown.
//!
//! ```text
//! ragnarok serve [--config FILE]          run the daemon (default)
//! ragnarok index <path> [--name N]        one-shot: index a directory and exit
//! ragnarok digest <path> [--kind K]       one-shot: digest any directory
//!                                         (auto-detects maildir vs plain fs)
//! ragnarok sources                        list configured sources
//! ragnarok search <query> [-n LIMIT]      run a hybrid search and print hits
//! ragnarok passwd <user> [--password PW]  reset a user password (offline)
//! ragnarok restore-backup <file> [--yes]  restore a metadata backup
//! ```

use anyhow::Result;
use clap::{Parser, Subcommand, ValueEnum};
use ragnarok_core::{
    default_config_path, InferenceBackend, RagnarokConfig, SearchRequest, Source, SourceConfig,
};
use ragnarok_crawler::IngestPipeline;
use ragnarok_inference::{Embedder, HashingEmbedder, InferencePool};
use ragnarok_resource::ResourceMonitor;
use ragnarok_server::{self, AppState};
use ragnarok_store::SearchEngine;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::broadcast;
use tokio_util::sync::CancellationToken;

#[derive(Parser)]
#[command(
    name = "ragnarok",
    version,
    about = "RAGnarök — embedded hybrid vector search & RAG engine"
)]
struct Cli {
    /// Path to config.toml (default: ~/.config/ragnarok/config.toml)
    #[arg(long, global = true)]
    config: Option<PathBuf>,
    /// Override the data directory
    #[arg(long, global = true)]
    data_dir: Option<PathBuf>,
    /// Override the HTTP bind address (overrides [server] bind)
    #[arg(long, global = true)]
    bind: Option<String>,
    #[command(subcommand)]
    command: Option<Command>,
}

#[derive(Subcommand)]
enum Command {
    /// Run the daemon: REST + WebSocket API, watchers, IMAP pollers
    Serve,
    /// Index a directory once and exit (no watcher, no server)
    Index {
        path: PathBuf,
        #[arg(long, default_value = "cli-index")]
        name: String,
        /// Keep watching for changes after the initial scan
        #[arg(long)]
        watch: bool,
    },
    /// Digest a directory once and exit — auto-detects Maildir layout
    /// (cur/new subdirs) and ingests it as a maildir source, otherwise
    /// falls back to a plain filesystem scan. Use --kind to override.
    Digest {
        path: PathBuf,
        /// Source kind override (default: auto-detect)
        #[arg(long, value_enum)]
        kind: Option<DigestKind>,
        #[arg(long, default_value = "cli-digest")]
        name: String,
        /// Keep polling (maildir) or watching (fs) after the first pass
        #[arg(long)]
        follow: bool,
    },
    /// Benchmark embedding models on synthetic email-sized texts.
    /// Generates made-up mails in representative size classes, runs them
    /// through the real preprocess→chunk→embed_batch pipeline, and
    /// reports per-model throughput. Tests every model downloaded under
    /// data_dir/models/ (or --models subset); --download fetches missing
    /// ones first.
    Benchmark {
        /// Comma-separated model ids to test (default: all downloaded)
        #[arg(long, value_delimiter = ',')]
        models: Vec<String>,
        /// Provision models that aren't downloaded yet
        #[arg(long)]
        download: bool,
        /// Execution provider (default: auto — each model runs on the
        /// largest Vulkan GPU when its graph fits the device-local
        /// budget, else on CPU; pass a name to force one)
        #[arg(long, default_value = "auto")]
        provider: String,
        /// Synthetic mails per size class
        #[arg(long, default_value = "6")]
        mails: usize,
        /// Minimum benchmark seconds per model (corpus loops until then)
        #[arg(long, default_value = "12")]
        secs: u64,
        /// Texts per embed_batch call (default: inference.batch_size)
        #[arg(long)]
        batch_size: Option<usize>,
    },
    /// List registered sources
    Sources,
    /// Run a hybrid search against the local index
    Search {
        query: String,
        #[arg(short = 'n', long, default_value = "10")]
        limit: usize,
    },
    /// MCP stdio proxy: newline-delimited JSON-RPC → POST /api/mcp.
    /// Env: RAGNAROK_API (default http://127.0.0.1:7901), RAGNAROK_TOKEN
    /// (session token or ragk_… API key).
    Mcp,
    /// Reset a user's password — works offline against the data dir,
    /// no running daemon needed. All sessions of the user are
    /// invalidated. Password order: --password flag, then
    /// RAGNAROK_NEW_PASSWORD env, else a random one is generated
    /// and printed once.
    Passwd {
        username: String,
        #[arg(long)]
        password: Option<String>,
    },
    /// Per-mechanism storage report (R0.1): postgres per-table sizes,
    /// qdrant collection estimate, corpus stats, amplification ratios.
    /// Read-only — never writes except --out. JSON schema versioned
    /// (`"schema": 1`) for R0.4 baseline diffs.
    StorageReport {
        /// Machine-readable JSON on stdout
        #[arg(long)]
        json: bool,
        /// Also write the JSON report to this path
        #[arg(long)]
        out: Option<PathBuf>,
    },
    /// Restore a metadata backup — DESTRUCTIVE: every metadata table is
    /// wiped and rebuilt from the file. Vectors are not part of the
    /// backup; reindex afterwards. Format is auto-detected:
    /// `*.pgdump.gz` → postgres logical restore (stop the daemon first
    /// to avoid racing writers); sqlite `.db` images are rejected —
    /// the backend was removed in S9. Confirmation prompt unless --yes.
    RestoreBackup {
        /// Backup file produced by `POST /api/v1/admin/backup`
        file: PathBuf,
        /// Skip the interactive "type restore" confirmation
        #[arg(long)]
        yes: bool,
    },
    /// Clear the boot-fatal index locks (`vector_dim` and
    /// `bm25_flavor_active` in postgres `runtime_settings`) and drop
    /// the configured qdrant collection so a changed embedding model /
    /// dense dimension or BM25 flavor can boot and reindex from
    /// scratch. DESTRUCTIVE: all vectors are dropped (metadata stays
    /// in postgres — reindex afterwards). Stop the daemon first.
    /// Confirmation prompt unless --yes.
    #[command(alias = "reset-index")]
    ResetIndexLocks {
        /// Skip the interactive confirmation
        #[arg(long)]
        yes: bool,
        /// Keep the qdrant collection (clears the postgres locks only —
        /// drop the collection yourself if dim/flavor changed)
        #[arg(long)]
        keep_collection: bool,
    },
}

/// `--kind` for `ragnarok digest`: pin the source type instead of the
/// auto-detection (Maildir layout → maildir, anything else → fs).
#[derive(ValueEnum, Clone, Copy, Debug)]
enum DigestKind {
    /// Maildir when the dir has `new`/`cur`/`tmp` subdirs, else fs scan
    Auto,
    /// Force the maildir source even without the marker subdirs
    Maildir,
    /// Force a plain filesystem scan
    Fs,
}

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_writer(std::io::stderr)
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| "ragnarok=info,tower_http=warn".into()),
        )
        .init();

    let cli = Cli::parse();
    let config_path = cli.config.unwrap_or_else(default_config_path);
    let mut cfg = RagnarokConfig::load_or_default(&config_path)?;
    if let Some(d) = cli.data_dir {
        cfg.data_dir = d;
    }
    if let Some(b) = cli.bind {
        cfg.server.bind = b;
    }
    cfg.validate()?;
    std::fs::create_dir_all(&cfg.data_dir)?;

    match cli.command.unwrap_or(Command::Serve) {
        Command::Serve => serve(cfg, &config_path).await,
        Command::Index { path, name, watch } => index(path, name, watch, cfg).await,
        Command::Digest {
            path,
            kind,
            name,
            follow,
        } => digest(path, kind, name, follow, cfg).await,
        Command::Benchmark {
            models,
            download,
            provider,
            mails,
            secs,
            batch_size,
        } => benchmark(models, download, provider, mails, secs, batch_size, cfg).await,
        Command::Sources => sources(cfg).await,
        Command::Search { query, limit } => search(query, limit, cfg).await,
        Command::Mcp => mcp_stdio().await,
        Command::Passwd { username, password } => passwd(&username, password, &cfg).await,
        Command::StorageReport { json, out } => storage_report(json, out, &cfg).await,
        Command::RestoreBackup { file, yes } => restore_backup(file, yes, &cfg).await,
        Command::ResetIndexLocks {
            yes,
            keep_collection,
        } => reset_index_locks(yes, keep_collection, &cfg).await,
    }
}

/// `ragnarok reset-index-locks` (#65) — the executable recovery path for
/// the boot-fatal `vector_dim` / `bm25_flavor_active` locks. The locks
/// live in postgres, not qdrant, so dropping the collection alone left
/// the daemon refusing to boot before any reindex could run. This
/// clears both settings and (unless `--keep-collection`) drops the
/// qdrant collection in one guarded step.
async fn reset_index_locks(yes: bool, keep_collection: bool, cfg: &RagnarokConfig) -> Result<()> {
    let qdrant = cfg.storage.qdrant_config();
    let collection = qdrant.resolved_collection();
    let what = if keep_collection {
        format!("clear index locks vector_dim + bm25_flavor_active (keeping qdrant collection '{collection}')")
    } else {
        format!("clear index locks vector_dim + bm25_flavor_active and DROP qdrant collection '{collection}' (all vectors)")
    };
    anyhow::ensure!(yes || confirm_reset(&what)?, "aborted — nothing changed");
    // #73: drop the collection BEFORE clearing the postgres locks. The
    // locks are the only boot-fatal protection against serving stale
    // vectors; if the drop fails (qdrant unreachable, API error) the
    // command must leave them untouched so the daemon keeps refusing
    // to boot. The ordering is retry-safe both ways: a failed drop
    // changes nothing, and a crash after a successful drop re-runs
    // cleanly because `drop_collection` reports a missing collection
    // as a no-op before the locks are cleared.
    if keep_collection {
        println!(
            "kept qdrant collection '{collection}' — drop it manually if the dense \
             dimension or BM25 flavor changed"
        );
    } else {
        let dropped = ragnarok_store::drop_collection(&qdrant.resolved_url(), &collection)
            .await
            .map_err(|e| {
                anyhow::anyhow!(
                    "dropping qdrant collection '{collection}' failed: {e} — \
                     index locks were NOT cleared; fix qdrant and re-run \
                     `ragnarok reset-index-locks` (retry is safe)"
                )
            })?;
        if dropped {
            println!("dropped qdrant collection '{collection}'");
        } else {
            println!("qdrant collection '{collection}' did not exist");
        }
    }
    let meta = open_metadata(cfg).await?;
    for key in ["vector_dim", "bm25_flavor_active"] {
        let prev = meta.get_setting(key).await?;
        meta.delete_setting(key).await?;
        match prev {
            Some(v) => println!("cleared {key} = {v}"),
            None => println!("{key} was not set"),
        }
    }
    println!(
        "done — update the config to the new model/flavor, start the daemon, \
         then run POST /api/v1/admin/reindex"
    );
    Ok(())
}

/// Interactive gate for destructive index reset — requires typing the
/// literal word `reset`. Returns Err on anything else (incl. EOF).
fn confirm_reset(what: &str) -> Result<bool> {
    use std::io::Write;
    eprint!("About to {what} — this cannot be undone.\nType 'reset' to continue: ");
    std::io::stderr().flush()?;
    let mut s = String::new();
    std::io::stdin().read_line(&mut s)?;
    Ok(s.trim() == "reset")
}

/// `ragnarok restore-backup` — see the subcommand docs. The backup
/// format is sniffed from magic bytes, not the extension; only the
/// postgres `.pgdump.gz` format is restorable since S9.
async fn restore_backup(file: PathBuf, yes: bool, cfg: &RagnarokConfig) -> Result<()> {
    use std::io::Read;
    let mut head = [0u8; 16];
    let n = std::fs::File::open(&file)?.read(&mut head)?;
    let magic = &head[..n];
    let is_gzip = magic.starts_with(&[0x1f, 0x8b]);
    let is_sqlite = magic.starts_with(b"SQLite format 3");
    let pg_url = cfg
        .storage
        .postgres
        .clone()
        .unwrap_or_default()
        .resolved_url();

    if is_gzip {
        anyhow::ensure!(
            pg_url.is_some(),
            "{} is a postgres dump but [storage.postgres] is not configured",
            file.display()
        );
        anyhow::ensure!(
            yes || confirm_restore("replace ALL postgres metadata tables")?,
            "aborted"
        );
        let meta = open_metadata(cfg).await?;
        let rep = meta.restore_from(&file).await?;
        let total: u64 = rep.tables.iter().map(|(_, n)| n).sum();
        println!(
            "restored {total} rows across {} tables (schema v{})",
            rep.tables.len(),
            rep.schema_version
        );
        for (t, n) in &rep.tables {
            println!("  {t}: {n}");
        }
        for t in &rep.missing_tables {
            println!("  warning: table {t} absent from backup — left empty");
        }
        println!("note: vectors are not backed up — run a reindex to rebuild the index");
        return Ok(());
    }

    anyhow::ensure!(
        is_sqlite,
        "unrecognized backup format — expected a .pgdump.gz postgres dump \
         (got {})",
        file.display()
    );
    anyhow::bail!(
        "sqlite backups are no longer supported — the sqlite backend was \
         removed in S9 and v1 data is not migrated (fresh-install only). \
         See docs/deployment.md"
    );
}

/// Interactive gate for destructive restores — requires typing the
/// literal word `restore`. Returns Err on anything else (incl. EOF).
fn confirm_restore(what: &str) -> Result<bool> {
    use std::io::Write;
    eprint!("About to {what} — this cannot be undone.\nType 'restore' to continue: ");
    std::io::stderr().flush()?;
    let mut s = String::new();
    std::io::stdin().read_line(&mut s)?;
    Ok(s.trim() == "restore")
}

/// `ragnarok mcp`: newline-delimited JSON-RPC on stdin → POST /api/mcp
/// → response lines on stdout. Lets MCP clients (Claude Desktop, Cursor)
/// reach the daemon's tool surface without holding a session.
async fn mcp_stdio() -> Result<()> {
    let api = std::env::var("RAGNAROK_API")
        .unwrap_or_else(|_| "http://127.0.0.1:7901".into())
        .trim_end_matches('/')
        .to_owned();
    let token = std::env::var("RAGNAROK_TOKEN")
        .map_err(|_| anyhow::anyhow!("RAGNAROK_TOKEN env var required (session or ragk_ key)"))?;
    let client = reqwest::Client::new();
    let url = format!("{api}/api/mcp");
    use std::io::BufRead;
    let mut stdin = std::io::BufReader::new(std::io::stdin());
    let mut line = String::new();
    loop {
        line.clear();
        if stdin.read_line(&mut line)? == 0 {
            return Ok(()); // EOF
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let resp = client
            .post(&url)
            .bearer_auth(&token)
            .header("content-type", "application/json")
            .body(trimmed.to_owned())
            .send()
            .await?;
        if resp.status() == reqwest::StatusCode::ACCEPTED {
            continue; // notification-only → no output
        }
        let text = resp.text().await?;
        println!("{text}");
        use std::io::Write;
        std::io::stdout().flush()?;
    }
}

/// `inference.backend = "auto"` (the default) resolves to `onnx` when the
/// feature is compiled and the model is already provisioned — otherwise
/// `hashing`. `auto` never downloads on its own: the model arrives via
/// `POST /inference/model/download` (setup wizard / settings), and the
/// next restart then silently upgrades to real semantics.
fn resolve_backend(
    cfg: &RagnarokConfig,
    provisioner: &ragnarok_inference::Provisioner,
) -> InferenceBackend {
    match cfg.inference.backend {
        InferenceBackend::Auto => {
            if ragnarok_inference::ONNX_COMPILED
                && ragnarok_inference::Provisioner::ready_in(provisioner.dir())
            {
                InferenceBackend::Onnx
            } else {
                InferenceBackend::Hashing
            }
        }
        b => b,
    }
}

/// Open the metadata backend — postgres is the ONLY store since S9.
/// `[storage.postgres] url` or `RAGNAROK_PG_URL` must resolve; a legacy
/// v1 sqlite database in the data dir is detected and reported (v1 data
/// is never migrated — fresh installs only, per the ratified decision).
async fn open_metadata(cfg: &RagnarokConfig) -> Result<Arc<ragnarok_store::MetadataStore>> {
    let pg = cfg.storage.postgres.clone().unwrap_or_default();
    let legacy_db = cfg.data_dir.join("ragnarok.db");
    let Some(url) = pg.resolved_url() else {
        if legacy_db.exists() {
            anyhow::bail!(
                "found a legacy sqlite database at {} — v1 data is NOT \
                 migrated (fresh-install only). Configure [storage.postgres] \
                 url or RAGNAROK_PG_URL for a fresh postgres database; see \
                 docs/deployment.md",
                legacy_db.display()
            );
        }
        anyhow::bail!(
            "postgres metadata store is required — set [storage.postgres] url \
             in the config or the RAGNAROK_PG_URL environment variable \
             (see docs/deployment.md)"
        );
    };
    if legacy_db.exists() {
        tracing::warn!(
            path = %legacy_db.display(),
            "legacy sqlite database present — ignored (postgres is the only \
             backend; v1 data is not migrated)"
        );
    }
    Ok(Arc::new(
        ragnarok_store::MetadataStore::connect(&url, pg.pool_size).await?,
    ))
}

/// `[multivec] enabled` requires token rows — remote APIs return dense
/// only, so the combination is refused loudly at boot (R2.2).
fn check_multivec_backend(backend: InferenceBackend, multivec_enabled: bool) -> Result<()> {
    if multivec_enabled && backend == InferenceBackend::Remote {
        anyhow::bail!(
            "multivec.enabled requires a local embedder (onnx/hashing) —              remote APIs return dense vectors only, so token rows cannot              be produced. Disable [multivec] or switch inference.backend."
        );
    }
    Ok(())
}

/// Build the embedder for the resolved backend — provisioning the ONNX
/// model first when it is missing and `auto_provision` allows.
async fn build_embedder(
    backend: InferenceBackend,
    cfg: &RagnarokConfig,
    spec: &'static ragnarok_inference::ModelSpec,
    provisioner: &Arc<ragnarok_inference::Provisioner>,
    meta: &ragnarok_store::MetadataStore,
    events: &broadcast::Sender<ragnarok_core::TelemetryEvent>,
    cancel: CancellationToken,
) -> Result<Arc<dyn Embedder>> {
    check_multivec_backend(backend, cfg.multivec.enabled)?;
    match backend {
        InferenceBackend::Hashing => Ok(Arc::new(HashingEmbedder::new(
            cfg.inference.max_colbert_tokens,
            cfg.multivec.clone(),
        ))),
        #[cfg(feature = "onnx")]
        InferenceBackend::Onnx => {
            if !ragnarok_inference::Provisioner::ready_in(provisioner.dir()) {
                if !cfg.inference.auto_provision {
                    anyhow::bail!(
                        "onnx model missing in {} and inference.auto_provision is off",
                        provisioner.dir().display()
                    );
                }
                tracing::info!(
                    "onnx model missing — provisioning into {}",
                    provisioner.dir().display()
                );
                provisioner.download(Some(events), cancel).await?;
            }
            // `auto` honors a remembered GPU death: a device that lost its
            // driver once (OOM → VK_ERROR_DEVICE_LOST) would just crash
            // again — start on CPU instead. Explicit provider names bypass
            // the marker: the user asked for that provider deliberately.
            let mut provider = cfg.inference.provider.clone();
            let mut remembered_death: Option<String> = None;
            if provider.eq_ignore_ascii_case("auto") {
                if let Ok(Some(reason)) = meta.get_setting("gpu_dead").await {
                    tracing::warn!(
                        reason = %reason,
                        "GPU provider died in a previous run — starting on CPU \
                         (clear the 'gpu_dead' setting or set inference.provider to retry)"
                    );
                    provider = "cpu".into();
                    remembered_death = Some(reason);
                }
                // fit check: even a living GPU can't run a model whose
                // graph + workspace exceeds its device-local heap —
                // skip it before the first forward OOMs the driver
                if remembered_death.is_none() {
                    let gpu = ragnarok_inference::gpu_probe::device_local_budget();
                    let bytes =
                        ragnarok_inference::onnx::model_bytes(provisioner.dir()).unwrap_or(0);
                    if let Some(why) = gpu_fit_skip_reason(gpu.as_ref(), bytes) {
                        tracing::warn!(reason = %why, "starting on CPU \
                             (set inference.provider to force the GPU anyway)");
                        provider = "cpu".into();
                    }
                }
            }
            let emb = ragnarok_inference::onnx::OnnxEmbedder::load(
                provisioner.dir(),
                spec,
                cfg.inference.max_colbert_tokens,
                &provider,
                cfg.inference.workers,
                cfg.multivec.clone(),
            )?;
            if let Some(reason) = remembered_death {
                emb.note_gpu_dead(reason);
            }
            // canary: validates the whole path (tokenizer, EP, output
            // names) at boot instead of letting the first real doc find
            // out — and flips a dead-on-arrival GPU to CPU right away
            if let Err(e) = emb.embed("ragnarok warmup").await {
                tracing::warn!("onnx warmup embed failed: {e}");
            }
            Ok(emb as Arc<dyn Embedder>)
        }
        #[cfg(not(feature = "onnx"))]
        InferenceBackend::Onnx => {
            let _ = (spec, provisioner, events, cancel); // used only by the onnx arm
            anyhow::bail!(
                "binary built without `onnx` feature — rebuild with --features onnx \
                 or set inference.backend = \"hashing\""
            )
        }
        InferenceBackend::Remote => {
            // key precedence: config → env var → server-side runtime
            // setting (the UI writes `remote_embed_key`; it never
            // appears in GET responses or config file dumps)
            let stored_key = meta
                .get_setting("remote_embed_key")
                .await
                .ok()
                .flatten()
                .filter(|v| !v.is_empty());
            let key = cfg
                .inference
                .remote_api_key
                .clone()
                .filter(|k| !k.trim().is_empty())
                .or_else(|| {
                    let var = cfg
                        .inference
                        .remote_api_key_env
                        .clone()
                        .unwrap_or_else(|| "OPENAI_API_KEY".into());
                    std::env::var(&var).ok().filter(|v| !v.is_empty())
                })
                .or(stored_key);
            let url = cfg
                .inference
                .remote_url
                .clone()
                .unwrap_or_else(|| "https://api.openai.com/v1".into());
            let emb = ragnarok_inference::RemoteEmbedder::connect(
                &url,
                cfg.inference.remote_model.as_deref().unwrap_or(""),
                key,
                cfg.inference.remote_dimensions,
                cfg.inference.remote_query_prefix.as_deref(),
                cfg.inference.remote_document_prefix.as_deref(),
                cfg.inference.max_colbert_tokens,
            )
            .await?;
            Ok(Arc::new(emb) as Arc<dyn Embedder>)
        }
        InferenceBackend::Auto => unreachable!("auto is resolved by resolve_backend"),
    }
}

/// Reason a model should skip the GPU, or `None` when it fits / no GPU
/// was detected (callers then keep their configured provider — ORT's
/// own fail-silently chain still lands on CPU).
#[cfg(feature = "onnx")]
fn gpu_fit_skip_reason(
    gpu: Option<&ragnarok_inference::gpu_probe::GpuMemory>,
    model_bytes: u64,
) -> Option<String> {
    let g = gpu?;
    if ragnarok_inference::gpu_probe::model_fits(model_bytes, gpu) == Some(false) {
        let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
        Some(format!(
            "model {:.2} GiB + workspace exceeds Vulkan budget {:.2} GiB on '{}'",
            gib(model_bytes),
            gib(g.budget),
            g.device
        ))
    } else {
        None
    }
}

/// Provision + load the cross-encoder reranker when the `onnx` feature is
/// compiled and `inference.rerank` is on. Never fatal — a missing/failed
/// reranker just drops the stage (hybrid order is kept).
async fn build_reranker(
    backend: InferenceBackend,
    cfg: &RagnarokConfig,
    provisioner: &Arc<ragnarok_inference::Provisioner>,
    events: &broadcast::Sender<ragnarok_core::TelemetryEvent>,
    provider: &str,
    cancel: CancellationToken,
) -> Option<Arc<dyn ragnarok_inference::Reranker>> {
    #[cfg(feature = "onnx")]
    {
        if !cfg.inference.rerank || backend != InferenceBackend::Onnx {
            return None;
        }
        if !ragnarok_inference::Provisioner::ready_in(provisioner.dir()) {
            if !cfg.inference.auto_provision {
                tracing::warn!(
                    "reranker model missing in {} and inference.auto_provision is off — rerank disabled",
                    provisioner.dir().display()
                );
                return None;
            }
            if let Err(e) = provisioner.download(Some(events), cancel).await {
                tracing::warn!("reranker provisioning failed ({e}) — rerank disabled");
                return None;
            }
        }
        match ragnarok_inference::rerank::OnnxReranker::load(provisioner.dir(), provider) {
            Ok(r) => {
                tracing::info!(
                    "cross-encoder reranker ready ({})",
                    provisioner.dir().display()
                );
                Some(r as Arc<dyn ragnarok_inference::Reranker>)
            }
            Err(e) => {
                tracing::warn!("reranker load failed ({e}) — rerank disabled");
                None
            }
        }
    }
    #[cfg(not(feature = "onnx"))]
    {
        let _ = (backend, cfg, provisioner, events, cancel);
        None
    }
}

/// Shared bootstrap: engine + monitor + pool + pipeline.
struct Runtime {
    engine: Arc<SearchEngine>,
    monitor: Arc<ResourceMonitor>,
    pipeline: Arc<IngestPipeline>,
    pool: Arc<ragnarok_inference::InferencePool>,
    events: broadcast::Sender<ragnarok_core::TelemetryEvent>,
    provisioner: Arc<ragnarok_inference::Provisioner>,
    reranker_provisioner: Arc<ragnarok_inference::Provisioner>,
    /// The resolved (`auto` → concrete) embedding backend.
    backend: InferenceBackend,
    cancel: CancellationToken,
}

async fn bootstrap(cfg: &RagnarokConfig) -> Result<Runtime> {
    let meta = open_metadata(cfg).await?;
    tracing::info!("metadata store ready");
    let (tx, _rx) = broadcast::channel(512);
    let cancel = CancellationToken::new();
    let spec = ragnarok_inference::model_spec(&cfg.inference.model).ok_or_else(|| {
        let known: Vec<&str> = ragnarok_inference::model_registry()
            .iter()
            .map(|s| s.id)
            .collect();
        anyhow::anyhow!(
            "unknown inference.model '{}' — registered: {}",
            cfg.inference.model,
            known.join(", ")
        )
    })?;
    let model_dir = cfg
        .inference
        .model_dir
        .clone()
        .unwrap_or_else(|| cfg.data_dir.join("models").join(spec.id));
    let provisioner = ragnarok_inference::Provisioner::for_model(
        spec,
        model_dir,
        cfg.inference.model_url.clone(),
        cfg.inference.model_sha256.clone(),
    );
    let reranker_dir = cfg
        .inference
        .reranker_dir
        .clone()
        .unwrap_or_else(|| cfg.data_dir.join("models/bge-reranker"));
    let reranker_provisioner = ragnarok_inference::Provisioner::for_reranker(
        reranker_dir,
        cfg.inference.reranker_url.clone(),
        cfg.inference.reranker_sha256.clone(),
    );
    let backend = resolve_backend(cfg, &provisioner);
    let embedder = build_embedder(
        backend,
        cfg,
        spec,
        &provisioner,
        &meta,
        &tx,
        cancel.child_token(),
    )
    .await?;
    let mut engine = SearchEngine::open(
        &cfg.data_dir,
        meta.clone(),
        embedder.clone(),
        embedder.dense_dim(),
        &cfg.storage.qdrant_config(),
        cfg.retrieval.clone(),
        cfg.multivec.clone(),
        cfg.email_dedup.enabled,
    )
    .await?;
    // #66: the staleness probe needs the FULL dedup policy fingerprint
    // (enable switch + gates + inline-context knobs), not just the
    // enabled flag `open` receives
    Arc::get_mut(&mut engine)
        .expect("engine not yet shared")
        .set_dedup_policy(&cfg.email_dedup);
    // storage preflight summary — backend names/versions only, never
    // credentials (the pg URL stays out of every log line)
    let qdrant_cfg = cfg.storage.qdrant_config();
    let qdrant_version = engine
        .vectors
        .server_version()
        .await
        .unwrap_or_else(|_| "?".to_string());
    tracing::info!(
        metadata = "postgres",
        pg_version = meta.pg().server_version(),
        qdrant = %format!("{}@{}", qdrant_version, qdrant_cfg.endpoint_label()),
        collection = %qdrant_cfg.resolved_collection(),
        "storage backends validated"
    );
    // a canary-time GPU death is already settled — persist it now instead
    // of waiting for the first ingested doc
    if let Some(reason) = embedder.gpu_dead() {
        let _ = engine.meta.set_setting("gpu_dead", &reason).await;
    }
    // R4.1: unified staleness report — warn on drift in ANY dimension
    // (embedder switch, bm25 flavor, multivec policy, dedup scheme).
    // Non-blocking: stale docs degrade gracefully until reindexed; the
    // boot-fatal cases (vector_dim, bm25 flavor) already refused inside
    // `SearchEngine::open` above.
    match engine.staleness_report().await {
        Ok(r) if r.stale_docs > 0 => {
            tracing::warn!(
                "index staleness: {stale} of {total} documents need reindex \
                 (embedder={be}, bm25={bb}, multivec={bm}, dedup={bd}) — \
                 POST /api/v1/admin/reindex {{\"onlyStale\": true}} or see \
                 GET /api/v1/admin/staleness",
                stale = r.stale_docs,
                total = r.total,
                be = r.stale_by_embedder,
                bb = r.stale_by_bm25,
                bm = r.stale_by_multivec,
                bd = r.stale_by_dedup,
            );
        }
        Ok(_) => {}
        Err(e) => tracing::warn!("staleness report failed: {e}"),
    }
    // the reranker follows the embedder's *effective* provider — after a
    // GPU death (persisted marker or explicit cpu config) it must not
    // open a session on the same dead device
    let rerank_provider = match embedder.provider_label().as_deref() {
        Some("cpu") => "cpu",
        _ => cfg.inference.provider.as_str(),
    };
    if let Some(rk) = build_reranker(
        backend,
        cfg,
        &reranker_provisioner,
        &tx,
        rerank_provider,
        cancel.child_token(),
    )
    .await
    {
        Arc::get_mut(&mut engine)
            .expect("engine not yet shared")
            .set_reranker(rk);
    }
    let monitor = ResourceMonitor::sysinfo(cfg.resources.clone());
    let pool = InferencePool::new(
        embedder,
        cfg.inference.workers,
        cfg.inference.batch_size,
        monitor.controller(),
    );
    let pipeline = IngestPipeline::new(
        engine.clone(),
        pool.clone(),
        monitor.controller(),
        &cfg.crawler,
        &cfg.email_dedup,
        tx.clone(),
    );
    // persisted runtime overrides (PUT /settings/runtime) beat config.toml
    if let Ok(Some(json)) = engine.meta.get_setting("runtime").await {
        if let Ok(rt) = serde_json::from_str::<ragnarok_core::RuntimeConfig>(&json) {
            if rt.validate().is_ok() {
                pipeline.apply_runtime(&rt);
            }
        }
    }
    Ok(Runtime {
        engine,
        monitor,
        pipeline,
        pool,
        events: tx,
        provisioner,
        reranker_provisioner,
        backend,
        cancel,
    })
}

/// `ragnarok serve`: full daemon lifecycle.
async fn serve(cfg: RagnarokConfig, config_path: &std::path::Path) -> Result<()> {
    let rt = bootstrap(&cfg).await?;

    // telemetry sampling + backpressure events
    {
        let m = rt.monitor.clone();
        let tx = rt.events.clone();
        let c = rt.cancel.clone();
        tokio::spawn(async move { m.run(Some(tx), c).await });
    }

    // configured + previously-registered sources
    let mut sources = cfg.sources.clone();
    for s in rt.engine.meta.list_sources().await? {
        if !sources.iter().any(|x| x.id == s.id) {
            sources.push(s);
        }
    }
    let handles = rt
        .pipeline
        .spawn_all(sources.clone(), rt.cancel.clone())
        .await;
    tracing::info!(n = sources.len(), "sources started");

    let state = AppState::new(
        rt.engine.clone(),
        rt.monitor.clone(),
        rt.pipeline.clone(),
        rt.events.clone(),
        rt.cancel.clone(),
        Duration::from_millis(cfg.server.telemetry_interval_ms.max(50)),
    )
    .with_inference(ragnarok_server::InferenceCtx {
        backend: rt.backend,
        provisioner: rt.provisioner.clone(),
        reranker_provisioner: rt.reranker_provisioner.clone(),
        rerank: cfg.inference.rerank,
        config_path: config_path.to_path_buf(),
        model_id: cfg.inference.model.clone(),
        models_dir: cfg.data_dir.join("models"),
        model_url: cfg.inference.model_url.clone(),
        model_sha256: cfg.inference.model_sha256.clone(),
    })
    .with_data_dir(cfg.data_dir.clone());

    // the persisted runtime blob carries the rate limit too — the
    // pipeline half was applied in bootstrap, the limiter lives on state
    if let Ok(Some(json)) = state.engine.meta.get_setting("runtime").await {
        if let Ok(rt) = serde_json::from_str::<ragnarok_core::RuntimeConfig>(&json) {
            state.rate_limiter.set_rate(rt.rate_limit_per_min);
        }
    }

    // R1.7: periodic BM25 IDF refresh — sparse flavor only (fulltext
    // scores live inside qdrant's text index). `trigger` no-ops while a
    // run is in flight, so manual admin refreshes and the scheduler
    // can't collide.
    let bm25_hours = cfg.retrieval.bm25.auto_refresh_interval_hours;
    if bm25_hours > 0 && cfg.retrieval.bm25.flavor == ragnarok_core::config::Bm25Flavor::Sparse {
        let st = state.clone();
        let cancel = rt.cancel.clone();
        tokio::spawn(async move {
            let mut tick = tokio::time::interval(Duration::from_secs(bm25_hours * 3600));
            tick.tick().await; // first tick completes immediately — skip it
            loop {
                tokio::select! {
                    _ = cancel.cancelled() => break,
                    _ = tick.tick() => {
                        if !ragnarok_server::bm25refresh::trigger(&st, "scheduler") {
                            tracing::debug!("bm25 auto-refresh skipped: already running");
                        }
                    }
                }
            }
        });
        tracing::info!(hours = bm25_hours, "bm25 auto-refresh scheduler armed");
    }

    // R3.4: dedup owner-deletion healing — drains dedup_reindex_queue,
    // re-ingesting carrier docs so content owned by deleted documents
    // is re-embedded (orphan rule re-assigns ownership).
    {
        let st = state.clone();
        let cancel = rt.cancel.clone();
        tokio::spawn(async move { ragnarok_server::dedupheal::run(st, cancel).await });
    }

    // shutdown on ctrl-c / SIGTERM
    let cancel = rt.cancel.clone();
    tokio::spawn(async move {
        shutdown_signal().await;
        tracing::info!("shutdown signal received — draining");
        cancel.cancel();
    });

    let res = ragnarok_server::serve(state, &cfg.server.bind, rt.cancel.clone()).await;

    // graceful drain: release anything parked on the resource gate FIRST —
    // a hard-pressure plateau would otherwise hold ingest/embedding tasks
    // (and their job callers) forever — then stop the pool, let source
    // tasks finish their in-flight writes, and only THEN snapshot so the
    // persisted vector index includes every last write
    rt.monitor.controller().close();
    rt.pool.shutdown().await;
    let _ = tokio::time::timeout(Duration::from_secs(5), async {
        for h in handles {
            let _ = h.await;
        }
    })
    .await;
    let _ = rt.engine.snapshot().await;
    let _ = config_path; // (kept for future hot-reload)
    res?;
    Ok(())
}

/// Reuse a registered source targeting the same name + path — `Source::new`
/// mints a random id, so a fresh one every run would re-ingest everything
/// under a new source id and leave the old runs' docs orphaned (dedup and
/// the delete sweep are per-source).
async fn matching_source(
    meta: &ragnarok_store::MetadataStore,
    name: &str,
    path: &Path,
) -> Result<Option<Source>> {
    for s in meta.list_sources().await? {
        if s.name != name {
            continue;
        }
        let p = match &s.config {
            SourceConfig::FileSystem { path: p, .. } | SourceConfig::Maildir { path: p, .. } => p,
            _ => continue,
        };
        if p == path {
            return Ok(Some(s));
        }
    }
    Ok(None)
}

/// `ragnarok index <path>`: synchronous one-shot ingest.
async fn index(path: PathBuf, name: String, watch: bool, cfg: RagnarokConfig) -> Result<()> {
    if !path.is_dir() {
        anyhow::bail!("not a directory: {}", path.display());
    }
    let rt = bootstrap(&cfg).await?;
    let canon = path.canonicalize()?;
    let source = match matching_source(&rt.engine.meta, &name, &canon).await? {
        Some(mut s) => {
            // the stored source takes this run's watch intent
            if let SourceConfig::FileSystem { watch: w, .. } = &mut s.config {
                *w = watch;
            }
            s
        }
        None => Source::new(
            name,
            SourceConfig::FileSystem {
                path: canon,
                recursive: true,
                include: vec![],
                exclude: vec![],
                watch,
            },
        ),
    };
    // persist so `sources` and later `serve` runs see it
    rt.engine.meta.upsert_source(&source).await?;
    let cancel = rt.cancel.clone();
    let p = rt.pipeline.clone();
    let src = source.clone();
    let task = tokio::spawn(async move { p.run_fs_source(src, cancel).await });

    // progress reporter until scan phase completes
    let p2 = rt.pipeline.clone();
    let sid = source.id.clone();
    let reporter = tokio::spawn(async move {
        loop {
            tokio::time::sleep(Duration::from_millis(500)).await;
            for s in p2.states() {
                if s.source_id == sid {
                    eprint!("\rindexing… {}/{} files   ", s.files_indexed, s.files_total);
                }
            }
        }
    });
    let _ = task.await;
    reporter.abort();
    eprintln!();
    rt.engine.snapshot().await?;
    println!("indexed — {}", rt.engine.stats().await?.documents);
    Ok(())
}

/// `ragnarok digest <path>`: one-shot ingest for any local directory.
/// Maildir layout (`new`/`cur`/`tmp` subdirs) goes through the remote
/// maildir cycle — messages stay in place, `maildir://` vpaths, flag
/// renames don't re-embed — anything else is a plain fs scan.
async fn digest(
    path: PathBuf,
    kind: Option<DigestKind>,
    name: String,
    follow: bool,
    cfg: RagnarokConfig,
) -> Result<()> {
    if !path.is_dir() {
        anyhow::bail!("not a directory: {}", path.display());
    }
    let looks_maildir =
        path.join("new").is_dir() || path.join("cur").is_dir() || path.join("tmp").is_dir();
    let use_maildir = match kind.unwrap_or(DigestKind::Auto) {
        DigestKind::Auto => looks_maildir,
        DigestKind::Maildir => true,
        DigestKind::Fs => false,
    };
    if !use_maildir {
        tracing::info!(path = %path.display(), "digesting as filesystem source");
        return index(path, name, follow, cfg).await;
    }

    let rt = bootstrap(&cfg).await?;
    let canon = path.canonicalize()?;
    let source = match matching_source(&rt.engine.meta, &name, &canon).await? {
        Some(s) => s,
        None => Source::new(
            name,
            SourceConfig::Maildir {
                path: canon,
                include_subfolders: true,
                poll_interval_secs: 300,
            },
        ),
    };
    rt.engine.meta.upsert_source(&source).await?;

    // progress reporter while the cycle runs
    let p = rt.pipeline.clone();
    let sid = source.id.clone();
    let reporter = tokio::spawn(async move {
        loop {
            tokio::time::sleep(Duration::from_millis(500)).await;
            for s in p.states() {
                if s.source_id == sid {
                    eprint!(
                        "\rdigesting… {}/{} messages   ",
                        s.files_indexed, s.files_total
                    );
                }
            }
        }
    });

    if follow {
        let cancel = rt.cancel.clone();
        tokio::spawn(async move {
            shutdown_signal().await;
            cancel.cancel();
        });
        rt.pipeline
            .run_remote_source(source.clone(), rt.cancel.clone())
            .await;
        reporter.abort();
        eprintln!();
        rt.engine.snapshot().await?;
        return Ok(());
    }

    let res = rt.pipeline.remote_cycle(&source, &rt.cancel).await;
    reporter.abort();
    eprintln!();
    let fresh = res?;
    let (total, in_index, last_error) = rt
        .pipeline
        .states()
        .into_iter()
        .find(|s| s.source_id == source.id)
        .map(|s| (s.files_total, s.files_indexed, s.last_error))
        .unwrap_or((0, 0, None));
    rt.engine.snapshot().await?;
    let failed = total.saturating_sub(in_index);
    println!(
        "digested {fresh} new/changed — {in_index}/{total} messages in index ({failed} failed) — {} docs total",
        rt.engine.stats().await?.documents
    );
    if let Some(e) = last_error {
        println!("last error: {e}");
    }
    Ok(())
}

/// `ragnarok benchmark`: per-model embed_batch throughput on synthetic
/// email-sized texts — the honest number is chunks/min through the real
/// preprocess→chunk→batch pipeline, not raw forward time.
async fn benchmark(
    filter: Vec<String>,
    download: bool,
    provider: String,
    mails_per_class: usize,
    min_secs: u64,
    batch_size: Option<usize>,
    cfg: RagnarokConfig,
) -> Result<()> {
    for f in &filter {
        if f != "hashing" && ragnarok_inference::model_spec(f).is_none() {
            anyhow::bail!(
                "unknown model '{f}' — known: hashing, {}",
                ragnarok_inference::model_registry()
                    .iter()
                    .map(|s| s.id)
                    .collect::<Vec<_>>()
                    .join(", ")
            );
        }
    }

    let corpus = synth_corpus(mails_per_class);
    let chunk_cfg = ragnarok_crawler::ChunkerConfig::default();
    let mut chunks: Vec<String> = Vec::new();
    for (i, (class, text)) in corpus.iter().enumerate() {
        let mut doc = ragnarok_core::ParsedDocument::new(
            format!("bench://{class}/{i}"),
            ragnarok_core::DocType::Email,
        );
        doc.blocks.push(ragnarok_core::TextBlock::plain(
            ragnarok_crawler::preprocess::clean(text),
        ));
        for c in ragnarok_crawler::chunker::chunk_document(
            ragnarok_core::DocumentId::new(),
            &doc,
            chunk_cfg,
        )? {
            chunks.push(c.text);
        }
    }
    let classes: Vec<String> = corpus
        .iter()
        .map(|(c, _)| c.to_string())
        .collect::<std::collections::BTreeSet<_>>()
        .into_iter()
        .collect();
    let bs = batch_size.unwrap_or(cfg.inference.batch_size).max(1);
    println!(
        "corpus: {} synthetic mails ({}) → {} chunks — batch_size={bs}, provider={provider}",
        corpus.len(),
        classes.join(", "),
        chunks.len(),
    );

    // deterministic hashing embedder as a baseline — no model files
    // needed, shows what the ONNX stage actually costs
    let hashing: Arc<dyn Embedder> = Arc::new(HashingEmbedder::new(
        64,
        ragnarok_core::config::MultivecConfig::default(),
    ));
    if filter.is_empty() || filter.iter().any(|f| f == "hashing") {
        let (done, secs, err) = bench_one(&*hashing, &chunks, bs, min_secs).await;
        print_report(&Report {
            id: "hashing".into(),
            info: format!(
                "{}d — deterministic hashing baseline, no model files",
                hashing.dense_dim()
            ),
            provider: "—".into(),
            provider_note: None,
            files: None,
            outcome: Outcome::Timed {
                chunks: done,
                secs,
                err,
            },
        });
    }

    #[cfg(feature = "onnx")]
    {
        // hardware context for `auto`: the biggest Vulkan heap decides
        // which models are even allowed to try the GPU; a persisted
        // death marker vetoes all of them
        let gpu = ragnarok_inference::gpu_probe::device_local_budget();
        let mut dead_reason = match open_metadata(&cfg).await {
            Ok(m) => m.get_setting("gpu_dead").await.ok().flatten(),
            Err(_) => None,
        };
        match &gpu {
            Some(g) => eprintln!(
                "GPU probe: '{}' ({}) — device-local budget {:.2} GiB{}",
                g.device,
                if g.discrete { "dGPU" } else { "integrated" },
                g.budget as f64 / (1u64 << 30) as f64,
                dead_reason
                    .as_ref()
                    .map(|r| format!(" (marked dead: {r})"))
                    .unwrap_or_default(),
            ),
            None => eprintln!("GPU probe: no usable Vulkan device — all models on CPU"),
        }

        let (tx, _rx) = broadcast::channel(8);
        for spec in ragnarok_inference::model_registry()
            .iter()
            .filter(|s| filter.is_empty() || filter.iter().any(|f| f == s.id))
        {
            // inference.model_dir overrides only the configured model's
            // dir; every other model lives at data_dir/models/{id}
            let dir = if spec.id == cfg.inference.model && cfg.inference.model_dir.is_some() {
                cfg.inference.model_dir.clone().unwrap()
            } else {
                cfg.data_dir.join("models").join(spec.id)
            };
            let mut report = Report {
                id: spec.id.into(),
                info: format!(
                    "{}d · {} — {}",
                    spec.dense_dim, spec.languages, spec.description
                ),
                provider: String::new(),
                provider_note: None,
                files: ragnarok_inference::onnx::model_bytes(&dir).map(|b| {
                    format!(
                        "{:.0} MiB graph — {}",
                        b as f64 / (1u64 << 20) as f64,
                        dir.display()
                    )
                }),
                outcome: Outcome::Skipped("not benchmarked".into()),
            };
            if !ragnarok_inference::Provisioner::ready_in(&dir) {
                if !download {
                    report.outcome = Outcome::Skipped(
                        "not downloaded — rerun with --download, or fetch it via \
                         /settings → Embedding"
                            .into(),
                    );
                    print_report(&report);
                    continue;
                }
                let prov = ragnarok_inference::Provisioner::for_model(
                    spec,
                    dir.clone(),
                    cfg.inference.model_url.clone(),
                    cfg.inference.model_sha256.clone(),
                );
                eprintln!("downloading {} → {} …", spec.id, dir.display());
                if let Err(e) = prov.download(Some(&tx), CancellationToken::new()).await {
                    report.outcome = Outcome::Failed(format!("download: {e}"));
                    print_report(&report);
                    continue;
                }
                report.files = ragnarok_inference::onnx::model_bytes(&dir).map(|b| {
                    format!(
                        "{:.0} MiB graph — {}",
                        b as f64 / (1u64 << 20) as f64,
                        dir.display()
                    )
                });
            }
            // per-model provider: `auto` runs on the GPU only when the
            // graph fits its device-local budget and no death marker is
            // set; explicit provider names are honored verbatim
            let bytes = ragnarok_inference::onnx::model_bytes(&dir).unwrap_or(0);
            let (eff_provider, note) = if !provider.eq_ignore_ascii_case("auto") {
                (
                    provider.clone(),
                    format!("forced via --provider {provider}"),
                )
            } else if let Some(r) = dead_reason.as_ref() {
                ("cpu".to_string(), format!("GPU marked dead — {r}"))
            } else if let Some(why) = gpu_fit_skip_reason(gpu.as_ref(), bytes) {
                ("cpu".to_string(), why)
            } else if let Some(g) = gpu.as_ref() {
                (
                    "auto".to_string(),
                    format!(
                        "{:.1} GiB graph + workspace fits {:.2} GiB budget on '{}'",
                        bytes as f64 / (1u64 << 30) as f64,
                        g.budget as f64 / (1u64 << 30) as f64,
                        g.device
                    ),
                )
            } else {
                (
                    "auto".to_string(),
                    "no usable Vulkan device — ORT will land on CPU".to_string(),
                )
            };
            report.provider_note = Some(note);
            let emb = match ragnarok_inference::onnx::OnnxEmbedder::load(
                &dir,
                spec,
                cfg.inference.max_colbert_tokens,
                &eff_provider,
                1, // single session → all intra-op threads, no pool contention
                cfg.multivec.clone(),
            ) {
                Ok(e) => e,
                Err(e) => {
                    report.provider = short_provider(&eff_provider).into();
                    report.outcome = Outcome::Failed(format!("load: {e}"));
                    print_report(&report);
                    continue;
                }
            };
            report.provider = short_provider(&emb.provider_label()).into();
            // warmup: graph init + first tokenizations
            let _ = emb.embed_batch(&chunks[..chunks.len().min(bs)]).await;
            let (done, secs, err) = bench_one(&*emb, &chunks, bs, min_secs).await;
            // a GPU that died this run stays dead for the remaining
            // models — no point crashing into it repeatedly; the report
            // also explains the flip
            if let Some(r) = emb.gpu_dead() {
                dead_reason.get_or_insert(r.clone());
                report.provider_note = Some(format!("GPU died mid-run ({r}) → CPU fallback"));
            }
            report.outcome = Outcome::Timed {
                chunks: done,
                secs,
                err,
            };
            print_report(&report);
            drop(emb); // free session memory before the next model loads
        }
    }
    #[cfg(not(feature = "onnx"))]
    {
        let _ = (download, provider);
        println!("\n(no onnx feature — only the hashing baseline ran)");
    }
    Ok(())
}

/// One benchmark run: warmup already done, loop the corpus in batches
/// until `min_secs` wall time elapsed. Returns (chunks done, seconds,
/// first error when the run ended early).
async fn bench_one(
    emb: &dyn Embedder,
    chunks: &[String],
    batch_size: usize,
    min_secs: u64,
) -> (usize, f64, Option<String>) {
    let start = std::time::Instant::now();
    let mut done = 0usize;
    while start.elapsed().as_secs() < min_secs || done == 0 {
        for batch in chunks.chunks(batch_size) {
            if let Err(e) = emb.embed_batch(batch).await {
                return (done, start.elapsed().as_secs_f64(), Some(e.to_string()));
            }
            done += batch.len();
            if start.elapsed().as_secs() >= min_secs && done > 0 {
                break;
            }
        }
    }
    (done, start.elapsed().as_secs_f64().max(1e-6), None)
}

/// ORT reports full EP type names — map them to readable labels.
fn short_provider(label: &str) -> &str {
    match label {
        "WebGpuExecutionProvider" => "webgpu",
        "CPUExecutionProvider" => "cpu",
        "CoreMLExecutionProvider" => "coreml",
        "CUDAExecutionProvider" => "cuda",
        "auto" => "auto (gpu-first)",
        other => other,
    }
}

/// Per-model benchmark outcome — gathered while the model runs, then
/// printed as one paragraph so the *why* sits next to the number.
struct Report {
    id: String,
    /// `384d · multilingual — description` after the model id.
    info: String,
    /// Execution provider that actually ran ("webgpu"/"cpu"/"—");
    /// empty when no provider was ever chosen (download skipped).
    provider: String,
    /// Why that provider — fit check, death marker, forced flag, …
    provider_note: Option<String>,
    /// Downloaded graph size + location, when on disk.
    files: Option<String>,
    outcome: Outcome,
}

enum Outcome {
    Timed {
        chunks: usize,
        secs: f64,
        err: Option<String>,
    },
    Skipped(String),
    Failed(String),
}

fn print_report(r: &Report) {
    println!("\n{} ({})", r.id, r.info);
    if let Some(f) = &r.files {
        println!("  model: {f}");
    }
    if !r.provider.is_empty() {
        match &r.provider_note {
            Some(n) => println!("  provider: {} — {n}", r.provider),
            None => println!("  provider: {}", r.provider),
        }
    }
    match &r.outcome {
        Outcome::Timed { chunks, secs, err } => {
            if *chunks == 0 {
                println!(
                    "  failed: {}",
                    err.as_deref().unwrap_or("no chunks embedded")
                );
                return;
            }
            let per_ms = secs * 1000.0 / *chunks as f64;
            let per_min = *chunks as f64 / secs * 60.0;
            let proj_h = 250_000.0 / per_min.max(1e-6) / 60.0;
            let proj = if proj_h >= 48.0 {
                format!("{:.1} d", proj_h / 24.0)
            } else {
                format!("{proj_h:.1} h")
            };
            println!(
                "  result: {:.0} chunks/min · {per_ms:.1} ms/chunk \
                 · {chunks} chunks in {secs:.1} s — ~250k chunks ≈ {proj}",
                per_min
            );
            if let Some(e) = err {
                println!("  warning: run ended early — {e}");
            }
        }
        Outcome::Skipped(why) => println!("  skipped: {why}"),
        Outcome::Failed(e) => println!("  failed: {e}"),
    }
}

/// Deterministic PRNG (xorshift64*) — the corpus must be identical across
/// runs and models, and adding a `rand` dep for ~15 lines isn't worth it.
struct XorShift(u64);
impl XorShift {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545F4914F6CDD1D)
    }
    fn pick<'a>(&mut self, xs: &'a [&'a str]) -> &'a str {
        xs[(self.next() as usize) % xs.len()]
    }
    fn range(&mut self, n: usize) -> usize {
        (self.next() as usize) % n
    }
}

/// Synthetic email generator — made-up mails in four size classes that
/// match what a real maildir produces (short replies → long threads),
/// with realistic noise (headers, quotes, URLs, PGP blob) so the
/// preprocess stage and chunker see representative input.
fn synth_corpus(per_class: usize) -> Vec<(&'static str, String)> {
    const CLASSES: &[(&str, usize, usize)] = &[
        ("tiny", 40, 0),    // short reply
        ("short", 200, 0),  // typical mail
        ("medium", 700, 0), // newsletter / long mail
        ("long", 1200, 3),  // thread with quoted replies
    ];
    let mut rng = XorShift(0x9E3779B97F4A7C15);
    let mut out = Vec::new();
    for &(class, body_words, depth) in CLASSES {
        for _ in 0..per_class {
            out.push((class, synth_mail(&mut rng, body_words, depth)));
        }
    }
    out
}

fn synth_mail(rng: &mut XorShift, body_words: usize, quote_depth: usize) -> String {
    const NAMES: &[&str] = &[
        "uli",
        "anna.schmidt",
        "j.mueller",
        "kontakt",
        "billing",
        "ops",
    ];
    const WORDS: &[&str] = &[
        "Hallo",
        "danke",
        "für",
        "die",
        "schnelle",
        "Rückmeldung",
        "ich",
        "habe",
        "den",
        "Server",
        "neu",
        "gestartet",
        "und",
        "das",
        "Deployment",
        "läuft",
        "jetzt",
        "wieder",
        "die",
        "Rechnung",
        "vom",
        "Oktober",
        "ist",
        "angehängt",
        "bitte",
        "um",
        "Prüfung",
        "wegen",
        "der",
        "Migration",
        "müssen",
        "wir",
        "noch",
        "klären",
        "the",
        "backup",
        "job",
        "failed",
        "again",
        "last",
        "night",
        "could",
        "you",
        "please",
        "check",
        "the",
        "cron",
        "schedule",
        "Betreff",
        "Angebot",
        "Zahlungserinnerung",
        "Meeting",
        "morgen",
        "um",
        "14",
        "Uhr",
        "Bericht",
        "Logs",
        "Fehlermeldung",
        "Timeout",
        "Datenbank",
        "Index",
        "Abfrage",
        "langsam",
        "Speicherplatz",
        "Update",
        "Version",
        "TLS",
        "Zertifikat",
        "läuft",
        "ab",
    ];
    let mut s = format!(
        "From: {}@example.com\nTo: {}@example.org\nSubject: {} {}\nDate: Tue, 28 Oct 2026 {}:17:42 +0100\n\n",
        rng.pick(NAMES),
        rng.pick(NAMES),
        rng.pick(WORDS),
        rng.pick(WORDS),
        8 + rng.range(10),
    );
    for i in (0..quote_depth).rev() {
        let mut quoted = String::new();
        for _ in 0..40 + rng.range(120) {
            quoted.push_str(rng.pick(WORDS));
            quoted.push(' ');
            if rng.range(14) == 0 {
                quoted.push_str("https://example.org/ticket/");
                quoted.push_str(&rng.range(99999).to_string());
                quoted.push(' ');
            }
        }
        for line in quoted.split(' ').collect::<Vec<_>>().chunks(12) {
            s.push_str(&">".repeat(i + 1));
            s.push_str(&line.join(" "));
            s.push('\n');
        }
        s.push('\n');
    }
    s.push_str(&format!("Hi {},\n\n", rng.pick(NAMES)));
    for _ in 0..body_words {
        s.push_str(rng.pick(WORDS));
        s.push(' ');
        match rng.range(24) {
            0 => {
                s.push_str("https://example.org/docs/");
                s.push_str(&rng.range(99999).to_string());
                s.push(' ');
            }
            1 => {
                s.push_str(&format!("{}@example.com ", rng.pick(NAMES)));
            }
            2 => s.push_str("\n\n"),
            _ => {}
        }
    }
    if quote_depth == 0 && rng.range(3) == 0 {
        // occasional opaque blob like a real mail carries (PGP/JWT/
        // base64 attachment fragment) — preprocess strips it
        s.push_str("\n-----BEGIN PGP SIGNATURE-----\n");
        for _ in 0..4 {
            for _ in 0..64 {
                let c = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/"
                    [rng.range(64)];
                s.push(c as char);
            }
            s.push('\n');
        }
        s.push_str("-----END PGP SIGNATURE-----\n");
    }
    s.push_str(&format!("\n\nGrüße\n{}\n", rng.pick(NAMES)));
    s
}

/// `ragnarok storage-report` (R0.1): measured postgres sizes + derived
/// qdrant estimate + corpus/amplification ratios. Read-only — the only
/// writes are migrations-on-connect (same as every other command) and
/// the optional `--out` file.
async fn storage_report(json: bool, out: Option<PathBuf>, cfg: &RagnarokConfig) -> Result<()> {
    let meta = open_metadata(cfg).await?;

    let qcfg = cfg.storage.qdrant_config();
    let collection = qcfg.resolved_collection();
    // shared assembly (pgmeta::storage_report) — also used by the
    // eval harness so CLI and in-process measurements are identical
    let report = meta
        .storage_report(&qcfg.resolved_url(), &collection)
        .await?;

    let json_text = serde_json::to_string_pretty(&report)?;
    if let Some(path) = out {
        std::fs::write(&path, &json_text)?;
        eprintln!("wrote {}", path.display());
    }
    if json {
        println!("{json_text}");
    } else {
        print_human(&report);
    }
    Ok(())
}

fn human_bytes(b: i64) -> String {
    const UNITS: [&str; 5] = ["B", "KiB", "MiB", "GiB", "TiB"];
    let mut v = b as f64;
    let mut i = 0;
    while v >= 1024.0 && i < UNITS.len() - 1 {
        v /= 1024.0;
        i += 1;
    }
    if i == 0 {
        format!("{b} B")
    } else {
        format!("{v:.1} {}", UNITS[i])
    }
}

fn print_human(r: &ragnarok_core::storage_report::StorageReport) {
    let d = &r.derived;
    println!("storage report — {}", r.generated_at);
    println!();
    println!(
        "corpus: {} documents, {} chunks (avg {:.0} tokens/chunk)",
        r.corpus.documents, r.corpus.chunks, r.corpus.avg_chunk_tokens
    );
    println!("  source bytes : {}", human_bytes(r.corpus.source_bytes));
    println!("  chunk text   : {}", human_bytes(r.corpus.text_bytes));
    println!();
    println!("mechanisms ({} total)", human_bytes(d.total_bytes));
    println!(
        "  {:<24} {:>12}  {:>6}",
        "postgres metadata",
        human_bytes(r.postgres.database_bytes),
        format!("{:.1}%", d.postgres_share_pct)
    );
    println!(
        "  {:<24} {:>12}  {:>6}  (estimate)",
        format!("vector index ({})", r.vector.collection),
        human_bytes(r.vector.estimated_bytes),
        format!("{:.1}%", d.vector_share_pct)
    );
    println!();
    println!(
        "per chunk: postgres {:.0} B, vector {:.0} B",
        d.postgres_bytes_per_chunk, d.vector_bytes_per_chunk
    );
    if let Some(a) = d.amplification_vs_text {
        println!("amplification vs chunk text  : {a:.1}×");
    }
    if let Some(a) = d.amplification_vs_source {
        println!("amplification vs source bytes: {a:.1}×");
    }
    println!();
    if !r.multivec.by_doc_type.is_empty() || r.multivec.chunks_with_rows > 0 {
        println!();
        println!(
            "multivec rows: {} chunks with rows ({} without), {} total rows, \
             avg {:.1}/chunk, p95 {}",
            r.multivec.chunks_with_rows,
            r.multivec.chunks_without_rows,
            r.multivec.total_rows,
            r.multivec.avg_rows,
            r.multivec
                .p95_rows
                .map(|p| format!("{p:.0}"))
                .unwrap_or_else(|| "-".into())
        );
        for t in &r.multivec.by_doc_type {
            println!(
                "  {:<14} {:>6} chunks  avg {:.1} rows",
                t.doc_type, t.chunks_with_rows, t.avg_rows
            );
        }
    }
    println!("postgres tables:");
    for t in &r.postgres.tables {
        println!(
            "  {:<28} {:>12}  (heap {} idx {})",
            t.table,
            human_bytes(t.total_bytes),
            human_bytes(t.heap_bytes),
            human_bytes(t.index_bytes)
        );
    }
    if !r.vector.present {
        println!(
            "\nvector collection '{}' does not exist yet",
            r.vector.collection
        );
    } else {
        let dim = r
            .vector
            .vector_dim
            .map(|d| d.to_string())
            .unwrap_or_else(|| "unknown".into());
        println!(
            "\nvector: {} points in {} segments, {} indexed, dim {}, quantized={}",
            r.vector.points_count,
            r.vector.segments_count,
            r.vector.indexed_vectors_count,
            dim,
            r.vector.quantized
        );
        println!("estimate methodology: {}", r.vector.methodology);
    }
}

/// `ragnarok sources`: print registered sources.
async fn sources(cfg: RagnarokConfig) -> Result<()> {
    let rt = bootstrap(&cfg).await?;
    let list = rt.engine.meta.list_sources().await?;
    if list.is_empty() && cfg.sources.is_empty() {
        println!("no sources registered — use the web UI or add one to config.toml");
        return Ok(());
    }
    for s in list.iter().chain(cfg.sources.iter()) {
        let kind = match &s.config {
            SourceConfig::FileSystem { path, .. } => format!("fs  {}", path.display()),
            SourceConfig::Imap { host, mailbox, .. } => format!("imap {host}/{mailbox}"),
            SourceConfig::Paperless { url, .. } => format!("paperless {url}"),
            SourceConfig::WebDav { url, .. } => format!("webdav {url}"),
            SourceConfig::Web { urls, .. } => format!("web {} urls", urls.len()),
            SourceConfig::Feed { url, .. } => format!("feed {url}"),
            SourceConfig::S3 {
                endpoint, bucket, ..
            } => format!("s3 {endpoint}/{bucket}"),
            SourceConfig::Git { api_base, repo, .. } => format!("git {api_base} {repo}"),
            SourceConfig::CalDav { url, kind, .. } => format!("{kind} {url}"),
            SourceConfig::Maildir { path, .. } => format!("maildir {}", path.display()),
        };
        println!("{:<12} {:<24} {}", s.id, s.name, kind);
    }
    Ok(())
}

/// `ragnarok passwd <user>`: reset a password directly on the metadata
/// store — no engine/model bootstrap, works while the daemon is stopped.
async fn passwd(username: &str, password: Option<String>, cfg: &RagnarokConfig) -> Result<()> {
    let meta = open_metadata(cfg).await?;
    let Some((user, _)) = meta.user_by_username(username).await? else {
        let known = meta
            .list_users()
            .await?
            .iter()
            .map(|u| u.username.clone())
            .collect::<Vec<_>>()
            .join(", ");
        anyhow::bail!("unknown user '{username}' — existing: {known}");
    };
    let (pw, generated) = match password.or_else(|| std::env::var("RAGNAROK_NEW_PASSWORD").ok()) {
        Some(p) => (p, false),
        None => {
            use rand::RngCore;
            let mut b = [0u8; 12];
            rand::thread_rng().fill_bytes(&mut b);
            (hex::encode(b), true)
        }
    };
    if pw.len() < 4 {
        anyhow::bail!("password too short — at least 4 characters");
    }
    meta.update_user(
        &user.id,
        None,
        None,
        Some(&ragnarok_server::auth::hash_password(&pw)?),
    )
    .await?;
    let killed = meta.delete_user_sessions(&user.id).await?;
    if generated {
        println!("password for '{username}' reset — new password: {pw}");
    } else {
        println!("password for '{username}' updated");
    }
    if killed > 0 {
        println!("{killed} active session(s) invalidated");
    }
    Ok(())
}

/// `ragnarok search <query>`: CLI hybrid search.
async fn search(query: String, limit: usize, cfg: RagnarokConfig) -> Result<()> {
    let rt = bootstrap(&cfg).await?;
    let mut req = SearchRequest::new(query);
    req.limit = limit;
    let hits = rt.engine.search(&req).await?;
    if hits.is_empty() {
        println!("no hits");
        return Ok(());
    }
    for h in &hits {
        let geo = match (&h.bbox, &h.line_range) {
            (Some(b), _) => format!(" p{} [{:.2},{:.2}]", h.page + 1, b.x0, b.y0),
            (_, Some((a, b))) => format!(" lines {}–{}", a + 1, b),
            _ => String::new(),
        };
        println!(
            "{:>6.3}  {}{}\n        {}",
            h.score,
            h.path,
            geo,
            h.text
                .chars()
                .take(160)
                .collect::<String>()
                .replace('\n', " ")
        );
    }
    Ok(())
}

async fn shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };
    #[cfg(unix)]
    let term = async {
        use tokio::signal::unix::{signal, SignalKind};
        if let Ok(mut s) = signal(SignalKind::terminate()) {
            s.recv().await;
        }
    };
    #[cfg(not(unix))]
    let term = std::future::pending::<()>();
    tokio::select! {
        _ = ctrl_c => {},
        _ = term => {},
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ragnarok_core::InferenceBackend;

    #[test]
    fn multivec_remote_refused() {
        let err = check_multivec_backend(InferenceBackend::Remote, true)
            .expect_err("remote + multivec must fail");
        assert!(err.to_string().contains("multivec.enabled"), "{err}");
    }

    #[test]
    fn multivec_local_ok() {
        for b in [
            InferenceBackend::Hashing,
            InferenceBackend::Onnx,
            InferenceBackend::Auto,
        ] {
            check_multivec_backend(b, true).expect("local backends allow multivec");
        }
        check_multivec_backend(InferenceBackend::Remote, false)
            .expect("remote without multivec is fine");
    }
}
