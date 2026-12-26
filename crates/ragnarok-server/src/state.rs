use ragnarok_core::{Source, SourceState, SystemStats, TelemetryEvent};
use ragnarok_crawler::IngestPipeline;
use ragnarok_resource::ResourceMonitor;
use ragnarok_store::SearchEngine;
use serde::Serialize;
use std::sync::atomic::AtomicUsize;
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::sync::broadcast;
use tokio_util::sync::CancellationToken;

/// Everything the handlers need, shared across requests.
pub struct AppState {
    pub engine: Arc<SearchEngine>,
    pub monitor: Arc<ResourceMonitor>,
    pub pipeline: Arc<IngestPipeline>,
    /// Telemetry event bus: ingest progress, backpressure, source states.
    /// The WS task additionally injects periodic `Stats` snapshots.
    pub events: broadcast::Sender<TelemetryEvent>,
    pub cancel: CancellationToken,
    pub started: Instant,
    pub telemetry_interval: Duration,
    /// Live HTTP connection count for the stats endpoint.
    pub connections: AtomicUsize,
    /// Active embedding backend (read-only; changing it needs a restart).
    pub inference_backend: ragnarok_core::InferenceBackend,
    /// Model provisioner — downloads + verifies ONNX model files. Present
    /// in `serve`, absent in bare test harnesses.
    pub provisioner: Option<Arc<ragnarok_inference::Provisioner>>,
    /// Cross-encoder reranker provisioner + whether the stage is enabled.
    pub reranker_provisioner: Option<Arc<ragnarok_inference::Provisioner>>,
    pub inference_rerank: bool,
    /// Daemon config path — `PUT /inference` persists the backend choice.
    pub config_path: Option<std::path::PathBuf>,
    /// Active embedding model id (`inference.model`) + the models parent
    /// dir — `GET/POST /inference` enumerate the registry against it and
    /// lazily spawn provisioners for non-active models.
    pub inference_model: String,
    pub models_dir: Option<std::path::PathBuf>,
    /// Mirror overrides applied to on-demand provisioners too.
    pub model_url: Option<String>,
    pub model_sha256: Option<String>,
    /// Download state per model id — created on first download request,
    /// holds non-active models' provisioners (the active one lives in
    /// `provisioner`).
    pub model_provisioners:
        std::sync::Mutex<std::collections::HashMap<String, Arc<ragnarok_inference::Provisioner>>>,
    /// Per-identity API rate limiter — live-tunable via runtime settings.
    pub rate_limiter: Arc<crate::rate_limit::RateLimiter>,
    /// Global reindex job state (progress + cancel token).
    pub reindex: std::sync::RwLock<crate::reindex::ReindexJob>,
    /// BM25 IDF refresh job state (R1.7).
    pub bm25_refresh: std::sync::RwLock<crate::bm25refresh::Bm25RefreshJob>,
    /// Daemon data dir — parent of `backups/` for admin snapshots (S8).
    /// Empty in bare test harnesses → falls back to the db's directory.
    pub data_dir: std::path::PathBuf,
}

/// Inference-runtime context for `AppState::with_inference` — bundled
/// because the serve path wires a lot of pieces (backend, both
/// provisioners, rerank flag, config path, model registry state).
pub struct InferenceCtx {
    pub backend: ragnarok_core::InferenceBackend,
    pub provisioner: Arc<ragnarok_inference::Provisioner>,
    pub reranker_provisioner: Arc<ragnarok_inference::Provisioner>,
    pub rerank: bool,
    pub config_path: std::path::PathBuf,
    pub model_id: String,
    pub models_dir: std::path::PathBuf,
    pub model_url: Option<String>,
    pub model_sha256: Option<String>,
}

impl AppState {
    pub fn new(
        engine: Arc<SearchEngine>,
        monitor: Arc<ResourceMonitor>,
        pipeline: Arc<IngestPipeline>,
        events: broadcast::Sender<TelemetryEvent>,
        cancel: CancellationToken,
        telemetry_interval: Duration,
    ) -> Arc<Self> {
        Arc::new(AppState {
            engine,
            monitor,
            pipeline,
            events,
            cancel,
            started: Instant::now(),
            telemetry_interval,
            connections: AtomicUsize::new(0),
            inference_backend: ragnarok_core::InferenceBackend::Hashing,
            provisioner: None,
            reranker_provisioner: None,
            inference_rerank: false,
            config_path: None,
            inference_model: String::new(),
            models_dir: None,
            model_url: None,
            model_sha256: None,
            model_provisioners: std::sync::Mutex::new(std::collections::HashMap::new()),
            rate_limiter: Arc::new(crate::rate_limit::RateLimiter::new(0)),
            reindex: std::sync::RwLock::new(crate::reindex::ReindexJob::default()),
            bm25_refresh: std::sync::RwLock::new(crate::bm25refresh::Bm25RefreshJob::default()),
            data_dir: std::path::PathBuf::new(),
        })
    }

    /// Attach inference-runtime context after construction (serve path).
    pub fn with_inference(self: Arc<Self>, ctx: InferenceCtx) -> Arc<Self> {
        // the active model's provisioner doubles as its registry entry —
        // download status is then uniform across models
        let mut m = std::collections::HashMap::new();
        m.insert(ctx.model_id.clone(), ctx.provisioner.clone());
        let model_provisioners = std::sync::Mutex::new(m);
        // safety: single-mutator at construction time, before the router
        // is shared — wrapping in a new Arc keeps `new()` immutable-safe.
        Arc::new(AppState {
            engine: self.engine.clone(),
            monitor: self.monitor.clone(),
            pipeline: self.pipeline.clone(),
            events: self.events.clone(),
            cancel: self.cancel.clone(),
            started: self.started,
            telemetry_interval: self.telemetry_interval,
            connections: AtomicUsize::new(
                self.connections.load(std::sync::atomic::Ordering::Relaxed),
            ),
            inference_backend: ctx.backend,
            provisioner: Some(ctx.provisioner),
            reranker_provisioner: Some(ctx.reranker_provisioner),
            inference_rerank: ctx.rerank,
            config_path: Some(ctx.config_path),
            inference_model: ctx.model_id.clone(),
            models_dir: Some(ctx.models_dir),
            model_url: ctx.model_url,
            model_sha256: ctx.model_sha256,
            model_provisioners,
            rate_limiter: self.rate_limiter.clone(),
            reindex: std::sync::RwLock::new(crate::reindex::ReindexJob::default()),
            bm25_refresh: std::sync::RwLock::new(crate::bm25refresh::Bm25RefreshJob::default()),
            data_dir: self.data_dir.clone(),
        })
    }

    /// Attach the daemon data dir (serve path) — backup snapshots land
    /// in `<data_dir>/backups/` regardless of the metadata backend.
    pub fn with_data_dir(self: Arc<Self>, dir: std::path::PathBuf) -> Arc<Self> {
        Arc::new(AppState {
            engine: self.engine.clone(),
            monitor: self.monitor.clone(),
            pipeline: self.pipeline.clone(),
            events: self.events.clone(),
            cancel: self.cancel.clone(),
            started: self.started,
            telemetry_interval: self.telemetry_interval,
            connections: AtomicUsize::new(
                self.connections.load(std::sync::atomic::Ordering::Relaxed),
            ),
            inference_backend: self.inference_backend,
            provisioner: self.provisioner.clone(),
            reranker_provisioner: self.reranker_provisioner.clone(),
            inference_rerank: self.inference_rerank,
            config_path: self.config_path.clone(),
            inference_model: self.inference_model.clone(),
            models_dir: self.models_dir.clone(),
            model_url: self.model_url.clone(),
            model_sha256: self.model_sha256.clone(),
            model_provisioners: std::sync::Mutex::new(
                self.model_provisioners
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .clone(),
            ),
            rate_limiter: self.rate_limiter.clone(),
            reindex: std::sync::RwLock::new(crate::reindex::ReindexJob::default()),
            bm25_refresh: std::sync::RwLock::new(crate::bm25refresh::Bm25RefreshJob::default()),
            data_dir: dir,
        })
    }

    /// Compose the current `SystemStats` snapshot.
    pub async fn stats(&self) -> SystemStats {
        let t = self.monitor.latest();
        let bp = self.monitor.controller();
        let est = self
            .engine
            .stats()
            .await
            .unwrap_or(ragnarok_store::EngineStats {
                documents: 0,
                chunks: 0,
                dense_points: 0,
            });
        SystemStats {
            ram_total_bytes: t.total_ram,
            ram_available_bytes: t.available_ram,
            ram_used_bytes: t.used_ram,
            process_rss_bytes: t.process_rss,
            budget_bytes: bp.budget(),
            cpu_percent: t.cpu_percent,
            thread_count: t.thread_count + bp.in_flight(),
            pressure: bp.level(),
            indexed_documents: est.documents,
            indexed_chunks: est.chunks,
            files_per_sec: self.pipeline.files_per_sec(),
            queue_depth: self.pipeline.queue_depth(),
            uptime_secs: self.started.elapsed().as_secs(),
        }
    }

    /// Registered sources joined with their live sync state.
    pub async fn sources_with_state(&self) -> Vec<SourceWithState> {
        let states: std::collections::HashMap<_, _> = self
            .pipeline
            .states()
            .into_iter()
            .map(|s| (s.source_id.clone(), s))
            .collect();
        self.engine
            .meta
            .list_sources()
            .await
            .unwrap_or_default()
            .into_iter()
            .map(|s| {
                let state = states
                    .get(&s.id)
                    .cloned()
                    .unwrap_or_else(|| SourceState::new(s.id.clone()));
                SourceWithState {
                    id: s.id,
                    name: s.name,
                    config: s.config,
                    state,
                }
            })
            .collect()
    }
}

/// `GET /api/v1/sources` response element.
#[derive(Debug, Clone, Serialize)]
pub struct SourceWithState {
    pub id: ragnarok_core::SourceId,
    pub name: String,
    pub config: ragnarok_core::SourceConfig,
    pub state: SourceState,
}

impl From<(Source, SourceState)> for SourceWithState {
    fn from((s, st): (Source, SourceState)) -> Self {
        SourceWithState {
            id: s.id,
            name: s.name,
            config: s.config,
            state: st,
        }
    }
}
