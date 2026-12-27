//! Ingest pipeline: scan/hash → parse → chunk → embed → index, fully gated
//! by the backpressure controller, plus the per-source FS-watch and IMAP
//! polling tasks.

use crate::chunker::{chunk_document, ChunkerConfig};
use crate::imap;
use crate::parsers::{default_registry, parse_with, Parser};
use crate::scanner::{hash_file, scan_directory};
use crate::watcher::{FsEvent, FsEventKind, FsWatcher};
use chrono::Utc;
use dashmap::DashMap;
use ragnarok_core::{
    DocumentRecord, Error, IngestStatus, ParsedDocument, Result, Source, SourceConfig, SourceId,
    SourceState, SyncStatus, TelemetryEvent,
};
use ragnarok_inference::InferencePool;
use ragnarok_resource::BackpressureController;
use ragnarok_store::SearchEngine;
use std::collections::VecDeque;
use std::path::Path;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::sync::{broadcast, mpsc};
use tokio_util::sync::CancellationToken;

/// Outcome of one ingest attempt.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IngestOutcome {
    Indexed,
    /// Same content hash already indexed — no work done.
    Skipped,
    Deleted,
    Unsupported,
}

/// Drives all ingestion for all sources.
pub struct IngestPipeline {
    engine: Arc<SearchEngine>,
    pool: Arc<InferencePool>,
    backpressure: Arc<BackpressureController>,
    cfg: parking_lot::RwLock<ChunkerConfig>,
    max_file_bytes: AtomicU64,
    /// Swapped wholesale on OCR runtime-toggle — `parse_with` reads under
    /// the shared lock.
    parsers: parking_lot::RwLock<Vec<Box<dyn Parser>>>,
    /// Boot OCR config — `ocr_enabled`/`lang` are runtime-overridable,
    /// the rest (binaries, dpi, timeouts) is restart-only.
    ocr_base: parking_lot::RwLock<ragnarok_core::OcrConfig>,
    /// R3.3 email quote dedup — fixed at construction (restart-only).
    email_dedup: ragnarok_core::config::EmailDedupConfig,
    ocr_enabled: std::sync::atomic::AtomicBool,
    /// Runtime poll-interval overrides (secs) — beats the stored source
    /// config until restart. Persisted via `POST /sources/{id}/poll`.
    poll_overrides: DashMap<SourceId, u64>,
    event_tx: broadcast::Sender<TelemetryEvent>,
    /// recent successful ingests for throughput telemetry
    recent: parking_lot::Mutex<VecDeque<Instant>>,
    queue_depth: AtomicUsize,
    states: DashMap<SourceId, SourceState>,
    /// Per-source task cancellation — every spawned crawl task gets a
    /// child token registered here so rescan/delete can stop the previous
    /// task instead of leaking a zombie poller/watcher.
    tasks: DashMap<SourceId, CancellationToken>,
}

impl IngestPipeline {
    pub fn new(
        engine: Arc<SearchEngine>,
        pool: Arc<InferencePool>,
        backpressure: Arc<BackpressureController>,
        crawler: &ragnarok_core::CrawlerConfig,
        email_dedup: &ragnarok_core::EmailDedupConfig,
        event_tx: broadcast::Sender<TelemetryEvent>,
    ) -> Arc<Self> {
        Arc::new(IngestPipeline {
            engine,
            pool,
            backpressure,
            cfg: parking_lot::RwLock::new(ChunkerConfig {
                min_tokens: crawler.chunk_min_tokens,
                max_tokens: crawler.chunk_max_tokens,
                overlap: crawler.chunk_overlap,
            }),
            max_file_bytes: AtomicU64::new(crawler.max_file_bytes),
            parsers: parking_lot::RwLock::new(default_registry(
                crawler.ocr.enabled.then(|| crawler.ocr.clone()),
            )),
            ocr_base: parking_lot::RwLock::new(crawler.ocr.clone()),
            email_dedup: email_dedup.clone(),
            ocr_enabled: std::sync::atomic::AtomicBool::new(crawler.ocr.enabled),
            poll_overrides: DashMap::new(),
            event_tx,
            recent: parking_lot::Mutex::new(VecDeque::new()),
            queue_depth: AtomicUsize::new(0),
            states: DashMap::new(),
            tasks: DashMap::new(),
        })
    }

    pub fn queue_depth(&self) -> usize {
        self.queue_depth.load(Ordering::Relaxed)
    }

    /// Reason the embedder's GPU provider was abandoned, if it was —
    /// surfaced by `GET /inference` so the UI can explain the CPU
    /// fallback.
    pub fn gpu_dead(&self) -> Option<String> {
        self.pool.gpu_dead()
    }

    /// Execution provider actually in use — e.g.
    /// `WebGpuExecutionProvider`, `cpu` — after fallbacks resolved.
    pub fn provider_label(&self) -> Option<String> {
        self.pool.provider_label()
    }

    /// Parse raw bytes through the live parser registry — used by the
    /// document stream endpoint to resolve `parent#att:` children by
    /// re-fetching and re-parsing the container on demand.
    pub fn parse_bytes(&self, path: &Path, bytes: &[u8]) -> Result<ParsedDocument> {
        parse_with(&self.parsers.read(), path, bytes)
    }

    /// Files indexed per second over a rolling 10 s window.
    pub fn files_per_sec(&self) -> f32 {
        let mut recent = self.recent.lock();
        let cutoff = Instant::now() - Duration::from_secs(10);
        while recent.front().is_some_and(|t| *t < cutoff) {
            recent.pop_front();
        }
        recent.len() as f32 / 10.0
    }

    pub fn states(&self) -> Vec<SourceState> {
        self.states.iter().map(|e| e.value().clone()).collect()
    }

    /// Live-tunables for `GET /settings/runtime` — read back from the
    /// actual components, not from a cached copy.
    pub fn runtime_config(&self) -> ragnarok_core::RuntimeConfig {
        let cfg = self.cfg.read();
        ragnarok_core::RuntimeConfig {
            chunk_min_tokens: cfg.min_tokens,
            chunk_max_tokens: cfg.max_tokens,
            chunk_overlap: cfg.overlap,
            max_file_bytes: self.max_file_bytes.load(Ordering::Relaxed),
            ocr_enabled: self.ocr_enabled.load(Ordering::Relaxed),
            ocr_lang: self.ocr_base.read().lang.clone(),
            soft_fraction: self.backpressure.config().soft_fraction,
            hard_fraction: self.backpressure.config().hard_fraction,
            base_permits: self.backpressure.config().base_permits,
            // owned by the server's rate limiter, not the pipeline — the
            // handler merges the live value into this snapshot
            rate_limit_per_min: 0,
        }
    }

    /// Apply a validated runtime config: chunker bounds, file cap,
    /// OCR toggle/language (rebuilds the parser registry) and the
    /// backpressure thresholds. New ingests see the values immediately;
    /// already-indexed chunks keep their original shape.
    pub fn apply_runtime(&self, rt: &ragnarok_core::RuntimeConfig) {
        *self.cfg.write() = ChunkerConfig {
            min_tokens: rt.chunk_min_tokens,
            max_tokens: rt.chunk_max_tokens,
            overlap: rt.chunk_overlap,
        };
        self.max_file_bytes
            .store(rt.max_file_bytes, Ordering::Relaxed);
        let mut ocr = self.ocr_base.read().clone();
        ocr.lang = rt.ocr_lang.clone();
        *self.ocr_base.write() = ocr.clone();
        self.ocr_enabled.store(rt.ocr_enabled, Ordering::Relaxed);
        *self.parsers.write() = default_registry(rt.ocr_enabled.then_some(ocr));
        let mut rc = self.backpressure.config();
        rc.soft_fraction = rt.soft_fraction;
        rc.hard_fraction = rt.hard_fraction;
        rc.base_permits = rt.base_permits;
        self.backpressure.update_config(rc);
    }

    /// Runtime override for a source's poll interval (seconds) — the
    /// remote/imap loops re-read it every cycle, so the change takes
    /// effect on the next sleep. Persisted alongside in `config_json`.
    pub fn set_poll_interval(&self, source_id: &SourceId, secs: u64) {
        self.poll_overrides.insert(source_id.clone(), secs.max(30));
    }

    /// Effective poll interval: runtime override beats stored config.
    fn poll_interval(&self, source_id: &SourceId, stored: u64) -> u64 {
        self.poll_overrides
            .get(source_id)
            .map(|v| *v)
            .unwrap_or(stored)
    }

    fn set_state(&self, id: &SourceId, f: impl FnOnce(&mut SourceState)) {
        let mut e = self
            .states
            .entry(id.clone())
            .or_insert_with(|| SourceState::new(id.clone()));
        f(e.value_mut());
        let st = e.value().clone();
        drop(e);
        let _ = self.event_tx.send(TelemetryEvent::SourceState(st));
    }

    fn emit_ingest(&self, source_id: &SourceId, path: &str, status: IngestStatus) {
        let _ = self.event_tx.send(TelemetryEvent::Ingest {
            source_id: source_id.to_string(),
            path: path.to_string(),
            status,
        });
    }

    fn mark_indexed(&self) {
        self.recent.lock().push_back(Instant::now());
    }

    /// Full ingest for one file on disk.
    pub async fn ingest_path(&self, source_id: &SourceId, path: &Path) -> Result<IngestOutcome> {
        self.ingest_path_mode(source_id, path, false).await
    }

    /// Explicit reindex (R4.1): identical to [`ingest_path`] but bypasses
    /// the path+hash dedupe skip — an operator reindex must re-embed so
    /// stale stamps (`embedder`, `mv_fp`, …) get rewritten even when the
    /// content is unchanged. R3.4 dedup healing rides the same path:
    /// the source bytes didn't change but the INDEX did.
    pub async fn ingest_path_reindex(
        &self,
        source_id: &SourceId,
        path: &Path,
    ) -> Result<IngestOutcome> {
        self.ingest_path_mode(source_id, path, true).await
    }

    async fn ingest_path_mode(
        &self,
        source_id: &SourceId,
        path: &Path,
        force: bool,
    ) -> Result<IngestOutcome> {
        let path_str = path.display().to_string();
        self.emit_ingest(source_id, &path_str, IngestStatus::Started);
        match self
            .ingest_path_inner(source_id, path, &path_str, force)
            .await
        {
            Err(e) => {
                // a Started event without a terminal one leaves the ingest
                // feed hanging — every error path must emit Failed
                self.emit_ingest(source_id, &path_str, IngestStatus::Failed);
                Err(e)
            }
            ok => ok,
        }
    }

    async fn ingest_path_inner(
        &self,
        source_id: &SourceId,
        path: &Path,
        path_str: &str,
        force: bool,
    ) -> Result<IngestOutcome> {
        let hash = {
            let p = path.to_path_buf();
            tokio::task::spawn_blocking(move || hash_file(&p))
                .await
                .map_err(|e| Error::Internal(format!("join: {e}")))??
        };

        // dedupe: same path+hash -> skip; same hash elsewhere -> reindex cheaply
        if !force {
            if let Some(existing) = self
                .engine
                .meta
                .get_document_by_path(source_id, path_str)
                .await?
            {
                if existing.hash == hash {
                    self.emit_ingest(source_id, path_str, IngestStatus::Skipped);
                    return Ok(IngestOutcome::Skipped);
                }
            }
        }

        let bytes = tokio::fs::read(path).await?;
        let doc_id = ragnarok_core::document_id(source_id, path_str);
        self.index_bytes(source_id, doc_id, path_str, path, &bytes, hash, force)
            .await
    }

    /// Ingest a virtual document (e.g. an IMAP message stored under
    /// `imap://<mailbox>/<uid>`).
    pub async fn ingest_virtual(
        &self,
        source_id: &SourceId,
        virtual_path: &str,
        bytes: &[u8],
    ) -> Result<IngestOutcome> {
        self.ingest_virtual_mode(source_id, virtual_path, bytes, false)
            .await
    }

    /// Explicit reindex variant — bypasses the content-hash dedupe skip
    /// (see [`ingest_path_reindex`]).
    pub async fn ingest_virtual_reindex(
        &self,
        source_id: &SourceId,
        virtual_path: &str,
        bytes: &[u8],
    ) -> Result<IngestOutcome> {
        self.ingest_virtual_mode(source_id, virtual_path, bytes, true)
            .await
    }

    async fn ingest_virtual_mode(
        &self,
        source_id: &SourceId,
        virtual_path: &str,
        bytes: &[u8],
        force: bool,
    ) -> Result<IngestOutcome> {
        self.emit_ingest(source_id, virtual_path, IngestStatus::Started);
        match self
            .ingest_virtual_inner(source_id, virtual_path, bytes, force)
            .await
        {
            Err(e) => {
                self.emit_ingest(source_id, virtual_path, IngestStatus::Failed);
                Err(e)
            }
            ok => ok,
        }
    }

    async fn ingest_virtual_inner(
        &self,
        source_id: &SourceId,
        virtual_path: &str,
        bytes: &[u8],
        force: bool,
    ) -> Result<IngestOutcome> {
        let hash = crate::scanner::hash_bytes(bytes);
        if !force {
            if let Some(existing) = self
                .engine
                .meta
                .get_document_by_path(source_id, virtual_path)
                .await?
            {
                if existing.hash == hash {
                    self.emit_ingest(source_id, virtual_path, IngestStatus::Skipped);
                    return Ok(IngestOutcome::Skipped);
                }
            }
        }
        let doc_id = ragnarok_core::document_id(source_id, virtual_path);
        let out = self
            .index_bytes(
                source_id,
                doc_id,
                virtual_path,
                Path::new(virtual_path),
                bytes,
                hash,
                force,
            )
            .await?;
        // persist raw bytes so the document viewer can stream virtual docs
        if out == IngestOutcome::Indexed {
            self.engine.meta.put_blob(doc_id, bytes).await?;
        }
        Ok(out)
    }

    /// Shared tail of both ingest paths: parse → chunk → embed → store.
    #[allow(clippy::too_many_arguments)]
    async fn index_bytes(
        &self,
        source_id: &SourceId,
        doc_id: ragnarok_core::DocumentId,
        path_str: &str,
        path: &Path,
        bytes: &[u8],
        hash: String,
        force: bool,
    ) -> Result<IngestOutcome> {
        // heavy work admitted through the backpressure gate
        let _permit = self
            .backpressure
            .acquire()
            .await
            .ok_or_else(|| Error::ResourceExhausted("shutting down".into()))?;

        // R3.8: `.mbox` fans out into per-message child documents —
        // `mail-parser` would otherwise index only the first message.
        // A file with no `From ` separators falls back to the normal
        // single-document parse below.
        if path
            .extension()
            .is_some_and(|e| e.eq_ignore_ascii_case("mbox"))
        {
            if let Some(out) = self
                .ingest_mbox(
                    source_id,
                    path_str,
                    bytes,
                    &hash,
                    std::fs::metadata(path_str)
                        .ok()
                        .and_then(|m| m.modified().ok())
                        .map(chrono::DateTime::<Utc>::from),
                    force,
                    None,
                )
                .await?
            {
                return Ok(out);
            }
        }
        let parsed = match parse_with(&self.parsers.read(), path, bytes) {
            Ok(p) => p,
            Err(Error::UnsupportedType(_)) => {
                self.emit_ingest(source_id, path_str, IngestStatus::Skipped);
                return Ok(IngestOutcome::Unsupported);
            }
            Err(e) => {
                self.emit_ingest(source_id, path_str, IngestStatus::Failed);
                return Err(e);
            }
        };
        self.emit_ingest(source_id, path_str, IngestStatus::Parsed);
        self.index_parsed(
            source_id,
            doc_id,
            path_str,
            parsed,
            bytes.len() as u64,
            hash,
            std::fs::metadata(path_str)
                .ok()
                .and_then(|m| m.modified().ok())
                .map(chrono::DateTime::<Utc>::from),
            force,
        )
        .await
    }

    /// Chunk + embed + store one parsed document.
    #[allow(clippy::too_many_arguments)]
    async fn index_parsed(
        &self,
        source_id: &SourceId,
        doc_id: ragnarok_core::DocumentId,
        path_str: &str,
        mut parsed: ParsedDocument,
        size: u64,
        hash: String,
        modified: Option<chrono::DateTime<Utc>>,
        force: bool,
    ) -> Result<IngestOutcome> {
        // Attachments are lifted out before chunking — they ingest as
        // separate child documents, never mixed into the parent text.
        let attachments = if path_str.contains("#att:") {
            Vec::new() // depth cap 1: children never nest further
        } else {
            std::mem::take(&mut parsed.attachments)
        };
        // normalize parsed text before chunking: markup and opaque
        // base64/hex runs explode the tokenizer without adding anything
        // searchable — a doc that cleans to nothing is skipped below
        for b in &mut parsed.blocks {
            b.text = crate::preprocess::clean(&b.text);
        }
        // R3.3: email quote dedup — registered duplicate paragraphs are
        // masked out of the embedding input (chunk text stays intact
        // for display). Registry writes ride the chunk transaction.
        // `#att:` children never dedup — quoted text inside an
        // attachment is a different content type (R3.3.5).
        let dedup_eligible =
            parsed.doc_type == ragnarok_core::DocType::Email && !path_str.contains("#att:");
        let dedup_write = if dedup_eligible {
            // R4.1/#66 staleness stamps: EVERY dedup-eligible email doc
            // gets the full policy fingerprint — even with zero
            // dedup-relevant paragraphs and even when dedup is
            // disabled — so enable/disable transitions and knob
            // changes are detectable (unstamped = pre-dedup).
            parsed.metadata.insert(
                ragnarok_store::staleness::DEDUP_FP_META_KEY.into(),
                self.email_dedup.index_fingerprint(),
            );
            for k in [
                "dedup.paragraphs",
                "dedup.deduped",
                "dedup.bytes_saved",
                "dedup.inline_segments",
                "dedup.inline_bytes",
            ] {
                parsed.metadata.remove(k);
            }
            if self.email_dedup.enabled {
                parsed.metadata.insert(
                    ragnarok_store::staleness::DEDUP_SCHEME_META_KEY.into(),
                    crate::dedup::SCHEME.into(),
                );
                self.plan_email_dedup(&mut parsed, doc_id).await?
            } else {
                parsed
                    .metadata
                    .remove(ragnarok_store::staleness::DEDUP_SCHEME_META_KEY);
                None
            }
        } else {
            None
        };
        let chunks = chunk_document(doc_id, &parsed, *self.cfg.read())?;
        if chunks.is_empty() {
            // nothing indexable — and if a previous version WAS indexed,
            // its chunks are stale now: drop the record so an emptied
            // file can't keep answering searches with old content
            if let Some(existing) = self
                .engine
                .meta
                .get_document_by_path(source_id, path_str)
                .await?
            {
                self.engine.delete_document(existing.id).await?;
            }
            self.emit_ingest(source_id, path_str, IngestStatus::Skipped);
            return Ok(IngestOutcome::Unsupported);
        }
        self.queue_depth.fetch_add(1, Ordering::Relaxed);
        // embed_source: masked embed text when dedup ran; "" for a
        // fully-deduped chunk keeps triples 1:1 with chunks — the
        // engine skips its vector upsert entirely.
        let texts: Vec<String> = chunks
            .iter()
            .map(|c| c.embed_source().unwrap_or_default().to_string())
            .collect();
        // embed + index under the depth counter — the decrement MUST run on
        // the error path too or the gauge leaks permanently
        let result = async {
            // R2.6: doc type rides along so the embedder applies the
            // per-type multivec row policy (budget + enablement)
            let triples = self.pool.embed_docs(&texts, parsed.doc_type).await?;
            let record = DocumentRecord {
                id: doc_id,
                source_id: source_id.clone(),
                path: path_str.to_string(),
                hash,
                doc_type: parsed.doc_type,
                size,
                modified,
                indexed_at: Utc::now(),
                chunk_count: chunks.len() as u32,
                metadata: parsed.metadata.clone(),
            };
            self.engine
                .index_document(&record, &chunks, &triples, dedup_write.as_ref())
                .await
        }
        .await;
        self.queue_depth.fetch_sub(1, Ordering::Relaxed);
        // a GPU that died mid-run is reported by the pool — persist the
        // reason so later boots start on CPU instead of re-crashing
        if let Some(reason) = self.pool.gpu_dead() {
            let _ = self.engine.meta.set_setting("gpu_dead", &reason).await;
        }
        result?;
        self.mark_indexed();
        self.emit_ingest(source_id, path_str, IngestStatus::Indexed);
        // child documents: each attachment ingests under a deterministic
        // `parent#att:{name}` path — same dedup semantics as top-level
        // docs (unchanged content hash → Skipped).
        for (i, att) in attachments.into_iter().enumerate() {
            self.ingest_attachment(source_id, path_str, parsed.doc_type, i, att, force)
                .await;
        }
        Ok(IngestOutcome::Indexed)
    }

    /// R3.3: plan email quote dedup for one parsed document — atomic
    /// registry claim (before embedding, so claim losers dedup),
    /// embed-text masking, and the ref set that commits with the
    /// chunk rows. Returns `None` when the doc has no dedup-relevant
    /// paragraphs.
    async fn plan_email_dedup(
        &self,
        parsed: &mut ParsedDocument,
        doc_id: ragnarok_core::DocumentId,
    ) -> Result<Option<ragnarok_store::pgmeta::DedupWrite>> {
        let hashes = crate::dedup::hashes(&parsed.blocks);
        if hashes.is_empty() {
            return Ok(None);
        }
        // Atomic first-writer-wins claim BEFORE embedding (issue #30):
        // hashes owned by other docs come back as `skipped` and are
        // masked out of embed_text; this doc's claims commit now so a
        // concurrent loser dedups instead of double-embedding.
        let skipped = self
            .engine
            .meta
            .claim_dedup(&doc_id.to_string(), &hashes, crate::dedup::SCHEME)
            .await?;
        let plan = crate::dedup::apply(&mut parsed.blocks, &skipped, &self.email_dedup);
        // R3.5: inline replies get a bounded `» ` excerpt of their
        // antecedent quote — attached AFTER hashing/masking so the
        // registry never sees context, and into BOTH stored text and
        // embed_text so the answer embeds with its context.
        let inline =
            crate::inline::attach(&mut parsed.blocks, plan.deduped_bytes, &self.email_dedup);
        // observability: per-doc dedup stats ride document metadata
        parsed
            .metadata
            .insert("dedup.paragraphs".into(), plan.paragraphs.to_string());
        parsed
            .metadata
            .insert("dedup.deduped".into(), plan.deduped.to_string());
        parsed
            .metadata
            .insert("dedup.bytes_saved".into(), plan.deduped_bytes.to_string());
        parsed
            .metadata
            .insert("dedup.inline_segments".into(), inline.segments.to_string());
        parsed
            .metadata
            .insert("dedup.inline_bytes".into(), inline.bytes.to_string());
        if plan.claims.is_empty() && plan.refs.is_empty() {
            return Ok(None);
        }
        Ok(Some(ragnarok_store::pgmeta::DedupWrite {
            claims: plan.claims,
            refs: plan.refs,
            scheme: crate::dedup::SCHEME.to_string(),
        }))
    }

    /// Ingest one attachment as a child document. Per-member failures
    /// never propagate — a broken attachment must not sink its parent.
    async fn ingest_attachment(
        &self,
        source_id: &SourceId,
        parent_path: &str,
        container: ragnarok_core::DocType,
        idx: usize,
        att: ragnarok_core::model::AttachmentRef,
        force: bool,
    ) {
        let child_path = format!("{parent_path}#att:{}", att.filename);
        if att.bytes.len() as u64 > self.max_file_bytes.load(Ordering::Relaxed) {
            self.emit_ingest(source_id, &child_path, IngestStatus::Skipped);
            return;
        }
        let hash = crate::scanner::hash_bytes(&att.bytes);
        if !force {
            if let Some(existing) = self
                .engine
                .meta
                .get_document_by_path(source_id, &child_path)
                .await
                .ok()
                .flatten()
            {
                if existing.hash == hash {
                    return; // unchanged → silent dedup (no event storm)
                }
            }
        }
        // R3.8: an `.mbox` *attachment* would hit the same single-message
        // misindexing — per-message splitting only fans out at the
        // top-level ingest sites, so reject honestly here rather than
        // silently index just the first message.
        if Path::new(&att.filename)
            .extension()
            .is_some_and(|e| e.eq_ignore_ascii_case("mbox"))
        {
            tracing::warn!(
                child_path,
                "mbox attachment skipped — message splitting applies to top-level .mbox files only"
            );
            self.emit_ingest(source_id, &child_path, IngestStatus::Skipped);
            return;
        }
        // the inner extension decides DocType — unsupported members skip
        // individually without failing the whole container
        let mut child = match parse_with(&self.parsers.read(), Path::new(&att.filename), &att.bytes)
        {
            Ok(p) => p,
            Err(_) => {
                self.emit_ingest(source_id, &child_path, IngestStatus::Skipped);
                return;
            }
        };
        child
            .metadata
            .insert("parent".into(), parent_path.to_owned());
        child
            .metadata
            .insert("container".into(), format!("{container:?}"));
        child
            .metadata
            .insert("attachment_idx".into(), idx.to_string());
        let child_id = ragnarok_core::document_id(source_id, &child_path);
        // boxed: recursion through the async fn is depth-capped by the
        // `#att:` guard but the compiler still needs the indirection
        let _ = Box::pin(self.index_parsed(
            source_id,
            child_id,
            &child_path,
            child,
            att.bytes.len() as u64,
            hash,
            None,
            force,
        ))
        .await;
    }

    /// R3.8: `.mbox` is a container of RFC-822 messages separated by
    /// `From ` envelope lines — NOT a single message. `mail-parser`
    /// would index only the first (silent misindexing), so the file
    /// fans out here instead: the container becomes a small manifest
    /// document at its own path (anchor for deletes, remote sweeps
    /// and byte re-fetch) and every message ingests as a
    /// `{path}#msg:{n}` child — dedup-eligible, since it IS an email.
    ///
    /// Returns `Ok(None)` when the file has no `From ` separators —
    /// callers fall back to the ordinary single-document parse (a
    /// renamed `.eml` still indexes rather than erroring).
    #[allow(clippy::too_many_arguments)]
    async fn ingest_mbox(
        &self,
        source_id: &SourceId,
        path_str: &str,
        bytes: &[u8],
        hash: &str,
        modified: Option<chrono::DateTime<Utc>>,
        force: bool,
        // Remote-source metadata (remote_url, title, …) merged into
        // the container doc — children resolve bytes through the
        // parent, mirroring `#att:` semantics.
        extra_meta: Option<&std::collections::HashMap<String, String>>,
    ) -> Result<Option<IngestOutcome>> {
        let messages = crate::mbox::split(bytes);
        if messages.is_empty() {
            return Ok(None);
        }
        let doc_id = ragnarok_core::document_id(source_id, path_str);

        // Parse every message up front — the manifest reuses their
        // headers, and per-message failures must not sink the rest.
        let mut parsed_msgs: Vec<(usize, ParsedDocument)> = Vec::new();
        let mut failed = 0usize;
        for m in &messages {
            // `.eml` suffix on the parse path picks EmailParser; the
            // document path stays `{file}#msg:{n}`.
            let parse_path = format!("{path_str}#msg:{}.eml", m.index);
            match parse_with(&self.parsers.read(), Path::new(&parse_path), &m.bytes) {
                Ok(mut p) => {
                    p.metadata.insert("parent".into(), path_str.to_owned());
                    p.metadata.insert("container".into(), "Mbox".to_string());
                    p.metadata.insert("msg_idx".into(), m.index.to_string());
                    parsed_msgs.push((m.index, p));
                }
                Err(e) => {
                    failed += 1;
                    self.emit_ingest(
                        source_id,
                        &format!("{path_str}#msg:{}", m.index),
                        IngestStatus::Failed,
                    );
                    tracing::warn!(error = %e, "mbox message {} failed to parse", m.index);
                }
            }
        }

        // Container document: a one-line-per-message manifest so the
        // mbox itself stays searchable ("which archive holds mail about
        // X") without duplicating message bodies. Capped — huge mboxes
        // don't inflate the parent.
        const MANIFEST_CAP: usize = 500;
        let shown = parsed_msgs.len().min(MANIFEST_CAP);
        let mut manifest = String::new();
        for (_, p) in parsed_msgs.iter().take(shown) {
            let date = p.metadata.get("date").cloned().unwrap_or_default();
            let from = p.metadata.get("from").cloned().unwrap_or_default();
            let subj = p.metadata.get("subject").cloned().unwrap_or_default();
            manifest.push_str(&format!("{date} | {from} | {subj}\n"));
        }
        if parsed_msgs.len() > shown {
            manifest.push_str(&format!(
                "… and {} more messages\n",
                parsed_msgs.len() - shown
            ));
        }
        let mut parent = ParsedDocument::new(path_str, ragnarok_core::DocType::Email);
        parent
            .metadata
            .insert("container".into(), "mbox".to_string());
        parent
            .metadata
            .insert("mbox_messages".into(), messages.len().to_string());
        if failed > 0 {
            parent
                .metadata
                .insert("mbox_failed".into(), failed.to_string());
        }
        if let Some(extra) = extra_meta {
            parent.metadata.extend(extra.clone());
        }
        parent.blocks.push(ragnarok_core::TextBlock::plain(format!(
            "mbox archive: {} messages\n{manifest}",
            messages.len()
        )));
        self.emit_ingest(source_id, path_str, IngestStatus::Parsed);
        let parent_out = self
            .index_parsed(
                source_id,
                doc_id,
                path_str,
                parent,
                bytes.len() as u64,
                hash.to_string(),
                modified,
                force,
            )
            .await?;

        // Children — same hash-skip semantics as `#att:` members.
        // `parsed_msgs` is consumed here (manifest already built);
        // per-child failures log + skip like attachments do — one bad
        // message must not sink its siblings or the container.
        let bytes_of: std::collections::HashMap<usize, &[u8]> = messages
            .iter()
            .map(|m| (m.index, m.bytes.as_slice()))
            .collect();
        let mut any_indexed = parent_out == IngestOutcome::Indexed;
        for (idx, child) in parsed_msgs {
            let child_path = format!("{path_str}#msg:{idx}");
            let msg_bytes = bytes_of[&idx];
            let child_hash = crate::scanner::hash_bytes(msg_bytes);
            if !force {
                if let Ok(Some(existing)) = self
                    .engine
                    .meta
                    .get_document_by_path(source_id, &child_path)
                    .await
                {
                    if existing.hash == child_hash {
                        continue; // unchanged → silent dedup
                    }
                }
            }
            let child_id = ragnarok_core::document_id(source_id, &child_path);
            match Box::pin(self.index_parsed(
                source_id,
                child_id,
                &child_path,
                child,
                msg_bytes.len() as u64,
                child_hash,
                None,
                force,
            ))
            .await
            {
                Ok(out) => any_indexed |= out == IngestOutcome::Indexed,
                Err(e) => {
                    self.emit_ingest(source_id, &child_path, IngestStatus::Failed);
                    tracing::warn!(error = %e, "mbox child {child_path} ingest failed");
                }
            }
        }

        // Shrink sweep: `#msg:` children beyond the current message
        // count are stale (a message was removed from the mbox).
        // Indices are From-line ordinals, so a middle deletion renumbers
        // later messages — positional identity, same tradeoff as
        // `#att:` filenames.
        let prefix = format!("{path_str}#msg:");
        let max_idx = messages.iter().map(|m| m.index).max().unwrap_or(0);
        for rec in self.engine.meta.list_documents(Some(source_id)).await? {
            let Some(rest) = rec.path.strip_prefix(&prefix) else {
                continue;
            };
            // grandchildren (`#msg:3#att:x`) die with their message via
            // the engine's `#att:` cascade — only inspect `#msg:` rows
            let idx: usize = match rest.split('#').next().unwrap_or("").parse() {
                Ok(i) => i,
                Err(_) => continue,
            };
            if idx > max_idx {
                let _ = self.engine.delete_document(rec.id).await;
            }
        }

        Ok(Some(if any_indexed {
            IngestOutcome::Indexed
        } else {
            IngestOutcome::Skipped
        }))
    }

    /// Drop a path from the index (file deleted/renamed away).
    pub async fn remove_path(&self, source_id: &SourceId, path: &Path) -> Result<bool> {
        let path_str = path.display().to_string();
        if let Some(doc) = self
            .engine
            .meta
            .get_document_by_path(source_id, &path_str)
            .await?
        {
            self.engine.delete_document(doc.id).await?;
            self.emit_ingest(source_id, &path_str, IngestStatus::Deleted);
            return Ok(true);
        }
        Ok(false)
    }

    /// Long-running task for one filesystem source: initial scan, then live
    /// watching. Returns when `cancel` fires or a fatal error occurs.
    pub async fn run_fs_source(self: &Arc<Self>, source: Source, cancel: CancellationToken) {
        let (root, recursive, include, exclude, watch) = match &source.config {
            SourceConfig::FileSystem {
                path,
                recursive,
                include,
                exclude,
                watch,
            } => (
                path.clone(),
                *recursive,
                include.clone(),
                exclude.clone(),
                *watch,
            ),
            _ => {
                self.set_state(&source.id, |s| {
                    s.status = SyncStatus::Error;
                    s.last_error = Some("not a filesystem source".into());
                });
                return;
            }
        };

        // ---- initial scan ----
        self.set_state(&source.id, |s| {
            s.status = SyncStatus::Scanning;
            // reset the counters — a rescan reuses the persisted state
            // and would otherwise accumulate across cycles
            s.files_indexed = 0;
        });
        let files = scan_directory(
            &root,
            recursive,
            &include,
            &exclude,
            self.max_file_bytes.load(Ordering::Relaxed),
        );
        let total = files.len() as u64;
        self.set_state(&source.id, |s| s.files_total = total);
        for path in &files {
            if cancel.is_cancelled() {
                return;
            }
            match self.ingest_path(&source.id, path).await {
                // Indexed = freshly ingested, Skipped = unchanged but
                // already in the index — both count toward files_indexed
                // (same semantic as the remote cycle); Unsupported does
                // not, it never lands in the index
                Ok(IngestOutcome::Indexed | IngestOutcome::Skipped) => {
                    self.set_state(&source.id, |s| {
                        s.files_indexed += 1;
                    })
                }
                Ok(_) => {}
                Err(e) => {
                    tracing::warn!(path = %path.display(), error = %e, "ingest failed");
                    self.set_state(&source.id, |s| {
                        s.last_error = Some(e.to_string());
                    });
                }
            }
        }
        self.set_state(&source.id, |s| {
            s.last_sync = Some(Utc::now());
        });

        // ---- live watch ----
        if !watch {
            self.set_state(&source.id, |s| s.status = SyncStatus::Idle);
            return;
        }
        let (tx, mut rx) = mpsc::channel::<FsEvent>(256);
        let _watcher = match FsWatcher::start(
            &root,
            recursive,
            Duration::from_millis(500),
            tx,
            cancel.clone(),
        ) {
            Ok(w) => w,
            Err(e) => {
                self.set_state(&source.id, |s| {
                    s.status = SyncStatus::Error;
                    s.last_error = Some(e.to_string());
                });
                return;
            }
        };
        self.set_state(&source.id, |s| s.status = SyncStatus::Watching);
        loop {
            tokio::select! {
                _ = cancel.cancelled() => break,
                ev = rx.recv() => {
                    let Some(ev) = ev else { break };
                    match ev.kind {
                        FsEventKind::Upsert => {
                            // watcher events bypass scan_directory — the same
                            // hidden/include/exclude/size rules apply here or
                            // `node_modules/x.js` would land in the index
                            if !crate::scanner::is_indexable(
                                &root, &ev.path, &include, &exclude, self.max_file_bytes.load(Ordering::Relaxed),
                            ) {
                                // a renamed-away path arrives as Upsert while
                                // the file is already gone — drop its stale
                                // indexed doc (excluded/never-indexed paths
                                // no-op via the lookup)
                                if crate::scanner::was_indexable(
                                    &root, &ev.path, &include, &exclude,
                                ) && matches!(
                                    self.remove_path(&source.id, &ev.path).await,
                                    Ok(true)
                                )
                                {
                                    self.set_state(&source.id, |s| {
                                        s.files_total = s.files_total.saturating_sub(1);
                                        s.files_indexed = s.files_indexed.saturating_sub(1);
                                    });
                                }
                                continue;
                            }
                            // a path not yet in the index grew the inventory
                            let path_str = ev.path.display().to_string();
                            let known = self
                                .engine
                                .meta
                                .get_document_by_path(&source.id, &path_str)
                                .await
                                .ok()
                                .flatten()
                                .is_some();
                            match self.ingest_path(&source.id, &ev.path).await {
                                Ok(IngestOutcome::Indexed) => self.set_state(&source.id, |s| {
                                    if !known {
                                        s.files_total += 1;
                                        s.files_indexed += 1;
                                    }
                                }),
                                // Unsupported either never enters the index
                                // (new path) or just lost its stale record
                                // (file emptied) — adjust both counters
                                Ok(IngestOutcome::Unsupported) => self.set_state(&source.id, |s| {
                                    if known {
                                        s.files_indexed = s.files_indexed.saturating_sub(1);
                                    } else {
                                        s.files_total += 1;
                                    }
                                }),
                                Ok(_) => {}
                                Err(e) => self.set_state(&source.id, |s| {
                                    s.last_error = Some(e.to_string());
                                }),
                            }
                        }
                        FsEventKind::Removed => {
                            if !crate::scanner::was_indexable(&root, &ev.path, &include, &exclude) {
                                continue;
                            }
                            match self.remove_path(&source.id, &ev.path).await {
                                Ok(true) => self.set_state(&source.id, |s| {
                                    s.files_total = s.files_total.saturating_sub(1);
                                    s.files_indexed = s.files_indexed.saturating_sub(1);
                                }),
                                Ok(false) => {}
                                Err(e) => self.set_state(&source.id, |s| {
                                    s.last_error = Some(e.to_string());
                                }),
                            }
                        }
                    }
                }
            }
        }
    }

    /// Ingest one remote document (Paperless/WebDAV/Web/Feed). Bytes are
    /// fetched on demand — the OCR/API text path never downloads the
    /// original and nothing is persisted to the blob table.
    pub async fn ingest_remote(
        &self,
        source_id: &SourceId,
        cfg: &SourceConfig,
        doc: &crate::remote::RemoteDoc,
    ) -> Result<IngestOutcome> {
        self.ingest_remote_mode(source_id, cfg, doc, false).await
    }

    /// Explicit reindex variant — bypasses the etag/hash dedupe skips
    /// (see [`ingest_path_reindex`]).
    pub async fn ingest_remote_reindex(
        &self,
        source_id: &SourceId,
        cfg: &SourceConfig,
        doc: &crate::remote::RemoteDoc,
    ) -> Result<IngestOutcome> {
        self.ingest_remote_mode(source_id, cfg, doc, true).await
    }

    async fn ingest_remote_mode(
        &self,
        source_id: &SourceId,
        cfg: &SourceConfig,
        doc: &crate::remote::RemoteDoc,
        force: bool,
    ) -> Result<IngestOutcome> {
        self.emit_ingest(source_id, &doc.vpath, IngestStatus::Started);
        match self.ingest_remote_inner(source_id, cfg, doc, force).await {
            Err(e) => {
                self.emit_ingest(source_id, &doc.vpath, IngestStatus::Failed);
                Err(e)
            }
            ok => ok,
        }
    }

    async fn ingest_remote_inner(
        &self,
        source_id: &SourceId,
        cfg: &SourceConfig,
        doc: &crate::remote::RemoteDoc,
        force: bool,
    ) -> Result<IngestOutcome> {
        // etag is the remote change token — unchanged docs skip everything
        let existing = self
            .engine
            .meta
            .get_document_by_path(source_id, &doc.vpath)
            .await?;
        if !force {
            if let (Some(e), Some(h)) = (&existing, &doc.etag) {
                if &e.hash == h {
                    self.emit_ingest(source_id, &doc.vpath, IngestStatus::Skipped);
                    return Ok(IngestOutcome::Skipped);
                }
            }
        }
        let doc_id = ragnarok_core::document_id(source_id, &doc.vpath);
        // R3.8: remote `.mbox` files fan out like local ones — fetch the
        // original and split into `#msg:` children. A file with no
        // `From ` separators falls through to the normal parse.
        if Path::new(&doc.vpath)
            .extension()
            .is_some_and(|e| e.eq_ignore_ascii_case("mbox"))
        {
            let (bytes, _mime) = crate::remote::fetch_doc(cfg, doc).await?;
            let hash = doc
                .etag
                .clone()
                .unwrap_or_else(|| crate::scanner::hash_bytes(&bytes));
            let mut meta = doc.metadata.clone();
            if !doc.title.is_empty() {
                meta.entry("title".into()).or_insert(doc.title.clone());
            }
            if let Some(out) = self
                .ingest_mbox(
                    source_id,
                    &doc.vpath,
                    &bytes,
                    &hash,
                    doc.modified,
                    force,
                    Some(&meta),
                )
                .await?
            {
                return Ok(out);
            }
        }
        // Cheap API text first (Paperless OCR, feed summary, web strip);
        // otherwise download the original and parse it.
        let (parsed, size, hash) = match crate::remote::index_text(cfg, doc).await? {
            Some(text) if !text.trim().is_empty() => {
                let hash = doc
                    .etag
                    .clone()
                    .unwrap_or_else(|| crate::scanner::hash_bytes(text.as_bytes()));
                // same dedupe as the download path: without an etag the
                // content hash decides whether re-embedding is needed
                if !force {
                    if let Some(e) = &existing {
                        if e.hash == hash {
                            self.emit_ingest(source_id, &doc.vpath, IngestStatus::Skipped);
                            return Ok(IngestOutcome::Skipped);
                        }
                    }
                }
                let mut p = ParsedDocument::new(&doc.vpath, mime_doctype(&doc.mime));
                p.blocks.push(ragnarok_core::TextBlock::plain(text));
                (p, doc.size.unwrap_or(0), hash)
            }
            _ => {
                let (bytes, mime) = crate::remote::fetch_doc(cfg, doc).await?;
                let hash = doc
                    .etag
                    .clone()
                    .unwrap_or_else(|| crate::scanner::hash_bytes(&bytes));
                if !force {
                    if let Some(e) = &existing {
                        if e.hash == hash {
                            self.emit_ingest(source_id, &doc.vpath, IngestStatus::Skipped);
                            return Ok(IngestOutcome::Skipped);
                        }
                    }
                }
                let parsed = match parse_with(&self.parsers.read(), Path::new(&doc.vpath), &bytes) {
                    Ok(mut p) => {
                        if p.doc_type == ragnarok_core::DocType::Unknown {
                            p.doc_type = mime_doctype(&mime);
                        }
                        p
                    }
                    Err(Error::UnsupportedType(_)) => {
                        self.emit_ingest(source_id, &doc.vpath, IngestStatus::Skipped);
                        return Ok(IngestOutcome::Unsupported);
                    }
                    Err(e) => {
                        self.emit_ingest(source_id, &doc.vpath, IngestStatus::Failed);
                        return Err(e);
                    }
                };
                (parsed, bytes.len() as u64, hash)
            }
        };
        let mut parsed = parsed;
        parsed.metadata.extend(doc.metadata.clone());
        if !doc.title.is_empty() {
            parsed
                .metadata
                .entry("title".into())
                .or_insert(doc.title.clone());
        }
        self.emit_ingest(source_id, &doc.vpath, IngestStatus::Parsed);
        self.index_parsed(
            source_id,
            doc_id,
            &doc.vpath,
            parsed,
            size,
            hash,
            doc.modified,
            force,
        )
        .await
    }

    /// Long-running poll loop for any remote (non-copying) source.
    pub async fn run_remote_source(self: &Arc<Self>, source: Source, cancel: CancellationToken) {
        let stored_interval = crate::remote::poll_interval(&source.config);
        loop {
            if cancel.is_cancelled() {
                return;
            }
            let interval = self.poll_interval(&source.id, stored_interval);
            self.set_state(&source.id, |s| s.status = SyncStatus::Syncing);
            match self.remote_cycle(&source, &cancel).await {
                Ok(_n) => self.set_state(&source.id, |s| {
                    s.status = SyncStatus::Idle;
                    s.last_sync = Some(Utc::now());
                    // files_indexed is maintained inside remote_cycle —
                    // adding the return value here would double-count
                }),
                Err(e) => {
                    tracing::warn!(source = %source.name, error = %e, "remote cycle failed");
                    self.set_state(&source.id, |s| {
                        s.status = SyncStatus::Error;
                        s.last_error = Some(e.to_string());
                    });
                }
            }
            tokio::select! {
                _ = cancel.cancelled() => return,
                _ = tokio::time::sleep(Duration::from_secs(interval)) => {}
            }
        }
    }

    /// One inventory-diff cycle: list remote docs, ingest new/changed,
    /// drop deleted. `files_total`/`files_indexed` reflect the last cycle.
    /// Public so one-shot drivers (`ragnarok digest`) can run a single
    /// pass without the polling loop.
    pub async fn remote_cycle(&self, source: &Source, cancel: &CancellationToken) -> Result<usize> {
        let docs = crate::remote::list(&source.config).await?;
        self.set_state(&source.id, |s| {
            s.files_total = docs.len() as u64;
            s.files_indexed = 0;
        });
        let mut seen = std::collections::HashSet::new();
        let mut indexed = 0usize;
        for d in &docs {
            if cancel.is_cancelled() {
                return Ok(indexed);
            }
            seen.insert(d.vpath.clone());
            match self.ingest_remote(&source.id, &source.config, d).await {
                Ok(IngestOutcome::Indexed) => {
                    indexed += 1;
                    self.set_state(&source.id, |s| s.files_indexed += 1);
                }
                // Skipped = already in the index — counts toward the indexed
                // total; Unsupported never lands in the index and must not
                Ok(IngestOutcome::Skipped) => self.set_state(&source.id, |s| s.files_indexed += 1),
                Ok(_) => {}
                Err(e) => {
                    tracing::warn!(vpath = %d.vpath, error = %e, "remote ingest failed");
                    self.set_state(&source.id, |s| {
                        s.last_error = Some(e.to_string());
                    });
                }
            }
        }
        // remote deletions propagate: anything indexed under this source
        // that the listing no longer advertises is dropped. Container
        // children (`parent#att:*`, `parent#msg:*` and their own
        // `#att:` grandchildren) are never in the listing — they live
        // or die with their container (delete_document cascades), so a
        // descendant whose ROOT path is still advertised must NOT be
        // swept. The root is the path before the first `#`-marker.
        for rec in self.engine.meta.list_documents(Some(&source.id)).await? {
            let root = rec
                .path
                .find("#att:")
                .into_iter()
                .chain(rec.path.find("#msg:"))
                .min()
                .map(|i| &rec.path[..i])
                .unwrap_or(rec.path.as_str());
            let child_of_seen = root != rec.path && seen.contains(root);
            if !seen.contains(&rec.path) && !child_of_seen {
                self.engine.delete_document(rec.id).await?;
                self.emit_ingest(&source.id, &rec.path, IngestStatus::Deleted);
            }
        }
        Ok(indexed)
    }

    /// Long-running poll loop for one IMAP source (strictly read-only).
    pub async fn run_imap_source(self: &Arc<Self>, source: Source, cancel: CancellationToken) {
        let (host, port, mailbox, tls, username, password_env, stored_interval) =
            match &source.config {
                SourceConfig::Imap {
                    host,
                    port,
                    mailbox,
                    tls,
                    username,
                    password_env,
                    poll_interval_secs,
                } => (
                    host.clone(),
                    *port,
                    mailbox.clone(),
                    *tls,
                    username.clone(),
                    password_env.clone(),
                    *poll_interval_secs,
                ),
                _ => return,
            };

        let password = match imap::resolve_password(&password_env) {
            Ok(p) => p,
            Err(e) => {
                self.set_state(&source.id, |s| {
                    s.status = SyncStatus::Error;
                    s.last_error = Some(e.to_string());
                });
                return;
            }
        };

        loop {
            if cancel.is_cancelled() {
                return;
            }
            let interval = self.poll_interval(&source.id, stored_interval);
            self.set_state(&source.id, |s| s.status = SyncStatus::Syncing);
            let cycle = self
                .imap_cycle(&source.id, &host, port, tls, &username, &password, &mailbox)
                .await;
            match cycle {
                Ok(_n) => {
                    // files_indexed mirrors the actual index — a restart
                    // cycle ingests nothing new yet the mail docs persist
                    let in_index = self
                        .engine
                        .meta
                        .list_documents(Some(&source.id))
                        .await
                        .map(|d| d.len() as u64)
                        .unwrap_or(0);
                    self.set_state(&source.id, |s| {
                        s.status = SyncStatus::Idle;
                        s.last_sync = Some(Utc::now());
                        s.files_indexed = in_index;
                    });
                }
                Err(e) => {
                    tracing::warn!(source = %source.name, error = %e, "imap cycle failed");
                    self.set_state(&source.id, |s| {
                        s.status = SyncStatus::Error;
                        s.last_error = Some(e.to_string());
                    });
                }
            }
            tokio::select! {
                _ = cancel.cancelled() => return,
                _ = tokio::time::sleep(imap::poll_duration(interval)) => {}
            }
        }
    }

    /// One incremental sync cycle against the mailbox.
    #[allow(clippy::too_many_arguments)]
    async fn imap_cycle(
        &self,
        source_id: &SourceId,
        host: &str,
        port: u16,
        tls: bool,
        username: &str,
        password: &str,
        mailbox: &str,
    ) -> Result<usize> {
        let client = imap::connect(host, port, tls).await?;
        let (mut session, mb) = imap::open_readonly(client, username, password, mailbox).await?;
        self.set_state(source_id, |s| s.files_total = mb.exists as u64);

        // UIDVALIDITY change invalidates all stored UIDs -> resync from 0
        let state = self.engine.meta.imap_get(source_id, mailbox).await?;
        let mut last_uid = match state {
            Some((v, uid)) if v == mb.uid_validity => uid,
            _ => 0,
        };

        let mut indexed = 0usize;
        loop {
            let (msgs, highest) = imap::fetch_since(&mut session, last_uid, 256).await?;
            let batch_len = msgs.len();
            for msg in msgs {
                // `.eml` suffix routes the message through the email parser
                let vpath = format!("imap://{mailbox}/{}.eml", msg.uid);
                match self.ingest_virtual(source_id, &vpath, &msg.bytes).await {
                    Ok(IngestOutcome::Indexed | IngestOutcome::Skipped) => indexed += 1,
                    Ok(_) => {}
                    Err(e) => tracing::warn!(uid = msg.uid, error = %e, "imap ingest failed"),
                }
            }
            // persist whenever the cursor moved — including batches of
            // body-less messages where `msgs` is empty but `highest` ran
            // ahead; otherwise the next cycle refetches them forever
            if highest > last_uid {
                last_uid = highest;
                self.engine
                    .meta
                    .imap_update(source_id, mailbox, mb.uid_validity, last_uid)
                    .await?;
            }
            if batch_len < 256 {
                break;
            }
        }
        imap::logout(&mut session).await;
        Ok(indexed)
    }

    /// Spawn tasks for every configured source; returns the join handles.
    /// A source that already has a task is first stopped — respawning
    /// must never stack watchers/pollers.
    pub async fn spawn_all(
        self: &Arc<Self>,
        sources: Vec<Source>,
        cancel: CancellationToken,
    ) -> Vec<tokio::task::JoinHandle<()>> {
        let mut handles = Vec::new();
        for src in sources {
            // persist source registration
            let _ = self.engine.meta.upsert_source(&src).await;
            // stop any task still running for this source (rescan /
            // re-register) — otherwise watchers and pollers stack up
            self.stop_source(&src.id);
            let this = self.clone();
            // child token: global cancel still kills everything, but the
            // source task can be stopped individually
            let child = cancel.child_token();
            self.tasks.insert(src.id.clone(), child.clone());
            match &src.config {
                SourceConfig::FileSystem { .. } => {
                    handles.push(tokio::spawn(async move {
                        this.run_fs_source(src, child).await;
                    }));
                }
                SourceConfig::Imap { .. } => {
                    handles.push(tokio::spawn(async move {
                        this.run_imap_source(src, child).await;
                    }));
                }
                SourceConfig::Paperless { .. }
                | SourceConfig::WebDav { .. }
                | SourceConfig::Web { .. }
                | SourceConfig::Feed { .. }
                | SourceConfig::S3 { .. }
                | SourceConfig::Git { .. }
                | SourceConfig::CalDav { .. }
                | SourceConfig::Maildir { .. } => {
                    handles.push(tokio::spawn(async move {
                        this.run_remote_source(src, child).await;
                    }));
                }
            }
        }
        handles
    }

    /// Stop the crawl task of one source, if any is running.
    pub fn stop_source(&self, id: &SourceId) {
        if let Some((_, tok)) = self.tasks.remove(id) {
            tok.cancel();
        }
    }
}

/// Map an advertised MIME type to a `DocType` for remote documents whose
/// parser path can't be identified from a file extension.
fn mime_doctype(mime: &str) -> ragnarok_core::DocType {
    use ragnarok_core::DocType;
    let m = mime.split(';').next().unwrap_or(mime).trim().to_lowercase();
    match m.as_str() {
        "application/pdf" => DocType::Pdf,
        "message/rfc822" => DocType::Email,
        "text/html" => DocType::Html,
        "text/markdown" => DocType::Markdown,
        "application/epub+zip" => DocType::Text,
        "application/zip" => DocType::Unknown,
        _ if m.contains("opendocument") => DocType::Word,
        _ if m == "text/csv" || m == "text/tab-separated-values" => DocType::Spreadsheet,
        _ if m.contains("jsonl") || m.contains("ndjson") => DocType::Text,
        _ if m.contains("word") => DocType::Word,
        _ if m.contains("sheet") || m.contains("excel") => DocType::Spreadsheet,
        _ if m.contains("presentation") || m.contains("powerpoint") => DocType::Presentation,
        _ if m.starts_with("image/") => DocType::Image,
        _ if m.starts_with("text/") => DocType::Text,
        _ => DocType::Unknown,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ragnarok_core::{CrawlerConfig, DocType, ResourceConfig};
    use ragnarok_inference::HashingEmbedder;
    use ragnarok_store::SearchEngine;
    use std::fs;

    pub(super) async fn pipeline(dir: &Path) -> Arc<IngestPipeline> {
        pipeline_cfg(
            dir,
            &CrawlerConfig::default(),
            &ragnarok_core::EmailDedupConfig::default(),
        )
        .await
    }

    pub(super) async fn pipeline_cfg(
        dir: &Path,
        crawler: &CrawlerConfig,
        email_dedup: &ragnarok_core::EmailDedupConfig,
    ) -> Arc<IngestPipeline> {
        let pg = ragnarok_testsupport::postgres()
            .await
            .database("pipeline")
            .await
            .unwrap();
        let url = pg.url().to_string();
        std::mem::forget(pg);
        let meta = Arc::new(ragnarok_store::MetadataDb::connect(&url, 4).await.unwrap());
        let q = ragnarok_testsupport::qdrant().await;
        let col = q.reserve("pipeline");
        let qcfg = ragnarok_core::QdrantConfig {
            url: Some(q.grpc_url().to_string()),
            collection: Some(col.name().to_string()),
        };
        std::mem::forget(col);
        let embedder = Arc::new(HashingEmbedder::default());
        let engine = SearchEngine::open(
            dir,
            meta,
            embedder.clone(),
            1024,
            &qcfg,
            Default::default(),
            Default::default(),
            email_dedup.enabled,
        )
        .await
        .unwrap();
        let bp = BackpressureController::new(ResourceConfig::default());
        let pool = InferencePool::new(embedder, 2, 4, bp.clone());
        let (tx, _rx) = broadcast::channel(16);
        IngestPipeline::new(engine, pool, bp, crawler, email_dedup, tx)
    }

    #[tokio::test]
    async fn ingest_file_roundtrip() {
        let dir = tempfile::tempdir().unwrap();
        let p = pipeline(dir.path()).await;
        let f = dir.path().join("note.txt");
        fs::write(&f, "the quick brown fox jumps").unwrap();
        let src = SourceId::from("s1");
        let out = p.ingest_path(&src, &f).await.unwrap();
        assert_eq!(out, IngestOutcome::Indexed);
        assert!(p.files_per_sec() >= 0.0);
        // second run -> skipped by hash
        let out = p.ingest_path(&src, &f).await.unwrap();
        assert_eq!(out, IngestOutcome::Skipped);
        // change content -> reindex
        fs::write(&f, "completely new content about walruses").unwrap();
        let out = p.ingest_path(&src, &f).await.unwrap();
        assert_eq!(out, IngestOutcome::Indexed);
        // remove
        assert!(p.remove_path(&src, &f).await.unwrap());
        assert!(!p.remove_path(&src, &f).await.unwrap());
    }

    #[tokio::test]
    async fn virtual_ingest_for_emails() {
        let dir = tempfile::tempdir().unwrap();
        let p = pipeline(dir.path()).await;
        let eml = b"From: a@x\r\nSubject: hello\r\n\r\nmail body text\r\n";
        let out = p
            .ingest_virtual(&SourceId::from("imap"), "imap://INBOX/42.eml", eml)
            .await
            .unwrap();
        assert_eq!(out, IngestOutcome::Indexed);
        let out = p
            .ingest_virtual(&SourceId::from("imap"), "imap://INBOX/42.eml", eml)
            .await
            .unwrap();
        assert_eq!(out, IngestOutcome::Skipped);
        // searchable
        let hits = p
            .engine
            .search(&ragnarok_core::SearchRequest::new("mail body"))
            .await
            .unwrap();
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].doc_type, DocType::Email);
    }

    /// R3.1: threading headers survive parse → pipeline → documents row.
    #[tokio::test]
    async fn email_threading_headers_persist() {
        let dir = tempfile::tempdir().unwrap();
        let p = pipeline(dir.path()).await;
        let eml = b"From: a@x\r\nSubject: re: hi\r\n\
Message-ID: <m3@host>\r\n\
In-Reply-To: <m2@host>\r\n\
References: <m0@host> <m1@host>\r\n\r\nmail body text\r\n";
        let src = SourceId::from("imap");
        let path = "imap://INBOX/thread.eml";
        let out = p.ingest_virtual(&src, path, eml).await.unwrap();
        assert_eq!(out, IngestOutcome::Indexed);
        let rec = p
            .engine
            .meta
            .get_document_by_path(&src, path)
            .await
            .unwrap()
            .expect("document row");
        assert_eq!(rec.metadata["message_id"], "m3@host");
        assert_eq!(
            rec.metadata["in_reply_to"],
            serde_json::to_string(&["m2@host"]).unwrap()
        );
        assert_eq!(
            rec.metadata["references"],
            serde_json::to_string(&["m0@host", "m1@host"]).unwrap()
        );
    }

    /// R3.1: non-email documents never gain the threading keys.
    #[tokio::test]
    async fn non_email_has_no_threading_keys() {
        let dir = tempfile::tempdir().unwrap();
        let p = pipeline(dir.path()).await;
        let f = dir.path().join("note.txt");
        fs::write(&f, "plain text note").unwrap();
        let src = SourceId::from("fs");
        p.ingest_path(&src, &f).await.unwrap();
        let rec = p
            .engine
            .meta
            .get_document_by_path(&src, &f.display().to_string())
            .await
            .unwrap()
            .expect("document row");
        for k in ["message_id", "in_reply_to", "references"] {
            assert!(!rec.metadata.contains_key(k), "unexpected key {k}");
        }
    }

    /// Full source lifecycle: initial scan indexes files, watch task picks
    /// up new files, deletion removes them from the index.
    #[tokio::test]
    async fn run_fs_source_scans_and_watches() {
        let dir = tempfile::tempdir().unwrap();
        let p = pipeline(dir.path()).await;
        let docs = tempfile::tempdir().unwrap();
        fs::write(docs.path().join("one.txt"), "alpha bravo charlie").unwrap();

        let src = Source::new(
            "live",
            SourceConfig::FileSystem {
                path: docs.path().to_path_buf(),
                recursive: true,
                include: vec![],
                exclude: vec![],
                watch: true,
            },
        );
        let sid = src.id.clone();
        let cancel = CancellationToken::new();
        let task = tokio::spawn({
            let p = p.clone();
            let c = cancel.clone();
            async move { p.run_fs_source(src, c).await }
        });
        // initial scan picks up the file; the source transitions to
        // Watching only after the scan finishes — poll for both
        tokio::time::timeout(Duration::from_secs(5), async {
            loop {
                let st = p.states().into_iter().find(|s| s.source_id == sid);
                if p.engine.meta.doc_count().await.unwrap() == 1
                    && st.is_some_and(|s| s.status == SyncStatus::Watching)
                {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(25)).await;
            }
        })
        .await
        .unwrap();
        let st = p.states().into_iter().find(|s| s.source_id == sid).unwrap();
        assert_eq!(st.files_total, 1);

        // new file lands in the index via the debounced watcher
        fs::write(docs.path().join("two.txt"), "delta echo foxtrot").unwrap();
        tokio::time::timeout(Duration::from_secs(5), async {
            loop {
                if p.engine.meta.doc_count().await.unwrap() == 2 {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(25)).await;
            }
        })
        .await
        .unwrap();

        // deletion removes it
        fs::remove_file(docs.path().join("two.txt")).unwrap();
        tokio::time::timeout(Duration::from_secs(5), async {
            loop {
                if p.engine.meta.doc_count().await.unwrap() == 1 {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(25)).await;
            }
        })
        .await
        .unwrap();

        cancel.cancel();
        tokio::time::timeout(Duration::from_secs(5), task)
            .await
            .unwrap()
            .unwrap();
    }

    /// `watch = false` sources go Idle after the initial scan.
    #[tokio::test]
    async fn run_fs_source_no_watch_goes_idle() {
        let dir = tempfile::tempdir().unwrap();
        let p = pipeline(dir.path()).await;
        let docs = tempfile::tempdir().unwrap();
        fs::write(docs.path().join("a.txt"), "idle scan content").unwrap();
        let src = Source::new(
            "once",
            SourceConfig::FileSystem {
                path: docs.path().to_path_buf(),
                recursive: false,
                include: vec![],
                exclude: vec![],
                watch: false,
            },
        );
        let sid = src.id.clone();
        p.run_fs_source(src, CancellationToken::new()).await;
        let st = p.states().into_iter().find(|s| s.source_id == sid).unwrap();
        assert_eq!(st.status, SyncStatus::Idle);
        assert!(st.last_sync.is_some());
        assert_eq!(p.engine.meta.doc_count().await.unwrap(), 1);
    }

    /// Unsupported file type is skipped, not an error.
    #[tokio::test]
    async fn ingest_skips_unsupported() {
        let dir = tempfile::tempdir().unwrap();
        let p = pipeline(dir.path()).await;
        let f = dir.path().join("img.xyz");
        fs::write(&f, vec![0u8, 159, 146, 150]).unwrap();
        let out = p.ingest_path(&SourceId::from("s"), &f).await.unwrap();
        assert_eq!(out, IngestOutcome::Unsupported);
        // unparseable but known extension -> error propagates
        let bad = dir.path().join("bad.pdf");
        fs::write(&bad, b"definitely not a pdf").unwrap();
        let r = p.ingest_path(&SourceId::from("s"), &bad).await;
        assert!(r.is_err());
    }

    /// spawn_all registers sources and returns one handle per source.
    #[tokio::test]
    async fn spawn_all_registers_and_spawns() {
        let dir = tempfile::tempdir().unwrap();
        let p = pipeline(dir.path()).await;
        let docs = tempfile::tempdir().unwrap();
        fs::write(docs.path().join("x.txt"), "spawn all test").unwrap();
        let src = Source::new(
            "s",
            SourceConfig::FileSystem {
                path: docs.path().to_path_buf(),
                recursive: false,
                include: vec![],
                exclude: vec![],
                watch: false,
            },
        );
        let handles = p
            .spawn_all(vec![src.clone()], CancellationToken::new())
            .await;
        assert_eq!(handles.len(), 1);
        for h in handles {
            h.await.unwrap();
        }
        assert!(p
            .engine
            .meta
            .list_sources()
            .await
            .unwrap()
            .iter()
            .any(|s| s.id == src.id));
    }

    /// A malformed source config drives the state to Error.
    #[tokio::test]
    async fn run_fs_source_wrong_config_type_errors() {
        let dir = tempfile::tempdir().unwrap();
        let p = pipeline(dir.path()).await;
        let src = Source::new(
            "bad",
            SourceConfig::Imap {
                host: "h".into(),
                port: 993,
                mailbox: "INBOX".into(),
                tls: true,
                username: "u".into(),
                password_env: "P".into(),
                poll_interval_secs: 60,
            },
        );
        let sid = src.id.clone();
        p.run_fs_source(src, CancellationToken::new()).await;
        let st = p.states().into_iter().find(|s| s.source_id == sid).unwrap();
        assert_eq!(st.status, SyncStatus::Error);
    }

    /// Full read-only IMAP sync over a real socket: scripted server,
    /// run_imap_source -> imap_cycle -> fetch_since -> ingest_virtual ->
    /// blob storage + imap_state persistence.
    #[tokio::test]
    async fn run_imap_source_syncs_over_socket() {
        use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};

        let dir = tempfile::tempdir().unwrap();
        let p = pipeline(dir.path()).await;
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let transcript = Arc::new(parking_lot::Mutex::new(Vec::<String>::new()));
        let t2 = transcript.clone();

        tokio::spawn(async move {
            loop {
                let Ok((sock, _)) = listener.accept().await else {
                    break;
                };
                let t3 = t2.clone();
                tokio::spawn(async move {
                    let (r, mut w) = sock.into_split();
                    let mut lines = BufReader::new(r).lines();
                    w.write_all(b"* OK ready\r\n").await.unwrap();
                    while let Ok(Some(line)) = lines.next_line().await {
                        t3.lock().push(line.clone());
                        let tag = line.split_whitespace().next().unwrap_or("a1");
                        let up = line.to_uppercase();
                        let resp = if up.contains(" LOGIN ") {
                            format!("{tag} OK\r\n")
                        } else if up.contains(" EXAMINE ") {
                            format!(
                                "* 2 EXISTS\r\n* OK [UIDVALIDITY 55] ok\r\n\
                                 {tag} OK [READ-ONLY] EXAMINE done\r\n"
                            )
                        } else if up.contains("UID FETCH") {
                            let m = b"From: sync@x\r\nSubject: synced\r\n\r\nimap body\r\n";
                            format!(
                                "* 1 FETCH (UID 77 BODY[] {{{}}}\r\n{}\r\n)\r\n{tag} OK\r\n",
                                m.len() + 2,
                                String::from_utf8_lossy(m)
                            )
                        } else if up.contains("LOGOUT") {
                            format!("* BYE\r\n{tag} OK\r\n")
                        } else {
                            format!("{tag} OK\r\n")
                        };
                        if w.write_all(resp.as_bytes()).await.is_err() {
                            break;
                        }
                    }
                });
            }
        });

        unsafe { std::env::set_var("RAGNAROK_TEST_IMAP_PW", "pw") };
        let src = Source::new(
            "mail",
            SourceConfig::Imap {
                host: "127.0.0.1".into(),
                port,
                mailbox: "INBOX".into(),
                tls: false,
                username: "u".into(),
                password_env: "RAGNAROK_TEST_IMAP_PW".into(),
                poll_interval_secs: 3600,
            },
        );
        let sid = src.id.clone();
        let cancel = CancellationToken::new();
        let p2 = p.clone();
        let c = cancel.clone();
        let task = tokio::spawn(async move { p2.run_imap_source(src, c).await });

        // wait until the cycle indexed the message
        tokio::time::timeout(Duration::from_secs(10), async {
            loop {
                if p.engine.meta.doc_count().await.unwrap() >= 1 {
                    return;
                }
                tokio::time::sleep(Duration::from_millis(50)).await;
            }
        })
        .await
        .expect("imap sync timed out");
        cancel.cancel();
        let _ = tokio::time::timeout(Duration::from_secs(5), task).await;

        // document ingested under the virtual path, blob persisted, uid saved
        let doc = p
            .engine
            .meta
            .get_document_by_path(&sid, "imap://INBOX/77.eml")
            .await
            .unwrap()
            .expect("virtual doc indexed");
        assert_eq!(doc.doc_type, DocType::Email);
        assert!(p.engine.meta.get_blob(doc.id).await.unwrap().is_some());
        assert_eq!(
            p.engine.meta.imap_get(&sid, "INBOX").await.unwrap(),
            Some((55, 77))
        );

        // searchable + source state observed
        let hits = p
            .engine
            .search(&ragnarok_core::SearchRequest::new("imap body"))
            .await
            .unwrap();
        assert_eq!(hits.len(), 1);

        // protocol audit: only read-only commands on the wire
        let all = transcript.lock().join("\n").to_uppercase();
        assert!(all.contains(" EXAMINE "));
        assert!(all.contains("UID FETCH"));
        for bad in ["SELECT", "STORE", "EXPUNGE", "DELETE", "COPY", "APPEND"] {
            assert!(!all.contains(bad), "{bad} emitted: {all}");
        }
        unsafe { std::env::remove_var("RAGNAROK_TEST_IMAP_PW") };
    }

    /// IMAP source with missing password env fails into Error state.
    #[tokio::test]
    async fn run_imap_source_missing_password() {
        let dir = tempfile::tempdir().unwrap();
        let p = pipeline(dir.path()).await;
        let src = Source::new(
            "mail",
            SourceConfig::Imap {
                host: "127.0.0.1".into(),
                port: 1, // unreachable anyway
                mailbox: "INBOX".into(),
                tls: false,
                username: "u".into(),
                password_env: "RAGNAROK_DEFINITELY_MISSING_PW".into(),
                poll_interval_secs: 3600,
            },
        );
        let sid = src.id.clone();
        let p2 = p.clone();
        let c = CancellationToken::new();
        let task = tokio::spawn(async move { p2.run_imap_source(src, c).await });
        tokio::time::timeout(Duration::from_secs(5), task)
            .await
            .unwrap()
            .unwrap();
        let st = p.states().into_iter().find(|s| s.source_id == sid).unwrap();
        assert_eq!(st.status, SyncStatus::Error);
        assert!(st
            .last_error
            .unwrap()
            .contains("RAGNAROK_DEFINITELY_MISSING_PW"));
    }

    /// Remote (non-copying) source lifecycle over a real socket:
    /// listing → index via stripped text → etag-dedupe skip → remote
    /// deletion propagates. Nothing lands in the blob table or on disk.
    #[tokio::test]
    async fn run_web_source_cycle_end_to_end() {
        use std::io::{Read, Write};
        use std::net::TcpListener;
        use std::sync::{Arc as SArc, Mutex as SMutex};

        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let base = format!("http://{}", l.local_addr().unwrap());
        let hits = SArc::new(SMutex::new(Vec::<String>::new()));
        let hits2 = hits.clone();
        std::thread::spawn(move || {
            for stream in l.incoming() {
                let Ok(mut s) = stream else { continue };
                let mut buf = [0u8; 4096];
                let n = s.read(&mut buf).unwrap_or(0);
                let req = String::from_utf8_lossy(&buf[..n]);
                let path = req.split_whitespace().nth(1).unwrap_or("/").to_owned();
                hits2.lock().unwrap().push(path.clone());
                let (body, ctype) = match path.as_str() {
                    "/a" => (
                        "<html><title>Seite A</title><body><p>web seite alpha inhalt</p></body></html>",
                        "text/html",
                    ),
                    "/b" => ("<html><body>seite beta text</body></html>", "text/html"),
                    _ => continue,
                };
                let _ = s.write_all(
                    format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: {ctype}\r\nETag: \"e-{path}\"\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                        body.len()
                    )
                    .as_bytes(),
                );
            }
        });

        let dir = tempfile::tempdir().unwrap();
        let p = pipeline(dir.path()).await;
        let mut src = Source::new(
            "websrc",
            SourceConfig::Web {
                urls: vec![format!("{base}/a"), format!("{base}/b")],
                follow_links: false,
                poll_interval_secs: 3600,
            },
        );
        let sid = src.id.clone();
        p.engine.meta.upsert_source(&src).await.unwrap();
        let cancel = CancellationToken::new();

        // cycle 1: both pages indexed, OCR/strip path — no blobs stored
        let n = p.remote_cycle(&src, &cancel).await.unwrap();
        assert_eq!(n, 2);
        assert_eq!(p.engine.meta.doc_count().await.unwrap(), 2);
        assert!(hits.lock().unwrap().len() >= 2);
        let rec = p
            .engine
            .meta
            .get_document_by_path(&sid, &format!("{base}/a"))
            .await
            .unwrap()
            .unwrap();
        assert_eq!(rec.hash, "\"e-/a\""); // remote etag is the hash
        assert!(p.engine.meta.get_blob(rec.id).await.unwrap().is_none());
        let hits_search = p
            .engine
            .search(&ragnarok_core::SearchRequest::new("alpha inhalt"))
            .await
            .unwrap();
        assert!(!hits_search.is_empty());
        assert_eq!(hits_search[0].doc_type, DocType::Html);
        assert_eq!(hits_search[0].path, format!("{base}/a"));

        // cycle 2: etags unchanged → nothing re-indexed
        let n = p.remote_cycle(&src, &cancel).await.unwrap();
        assert_eq!(n, 0);

        // remote deletion propagates to the index
        if let SourceConfig::Web { urls, .. } = &mut src.config {
            urls.truncate(1);
        }
        let n = p.remote_cycle(&src, &cancel).await.unwrap();
        assert_eq!(n, 0);
        assert_eq!(p.engine.meta.doc_count().await.unwrap(), 1);
        assert!(p
            .engine
            .meta
            .get_document_by_path(&sid, &format!("{base}/b"))
            .await
            .unwrap()
            .is_none());
    }
}

#[cfg(test)]
mod attachment_tests {
    use super::tests::{pipeline, pipeline_cfg};
    use super::{IngestOutcome, IngestPipeline};
    use ragnarok_core::{CrawlerConfig, DocumentRecord, SourceId};
    use std::fs;
    use std::io::Write;

    fn eml_with_txt_attachment() -> Vec<u8> {
        // text attachment → child doc with parent metadata
        let inner = b"aW52b2ljZSA0NzExIGRvY3VtZW50IGNvbnRlbnQ="; // base64 "invoice 4711 document content"
        format!(
            "From: a@x\r\nSubject: s\r\nMIME-Version: 1.0\r\n\
Content-Type: multipart/mixed; boundary=\"BB\"\r\n\r\n\
--BB\r\nContent-Type: text/plain\r\n\r\nmail body text\r\n\
--BB\r\nContent-Type: text/plain; name=\"rechnung.txt\"\r\n\
Content-Disposition: attachment; filename=\"rechnung.txt\"\r\n\
Content-Transfer-Encoding: base64\r\n\r\n{}\r\n--BB--\r\n",
            String::from_utf8_lossy(inner)
        )
        .into_bytes()
    }

    #[tokio::test]
    async fn eml_attachment_ingests_as_child() {
        let dir = tempfile::tempdir().unwrap();
        let p = pipeline(dir.path()).await;
        let src = SourceId::from("s1");
        let out = p
            .ingest_virtual(&src, "/mail/m.eml", &eml_with_txt_attachment())
            .await
            .unwrap();
        assert_eq!(out, super::IngestOutcome::Indexed);
        let child = p
            .engine
            .meta
            .get_document_by_path(&src, "/mail/m.eml#att:rechnung.txt")
            .await
            .unwrap()
            .expect("child doc missing");
        assert_eq!(child.metadata["parent"], "/mail/m.eml");
        assert_eq!(child.metadata["attachment_idx"], "0");
        // child text is searchable
        let hits = p
            .engine
            .search(&ragnarok_core::SearchRequest::new("invoice 4711"))
            .await
            .unwrap();
        assert!(hits.iter().any(|h| h.path.contains("#att:")), "{hits:?}");
        // dedup: same mail again → no duplicate child
        let _ = p
            .ingest_virtual(&src, "/mail/m.eml", &eml_with_txt_attachment())
            .await
            .unwrap();
        let docs = p.engine.meta.list_documents(Some(&src)).await.unwrap();
        assert_eq!(docs.iter().filter(|d| d.path.contains("#att:")).count(), 1);
        // cascade: deleting the parent removes the child
        let parent = p
            .engine
            .meta
            .get_document_by_path(&src, "/mail/m.eml")
            .await
            .unwrap()
            .unwrap();
        p.engine.delete_document(parent.id).await.unwrap();
        assert!(p
            .engine
            .meta
            .get_document_by_path(&src, "/mail/m.eml#att:rechnung.txt")
            .await
            .unwrap()
            .is_none());
    }

    #[tokio::test]
    async fn zip_members_ingest_and_skip_unsupported() {
        let dir = tempfile::tempdir().unwrap();
        let p = pipeline(dir.path()).await;
        let src = SourceId::from("s1");
        let mut w = zip::ZipWriter::new(std::io::Cursor::new(Vec::new()));
        let opts = zip::write::SimpleFileOptions::default();
        w.start_file("notizen.txt", opts).unwrap();
        w.write_all(b"zip member notes walrus content").unwrap();
        w.start_file("binary.bin", opts).unwrap();
        w.write_all(&[0u8, 159, 146, 150][..]).unwrap();
        let z = w.finish().unwrap().into_inner();
        let out = p.ingest_virtual(&src, "/docs/a.zip", &z).await.unwrap();
        assert_eq!(out, super::IngestOutcome::Indexed);
        assert!(p
            .engine
            .meta
            .get_document_by_path(&src, "/docs/a.zip#att:notizen.txt")
            .await
            .unwrap()
            .is_some());
        // .bin member has no parser → skipped individually, not fatal
        assert!(p
            .engine
            .meta
            .get_document_by_path(&src, "/docs/a.zip#att:binary.bin")
            .await
            .unwrap()
            .is_none());
        // search hits the member content
        let hits = p
            .engine
            .search(&ragnarok_core::SearchRequest::new("walrus"))
            .await
            .unwrap();
        assert!(hits.iter().any(|h| h.path.contains("#att:")));
    }

    #[tokio::test]
    async fn remote_cycle_sweep_keeps_advertised_att_children() {
        // a maildir message with a text attachment: the cycle's delete
        // sweep must not drop `parent#att:` children — they are never in
        // the listing, they live and die with their parent
        let dir = tempfile::tempdir().unwrap();
        let mdir = tempfile::tempdir().unwrap();
        for sub in ["cur", "new", "tmp"] {
            std::fs::create_dir_all(mdir.path().join(sub)).unwrap();
        }
        let msg = mdir.path().join("cur/1001:2,S");
        std::fs::write(&msg, eml_with_txt_attachment()).unwrap();

        let p = pipeline(dir.path()).await;
        let src = ragnarok_core::Source::new(
            "md",
            ragnarok_core::SourceConfig::Maildir {
                path: mdir.path().to_path_buf(),
                include_subfolders: false,
                poll_interval_secs: 300,
            },
        );
        let sid = src.id.clone();
        p.engine.meta.upsert_source(&src).await.unwrap();
        let cancel = tokio_util::sync::CancellationToken::new();

        let parent_path = "maildir://INBOX/1001.eml";
        let child_path = format!("{parent_path}#att:rechnung.txt");
        p.remote_cycle(&src, &cancel).await.unwrap();
        assert!(p
            .engine
            .meta
            .get_document_by_path(&sid, parent_path)
            .await
            .unwrap()
            .is_some());
        assert!(
            p.engine
                .meta
                .get_document_by_path(&sid, &child_path)
                .await
                .unwrap()
                .is_some(),
            "attachment child swept by remote_cycle"
        );

        // second cycle: unchanged mail skips ingest — child survives
        p.remote_cycle(&src, &cancel).await.unwrap();
        assert!(p
            .engine
            .meta
            .get_document_by_path(&sid, &child_path)
            .await
            .unwrap()
            .is_some());

        // message vanishes → parent is swept and the child cascades
        std::fs::remove_file(&msg).unwrap();
        p.remote_cycle(&src, &cancel).await.unwrap();
        assert!(p
            .engine
            .meta
            .get_document_by_path(&sid, parent_path)
            .await
            .unwrap()
            .is_none());
        assert!(p
            .engine
            .meta
            .get_document_by_path(&sid, &child_path)
            .await
            .unwrap()
            .is_none());
    }

    // --------------------------------------------------------------
    // R3.3 email quote dedup
    // --------------------------------------------------------------

    fn dedup_cfg(enabled: bool) -> ragnarok_core::EmailDedupConfig {
        ragnarok_core::EmailDedupConfig {
            enabled,
            min_quote_depth: 1,
            max_paragraph_chars: 0,
            ..Default::default()
        }
    }

    const DEDUP_PARENT: &[u8] = b"From: a@x\r\nSubject: project update\r\n\r\n\
        Parent alpha paragraph one with several words here.\r\n\r\n\
        Parent bravo paragraph two also has words.\r\n";
    const DEDUP_QUOTE_ONLY: &[u8] = b"From: b@x\r\nSubject: re: project update\r\n\r\n\
        > Parent alpha paragraph one with several words here.\r\n>\r\n\
        > Parent bravo paragraph two also has words.\r\n";
    const SHARED_NEW: &str = "a brand new paragraph both authors happened to write verbatim";
    const DEDUP_MIXED: &[u8] = b"From: b@x\r\nSubject: re: project update\r\n\r\n\
        Ack, thanks for the update.\r\n\r\n\
        > Parent alpha paragraph one with several words here.\r\n>\r\n\
        > Parent bravo paragraph two also has words.\r\n";

    async fn dense_points(p: &IngestPipeline) -> usize {
        p.engine.stats().await.unwrap().dense_points
    }

    async fn doc_rec(p: &IngestPipeline, src: &SourceId, path: &str) -> DocumentRecord {
        p.engine
            .meta
            .get_document_by_path(src, path)
            .await
            .unwrap()
            .unwrap()
    }

    /// Quote-only reply after its parent: every chunk is fully
    /// deduplicated → stored text but ZERO new vector points, plus
    /// dedup_refs rows for healing.
    #[tokio::test]
    async fn email_dedup_skips_registered_quote() {
        let dir = tempfile::tempdir().unwrap();
        let p = pipeline_cfg(dir.path(), &CrawlerConfig::default(), &dedup_cfg(true)).await;
        let src = SourceId::from("imap");
        assert_eq!(
            p.ingest_virtual(&src, "imap://INBOX/p1.eml", DEDUP_PARENT)
                .await
                .unwrap(),
            IngestOutcome::Indexed
        );
        let before = dense_points(&p).await;
        assert!(before > 0);

        assert_eq!(
            p.ingest_virtual(&src, "imap://INBOX/r1.eml", DEDUP_QUOTE_ONLY)
                .await
                .unwrap(),
            IngestOutcome::Indexed
        );
        // all reply chunks fully deduped → no new vector points
        assert_eq!(dense_points(&p).await, before);

        let rec = doc_rec(&p, &src, "imap://INBOX/r1.eml").await;
        assert!(rec.chunk_count > 0, "chunk text must stay stored");
        assert_eq!(
            rec.metadata.get("dedup.deduped").map(String::as_str),
            Some("2")
        );
        let refs = p
            .engine
            .meta
            .dedup_refs_for(&rec.id.to_string())
            .await
            .unwrap();
        assert_eq!(refs.len(), 2, "both quoted paragraphs registered as refs");

        // quoted content still answers via the OWNER's vectors
        let hits = p
            .engine
            .search(&ragnarok_core::SearchRequest::new("bravo paragraph"))
            .await
            .unwrap();
        assert!(!hits.is_empty());
    }

    /// Mixed reply: new text keeps its vectors, quoted paragraphs are
    /// masked out of the embedding input.
    #[tokio::test]
    async fn email_dedup_mixed_keeps_new_text() {
        let dir = tempfile::tempdir().unwrap();
        let p = pipeline_cfg(dir.path(), &CrawlerConfig::default(), &dedup_cfg(true)).await;
        let src = SourceId::from("imap");
        p.ingest_virtual(&src, "imap://INBOX/p1.eml", DEDUP_PARENT)
            .await
            .unwrap();
        let before = dense_points(&p).await;
        p.ingest_virtual(&src, "imap://INBOX/r2.eml", DEDUP_MIXED)
            .await
            .unwrap();
        let after = dense_points(&p).await;
        assert!(after > before, "new reply text must be embedded");
        let rec = doc_rec(&p, &src, "imap://INBOX/r2.eml").await;
        assert_eq!(
            rec.metadata.get("dedup.deduped").map(String::as_str),
            Some("2")
        );
    }

    /// #66: every dedup-eligible email doc carries the full policy
    /// fingerprint — enabled and disabled alike — and disabled docs
    /// drop the legacy scheme stamp.
    #[tokio::test]
    async fn email_dedup_stamps_policy_fingerprint() {
        let dir = tempfile::tempdir().unwrap();
        let cfg_on = dedup_cfg(true);
        let p = pipeline_cfg(dir.path(), &CrawlerConfig::default(), &cfg_on).await;
        let src = SourceId::from("imap");
        p.ingest_virtual(&src, "imap://INBOX/p1.eml", DEDUP_PARENT)
            .await
            .unwrap();
        let rec = doc_rec(&p, &src, "imap://INBOX/p1.eml").await;
        assert_eq!(
            rec.metadata.get("dedup.fp").map(String::as_str),
            Some(cfg_on.index_fingerprint().as_str())
        );
        assert_eq!(
            rec.metadata.get("dedup.scheme").map(String::as_str),
            Some("dedup_v1")
        );

        let dir2 = tempfile::tempdir().unwrap();
        let cfg_off = dedup_cfg(false);
        let p2 = pipeline_cfg(dir2.path(), &CrawlerConfig::default(), &cfg_off).await;
        let src2 = SourceId::from("imap2");
        p2.ingest_virtual(&src2, "imap://INBOX/p1.eml", DEDUP_PARENT)
            .await
            .unwrap();
        let rec2 = doc_rec(&p2, &src2, "imap://INBOX/p1.eml").await;
        assert_eq!(
            rec2.metadata.get("dedup.fp").map(String::as_str),
            Some(cfg_off.index_fingerprint().as_str())
        );
        assert!(
            !rec2.metadata.contains_key("dedup.scheme"),
            "disabled doc must not claim a dedup scheme stamp"
        );
        assert_ne!(cfg_on.index_fingerprint(), cfg_off.index_fingerprint());
    }

    /// `enabled = false` reproduces pre-R3 indexing exactly.
    #[tokio::test]
    async fn email_dedup_disabled_indexes_quotes() {
        let dir = tempfile::tempdir().unwrap();
        let p = pipeline_cfg(dir.path(), &CrawlerConfig::default(), &dedup_cfg(false)).await;
        let src = SourceId::from("imap");
        p.ingest_virtual(&src, "imap://INBOX/p1.eml", DEDUP_PARENT)
            .await
            .unwrap();
        let before = dense_points(&p).await;
        p.ingest_virtual(&src, "imap://INBOX/r1.eml", DEDUP_QUOTE_ONLY)
            .await
            .unwrap();
        assert!(dense_points(&p).await > before);
        // quoted text embedded verbatim → searchable (pre-R3 behavior)
        let hits = p
            .engine
            .search(&ragnarok_core::SearchRequest::new("alpha paragraph"))
            .await
            .unwrap();
        assert!(!hits.is_empty(), "disabled mode must embed quotes");
        let rec = doc_rec(&p, &src, "imap://INBOX/r1.eml").await;
        assert!(!rec.metadata.contains_key("dedup.deduped"));
    }

    /// Orphan rule: quoted text with no registered owner is embedded —
    /// completeness beats purity.
    #[tokio::test]
    async fn email_dedup_orphan_quote_is_indexed() {
        let dir = tempfile::tempdir().unwrap();
        let p = pipeline_cfg(dir.path(), &CrawlerConfig::default(), &dedup_cfg(true)).await;
        let src = SourceId::from("imap");
        let orphan = b"From: c@x\r\nSubject: fwd\r\n\r\n\
            > Quote nobody ever indexed alpha.\r\n>\r\n\
            > Orphaned second paragraph beta.\r\n";
        let before = dense_points(&p).await;
        p.ingest_virtual(&src, "imap://INBOX/o1.eml", orphan)
            .await
            .unwrap();
        assert!(dense_points(&p).await > before);
        let rec = doc_rec(&p, &src, "imap://INBOX/o1.eml").await;
        assert_eq!(
            rec.metadata.get("dedup.deduped").map(String::as_str),
            Some("0")
        );
    }

    /// Non-email docs are untouched even when their text looks quoted.
    #[tokio::test]
    async fn non_email_quote_lookalike_not_deduped() {
        let dir = tempfile::tempdir().unwrap();
        let p = pipeline_cfg(dir.path(), &CrawlerConfig::default(), &dedup_cfg(true)).await;
        let src = SourceId::from("fs");
        p.ingest_virtual(&src, "imap://INBOX/p1.eml", DEDUP_PARENT)
            .await
            .unwrap();
        let before = dense_points(&p).await;
        let f = dir.path().join("notes.txt");
        fs::write(
            &f,
            "> Parent alpha paragraph one with several words here.\n>\n> Parent bravo paragraph two also has words.\n",
        )
        .unwrap();
        p.ingest_path(&src, &f).await.unwrap();
        assert!(dense_points(&p).await > before);
        let rec = doc_rec(&p, &src, f.to_str().unwrap()).await;
        assert!(!rec.metadata.contains_key("dedup.deduped"));
    }

    /// Concurrent parent+reply ingest: whichever order the registry
    /// resolves, every unique paragraph ends up embedded at least
    /// once (order affects ownership, never completeness).
    #[tokio::test]
    async fn email_dedup_concurrent_ingest_completeness() {
        let dir = tempfile::tempdir().unwrap();
        let p = pipeline_cfg(dir.path(), &CrawlerConfig::default(), &dedup_cfg(true)).await;
        let src = SourceId::from("imap");
        let (a, b) = tokio::join!(
            p.ingest_virtual(&src, "imap://INBOX/p1.eml", DEDUP_PARENT),
            p.ingest_virtual(&src, "imap://INBOX/r1.eml", DEDUP_QUOTE_ONLY),
        );
        assert_eq!(a.unwrap(), IngestOutcome::Indexed);
        assert_eq!(b.unwrap(), IngestOutcome::Indexed);
        // quoted content must be searchable — embedded by whichever
        // doc won ownership
        let hits = p
            .engine
            .search(&ragnarok_core::SearchRequest::new("bravo paragraph"))
            .await
            .unwrap();
        assert!(
            !hits.is_empty(),
            "quoted content lost — completeness violated"
        );
    }
    /// Two emails that share identical *new* (unquoted) content must
    /// both embed it — dedup only ever skips quoted repeats, never
    /// first-seen paragraphs.
    #[tokio::test]
    async fn dedup_shared_new_paragraph_both_embed() {
        let dir = tempfile::tempdir().unwrap();
        let p = pipeline_cfg(dir.path(), &CrawlerConfig::default(), &dedup_cfg(true)).await;
        let src = SourceId::from("imap");
        let e1 = format!(
            "From: a@x\r\nSubject: one\r\n\r\n{}\r\n\r\nReply one line here.",
            SHARED_NEW
        );
        let e2 = format!(
            "From: b@x\r\nSubject: two\r\n\r\n{}\r\n\r\nReply two line here.",
            SHARED_NEW
        );
        assert_eq!(
            p.ingest_virtual(&src, "imap://INBOX/a.eml", e1.as_bytes())
                .await
                .unwrap(),
            IngestOutcome::Indexed
        );
        let points1 = dense_points(&p).await;
        assert_eq!(
            p.ingest_virtual(&src, "imap://INBOX/b.eml", e2.as_bytes())
                .await
                .unwrap(),
            IngestOutcome::Indexed
        );
        // shared new paragraph is first-seen for e2 → fully embedded
        assert!(dense_points(&p).await > points1);
        let rec = doc_rec(&p, &src, "imap://INBOX/b.eml").await;
        assert_eq!(
            rec.metadata.get("dedup.deduped").map(String::as_str),
            Some("0")
        );
    }
    /// R3.4 end-to-end: delete the dedup owner → the quote-only
    /// carrier is queued; a FORCED re-ingest (unchanged bytes, changed
    /// index) steals the dead ownership via the orphan rule and
    /// re-embeds the content — searchable again, refs repaired.
    #[tokio::test]
    async fn email_dedup_owner_delete_heals_on_reingest() {
        let dir = tempfile::tempdir().unwrap();
        let p = pipeline_cfg(dir.path(), &CrawlerConfig::default(), &dedup_cfg(true)).await;
        let src = SourceId::from("imap");
        p.ingest_virtual(&src, "imap://INBOX/p1.eml", DEDUP_PARENT)
            .await
            .unwrap();
        p.ingest_virtual(&src, "imap://INBOX/r1.eml", DEDUP_QUOTE_ONLY)
            .await
            .unwrap();
        let reply_id = ragnarok_core::document_id(&src, "imap://INBOX/r1.eml");
        let parent_id = ragnarok_core::document_id(&src, "imap://INBOX/p1.eml");
        // reply contributed zero points — content lives only in parent

        // delete the owner: propagation enqueues the carrier, keeps
        // the registry row (dead owner), keeps the carrier's ref
        assert!(p.engine.delete_document(parent_id).await.unwrap());
        let pending = p.engine.meta.dedup_queue_pending(10).await.unwrap();
        assert_eq!(pending, vec![reply_id.to_string()]);
        let points_after_delete = dense_points(&p).await;
        // content is now unfindable — the hole healing must close
        let hits = p
            .engine
            .search(&ragnarok_core::SearchRequest::new("bravo paragraph"))
            .await
            .unwrap();
        assert!(hits.is_empty(), "owner deleted — content must be gone");

        // non-forced re-ingest is a no-op (unchanged hash) — proving
        // the forced path is what heals
        let out = p
            .ingest_virtual(&src, "imap://INBOX/r1.eml", DEDUP_QUOTE_ONLY)
            .await
            .unwrap();
        assert_eq!(
            out,
            IngestOutcome::Skipped,
            "non-forced must skip, got {out:?}"
        );
        assert_eq!(dense_points(&p).await, points_after_delete);

        // forced re-ingest: claim steals the dead owner, quoted
        // paragraphs embed, refs repair themselves
        assert_eq!(
            p.ingest_virtual_reindex(&src, "imap://INBOX/r1.eml", DEDUP_QUOTE_ONLY)
                .await
                .unwrap(),
            IngestOutcome::Indexed
        );
        assert!(dense_points(&p).await > points_after_delete);
        let hits = p
            .engine
            .search(&ragnarok_core::SearchRequest::new("bravo paragraph"))
            .await
            .unwrap();
        assert!(!hits.is_empty(), "healed content must be searchable");
        // ownership transferred to the carrier; its skip-refs are gone
        let refs = p
            .engine
            .meta
            .dedup_refs_for(&reply_id.to_string())
            .await
            .unwrap();
        assert!(refs.is_empty(), "carrier now owns — refs repaired");
        p.engine
            .meta
            .dedup_queue_ack(&reply_id.to_string())
            .await
            .unwrap();
    }

    /// R3.4/#64 end-to-end: MODIFYING the owner so it no longer
    /// contains the quoted paragraphs releases ownership, enqueues the
    /// live carrier, and the carrier's forced re-ingest re-embeds the
    /// content — the modification path heals like deletion.
    #[tokio::test]
    async fn email_dedup_owner_modify_heals_on_reingest() {
        let dir = tempfile::tempdir().unwrap();
        let p = pipeline_cfg(dir.path(), &CrawlerConfig::default(), &dedup_cfg(true)).await;
        let src = SourceId::from("imap");
        p.ingest_virtual(&src, "imap://INBOX/p1.eml", DEDUP_PARENT)
            .await
            .unwrap();
        p.ingest_virtual(&src, "imap://INBOX/r1.eml", DEDUP_QUOTE_ONLY)
            .await
            .unwrap();
        let reply_id = ragnarok_core::document_id(&src, "imap://INBOX/r1.eml");
        // reply contributed zero points — quoted content lives in parent
        let hits = p
            .engine
            .search(&ragnarok_core::SearchRequest::new("bravo paragraph"))
            .await
            .unwrap();
        assert!(!hits.is_empty());

        // edit the owner: the quoted paragraphs are gone from its new
        // content (changed hash → normal reindex, not forced)
        let edited = b"From: a@x\r\nSubject: project update\r\n\r\n\
            Completely rewritten parent body with fresh unique wording.\r\n";
        assert_eq!(
            p.ingest_virtual(&src, "imap://INBOX/p1.eml", edited)
                .await
                .unwrap(),
            IngestOutcome::Indexed
        );
        // propagation: carrier queued, ownership row released, ref dangling
        let pending = p.engine.meta.dedup_queue_pending(10).await.unwrap();
        assert_eq!(pending, vec![reply_id.to_string()]);
        let audit = p.engine.meta.dedup_audit().await.unwrap();
        assert!(audit.dangling_refs >= 1, "carrier ref must be dangling");

        // old quoted content is unfindable until the carrier re-embeds:
        // the reply has no vectors and the edited parent no longer has
        // the quoted text (dense may still surface the edited parent)
        let hits = p
            .engine
            .search(&ragnarok_core::SearchRequest::new("bravo paragraph"))
            .await
            .unwrap();
        assert!(
            hits.iter().all(|h| h.document_id != reply_id),
            "carrier must not be searchable before re-embedding"
        );

        // forced carrier re-ingest claims the orphaned hashes
        assert_eq!(
            p.ingest_virtual_reindex(&src, "imap://INBOX/r1.eml", DEDUP_QUOTE_ONLY)
                .await
                .unwrap(),
            IngestOutcome::Indexed
        );
        let hits = p
            .engine
            .search(&ragnarok_core::SearchRequest::new("bravo paragraph"))
            .await
            .unwrap();
        assert!(
            hits.iter().any(|h| h.document_id == reply_id),
            "healed carrier must surface for its content"
        );
        let audit = p.engine.meta.dedup_audit().await.unwrap();
        assert_eq!(audit.dangling_refs, 0, "carrier re-claimed the hashes");
        p.engine
            .meta
            .dedup_queue_ack(&reply_id.to_string())
            .await
            .unwrap();
    }

    /// R3.4 invariant: owner deletion racing a carrier's forced
    /// re-ingest never double-embeds — end state is always exactly
    /// one live owner and searchable content.
    #[tokio::test]
    async fn email_dedup_delete_ingest_race_stays_consistent() {
        let dir = tempfile::tempdir().unwrap();
        let p = pipeline_cfg(dir.path(), &CrawlerConfig::default(), &dedup_cfg(true)).await;
        let src = SourceId::from("imap");
        p.ingest_virtual(&src, "imap://INBOX/p1.eml", DEDUP_PARENT)
            .await
            .unwrap();
        p.ingest_virtual(&src, "imap://INBOX/r1.eml", DEDUP_QUOTE_ONLY)
            .await
            .unwrap();
        let reply_id = ragnarok_core::document_id(&src, "imap://INBOX/r1.eml");
        let parent_id = ragnarok_core::document_id(&src, "imap://INBOX/p1.eml");

        // race: delete owner vs forced carrier re-ingest
        let (del, ing) = tokio::join!(
            p.engine.delete_document(parent_id),
            p.ingest_virtual_reindex(&src, "imap://INBOX/r1.eml", DEDUP_QUOTE_ONLY),
        );
        del.unwrap();
        ing.unwrap();

        // whatever order they landed, drain any queued carrier work
        // and reach the fixed point: content searchable, one owner
        for _ in 0..3 {
            let pending = p.engine.meta.dedup_queue_pending(10).await.unwrap();
            if pending.is_empty() {
                break;
            }
            p.ingest_virtual_reindex(&src, "imap://INBOX/r1.eml", DEDUP_QUOTE_ONLY)
                .await
                .unwrap();
            for id in pending {
                p.engine.meta.dedup_queue_ack(&id).await.unwrap();
            }
        }
        let hits = p
            .engine
            .search(&ragnarok_core::SearchRequest::new("bravo paragraph"))
            .await
            .unwrap();
        assert!(!hits.is_empty(), "content must survive the race");
        // exactly one live owner for every formerly-quoted hash
        let audit = p.engine.meta.dedup_audit().await.unwrap();
        assert_eq!(audit.owners_missing, 0, "no dead owners may remain");
        let _ = reply_id;
    }

    // --------------------------------------------------------------
    // R3.5 inline-reply bounded context excerpts
    // --------------------------------------------------------------

    /// German parent + inline-style reply: own answer sits BETWEEN two
    /// quoted blocks → the answer chunk must carry a `» `-delimited
    /// excerpt of its antecedent in BOTH stored text and embed input.
    const DE_PARENT: &str = "From: a@x\r\nSubject: Projekt-Update\r\n\r\n\
        Das Alpha-Szenario beschreibt den ersten Schritt des Plans.\r\n\r\n\
        Der Beta-Abschnitt enthält die Details zur Umsetzung.\r\n";
    const DE_INLINE_REPLY: &str = "From: b@x\r\nSubject: Re: Projekt-Update\r\n\r\n\
        > Das Alpha-Szenario beschreibt den ersten Schritt des Plans.\r\n\r\n\
        Ja, genau so — das bestätigt den Zeitplan.\r\n\r\n\
        > Der Beta-Abschnitt enthält die Details zur Umsetzung.\r\n";
    const DE_TOPPOST_REPLY: &str = "From: c@x\r\nSubject: Re: Projekt-Update\r\n\r\n\
        Alles klar, danke für die Rückmeldung.\r\n\r\n\
        > Das Alpha-Szenario beschreibt den ersten Schritt des Plans.\r\n";

    #[tokio::test]
    async fn email_inline_reply_gets_bounded_context_excerpt() {
        let dir = tempfile::tempdir().unwrap();
        let p = pipeline_cfg(dir.path(), &CrawlerConfig::default(), &dedup_cfg(true)).await;
        let src = SourceId::from("imap");
        p.ingest_virtual(&src, "imap://INBOX/de-p1.eml", DE_PARENT.as_bytes())
            .await
            .unwrap();
        p.ingest_virtual(&src, "imap://INBOX/de-r1.eml", DE_INLINE_REPLY.as_bytes())
            .await
            .unwrap();
        p.ingest_virtual(&src, "imap://INBOX/de-r2.eml", DE_TOPPOST_REPLY.as_bytes())
            .await
            .unwrap();

        // inline reply: metadata counters + chunk inspection
        let rec = doc_rec(&p, &src, "imap://INBOX/de-r1.eml").await;
        assert_eq!(
            rec.metadata
                .get("dedup.inline_segments")
                .map(String::as_str),
            Some("1")
        );
        assert!(
            rec.metadata
                .get("dedup.inline_bytes")
                .and_then(|v| v.parse::<usize>().ok())
                .unwrap_or(0)
                > 0
        );
        let chunks = p.engine.meta.chunks_for_document(rec.id).await.unwrap();
        let answer = chunks
            .iter()
            .find(|c| c.text.contains("Ja, genau so"))
            .expect("answer chunk must exist");
        // stored (display) text: delimited excerpt precedes the reply
        let ctx = answer.text.find("» Das Alpha-Szenario").unwrap();
        let reply = answer.text.find("Ja, genau so").unwrap();
        assert!(ctx < reply);
        assert!(answer.text[ctx..reply].contains("\n\n"));
        // embed input carries the same context — `embed_text` is
        // transient (not persisted), so the embed-side assertion lives
        // in `inline::tests::chunk_embed_input_carries_excerpt_not_deduped_quote`
        // which runs the identical dedup→attach→chunk transform.

        // top-post reply: new text precedes the first quote → no excerpt
        let rec2 = doc_rec(&p, &src, "imap://INBOX/de-r2.eml").await;
        assert_eq!(
            rec2.metadata
                .get("dedup.inline_segments")
                .map(String::as_str),
            Some("0")
        );
    }

    /// R3.5 retrieval demonstration: a query on the ANTECEDENT's terms
    /// surfaces the inline reply only when context excerpts are
    /// attached — the masked quote contributes nothing to any channel.
    #[tokio::test]
    async fn email_inline_context_surfaces_reply_for_antecedent_query() {
        async fn ingest(dir: &std::path::Path, inline: bool) -> std::sync::Arc<IngestPipeline> {
            let mut cfg = dedup_cfg(true);
            cfg.inline_context = inline;
            let p = pipeline_cfg(dir, &CrawlerConfig::default(), &cfg).await;
            let src = SourceId::from("imap");
            p.ingest_virtual(&src, "imap://INBOX/de-p1.eml", DE_PARENT.as_bytes())
                .await
                .unwrap();
            p.ingest_virtual(&src, "imap://INBOX/de-r1.eml", DE_INLINE_REPLY.as_bytes())
                .await
                .unwrap();
            p
        }
        let reply_id =
            ragnarok_core::document_id(&SourceId::from("imap"), "imap://INBOX/de-r1.eml");

        let dir_on = tempfile::tempdir().unwrap();
        let p_on = ingest(dir_on.path(), true).await;
        let dir_off = tempfile::tempdir().unwrap();
        let p_off = ingest(dir_off.path(), false).await;

        let hits_on = p_on
            .engine
            .search(&ragnarok_core::SearchRequest::new("Alpha-Szenario"))
            .await
            .unwrap();
        let hits_off = p_off
            .engine
            .search(&ragnarok_core::SearchRequest::new("Alpha-Szenario"))
            .await
            .unwrap();
        let score_of = |hits: &[ragnarok_core::SearchHit]| {
            hits.iter()
                .find(|h| h.document_id == reply_id)
                .map(|h| h.score)
        };
        let (on, off) = (score_of(&hits_on), score_of(&hits_off));
        // retrieval isn't boolean — the masked reply can still surface
        // on dense-vector noise. The demonstration: context lifts the
        // reply's antecedent-query score decisively.
        assert!(
            on.unwrap_or(0.0) > off.unwrap_or(0.0) * 2.0,
            "context must decisively improve the antecedent-query score: \
             on={on:?} off={off:?} hits_on={hits_on:?} hits_off={hits_off:?}"
        );
        // and the surfaced hit shows the delimited context to the user
        let hit = hits_on.iter().find(|h| h.document_id == reply_id).unwrap();
        assert!(hit.text.contains("» Das Alpha-Szenario"));
    }
}

#[cfg(test)]
mod mbox_tests {
    use super::tests::pipeline;
    use ragnarok_core::SourceId;

    /// Build a minimal mbox: `n` messages, each with a unique
    /// Message-ID/Subject/body term for search assertions.
    fn mbox_bytes(subjects: &[&str]) -> Vec<u8> {
        let mut out = String::new();
        for (i, s) in subjects.iter().enumerate() {
            out.push_str(&format!(
                "From someone{i}@example.com Sat Jan  1 00:00:0{i} 2022\n\
                 Message-ID: <mbox-{i}@test>\n\
                 From: Sender {i} <s{i}@x>\n\
                 To: all@x\n\
                 Subject: {s}\n\
                 Date: Sat, 1 Jan 2022 00:00:0{i} +0000\n\
                 \n\
                 bodyterm{i} unique content for message {i}\n"
            ));
        }
        out.into_bytes()
    }

    async fn doc_paths(p: &super::IngestPipeline, src: &SourceId) -> Vec<String> {
        let mut v: Vec<String> = p
            .engine
            .meta
            .list_documents(Some(src))
            .await
            .unwrap()
            .into_iter()
            .map(|d| d.path)
            .collect();
        v.sort();
        v
    }

    #[tokio::test]
    async fn mbox_splits_into_message_children() {
        let dir = tempfile::tempdir().unwrap();
        let p = pipeline(dir.path()).await;
        let src = SourceId::from("s1");
        let out = p
            .ingest_virtual(
                &src,
                "/mail/archive.mbox",
                &mbox_bytes(&["Alpha Topic", "Beta Topic"]),
            )
            .await
            .unwrap();
        assert_eq!(out, super::IngestOutcome::Indexed);

        let paths = doc_paths(&p, &src).await;
        assert_eq!(
            paths,
            vec![
                "/mail/archive.mbox".to_string(),
                "/mail/archive.mbox#msg:1".to_string(),
                "/mail/archive.mbox#msg:2".to_string(),
            ],
            "{paths:?}"
        );

        // each message is independently searchable with its own content
        for term in ["bodyterm0", "bodyterm1"] {
            let hits = p
                .engine
                .search(&ragnarok_core::SearchRequest::new(term))
                .await
                .unwrap();
            assert!(
                hits.iter().any(|h| h.path.contains("#msg:")),
                "{term} should hit an mbox message child: {hits:?}"
            );
        }
        // threading headers survive per-message (R3.1 extraction)
        let m1 = p
            .engine
            .meta
            .get_document_by_path(&src, "/mail/archive.mbox#msg:1")
            .await
            .unwrap()
            .unwrap();
        assert_eq!(m1.metadata["message_id"], "mbox-0@test");
        assert_eq!(m1.metadata["msg_idx"], "1");
        assert_eq!(m1.metadata["container"], "Mbox");
        // the container doc carries the manifest
        let mbox = p
            .engine
            .meta
            .get_document_by_path(&src, "/mail/archive.mbox")
            .await
            .unwrap()
            .unwrap();
        assert_eq!(mbox.metadata["mbox_messages"], "2");
        assert_eq!(mbox.metadata["container"], "mbox");
    }

    #[tokio::test]
    async fn mbox_rescan_and_shrink_sweep() {
        let dir = tempfile::tempdir().unwrap();
        let p = pipeline(dir.path()).await;
        let src = SourceId::from("s1");
        p.ingest_virtual(&src, "/mail/a.mbox", &mbox_bytes(&["one", "two", "three"]))
            .await
            .unwrap();
        assert_eq!(doc_paths(&p, &src).await.len(), 4);
        // identical re-ingest: children hash-skip, doc count stable
        p.ingest_virtual(&src, "/mail/a.mbox", &mbox_bytes(&["one", "two", "three"]))
            .await
            .unwrap();
        assert_eq!(doc_paths(&p, &src).await.len(), 4);
        // shrink to 1 message: stale #msg:2/#msg:3 are swept
        p.ingest_virtual(&src, "/mail/a.mbox", &mbox_bytes(&["only"]))
            .await
            .unwrap();
        let paths = doc_paths(&p, &src).await;
        assert_eq!(
            paths,
            vec!["/mail/a.mbox".to_string(), "/mail/a.mbox#msg:1".to_string(),],
            "{paths:?}"
        );
    }

    #[tokio::test]
    async fn mbox_delete_parent_cascades() {
        let dir = tempfile::tempdir().unwrap();
        let p = pipeline(dir.path()).await;
        let src = SourceId::from("s1");
        p.ingest_virtual(&src, "/mail/a.mbox", &mbox_bytes(&["x", "y"]))
            .await
            .unwrap();
        let mbox = p
            .engine
            .meta
            .get_document_by_path(&src, "/mail/a.mbox")
            .await
            .unwrap()
            .unwrap();
        p.engine.delete_document(mbox.id).await.unwrap();
        assert!(doc_paths(&p, &src).await.is_empty());
    }

    #[tokio::test]
    async fn mbox_without_from_lines_falls_back_to_single_doc() {
        let dir = tempfile::tempdir().unwrap();
        let p = pipeline(dir.path()).await;
        let src = SourceId::from("s1");
        // a plain .eml renamed .mbox — no `From ` envelope lines
        let eml = b"From: a@x\nSubject: lone\n\nsingle body content\n";
        let out = p
            .ingest_virtual(&src, "/mail/notmbox.mbox", eml)
            .await
            .unwrap();
        assert_eq!(out, super::IngestOutcome::Indexed);
        let paths = doc_paths(&p, &src).await;
        assert_eq!(paths, vec!["/mail/notmbox.mbox".to_string()], "{paths:?}");
    }

    #[tokio::test]
    async fn mbox_message_with_attachment_grandchild() {
        let dir = tempfile::tempdir().unwrap();
        let p = pipeline(dir.path()).await;
        let src = SourceId::from("s1");
        // message 2 carries a text attachment → `#msg:2#att:` grandchild
        let mbox = "From someone0@example.com Sat Jan  1 00:00:00 2022\n\
             Message-ID: <m0@test>\nFrom: A <a@x>\nSubject: plain\n\nbodyterm0\n\
             From someone1@example.com Sat Jan  1 00:00:01 2022\n\
             Message-ID: <m1@test>\nFrom: B <b@x>\nSubject: withatt\n\
             MIME-Version: 1.0\nContent-Type: multipart/mixed; boundary=\"ZZ\"\n\n\
             --ZZ\nContent-Type: text/plain\n\nsee attached\n\
             --ZZ\nContent-Type: text/plain; name=\"notes.txt\"\n\
             Content-Disposition: attachment; filename=\"notes.txt\"\n\
             Content-Transfer-Encoding: base64\n\nZmlsZSBjb250ZW50\n--ZZ--\n"
            .as_bytes()
            .to_vec();
        p.ingest_virtual(&src, "/mail/a.mbox", &mbox).await.unwrap();
        let paths = doc_paths(&p, &src).await;
        assert!(
            paths.iter().any(|p| p.contains("#msg:2#att:notes.txt")),
            "{paths:?}"
        );
        assert!(paths.iter().any(|p| p.ends_with("#msg:2")), "{paths:?}");
    }
}
