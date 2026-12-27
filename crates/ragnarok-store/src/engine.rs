use crate::bm25;
use crate::staleness::{StalenessProbe, StalenessReport};
use crate::vector::{
    reciprocal_rank_fusion_weighted, Bm25Query, ChunkVector, ScoredPoint, VectorEngine,
};
use crate::MetadataStore;
use qdrant_client::qdrant::Filter;
use ragnarok_core::config::{
    Bm25Flavor, EmailDedupConfig, MultivecConfig, QdrantConfig, RetrievalConfig, MULTIVEC_FP_KEY,
};
use ragnarok_core::scope::Permitted;
use ragnarok_core::{
    Chunk, ChunkId, DocumentId, DocumentRecord, EmbeddingOutput, Result, SearchHit, SearchRequest,
};
use ragnarok_inference::Embedder;
use serde::Serialize;
use std::path::Path;
use std::sync::Arc;

/// Aggregate index statistics for telemetry.
#[derive(Debug, Clone, Serialize)]
pub struct EngineStats {
    pub documents: u64,
    pub chunks: u64,
    pub dense_points: usize,
}

/// The hybrid retrieval engine: embeds the query, retrieves candidates from
/// the dense and lexical collections, fuses via RRF, rescores with ColBERT
/// MaxSim and enriches hits with stored offsets.
///
/// ```text
/// Query ──> dense (+ sparse/colbert when channels return)
///      ──> Qdrant-style hybrid retrieval (top-K per representation)
///      ──> Reciprocal Rank Fusion
///      ──> ColBERT MaxSim rescoring
///      ──> ranked SearchHits
/// ```
pub struct SearchEngine {
    pub vectors: VectorEngine,
    pub meta: Arc<MetadataStore>,
    embedder: Arc<dyn Embedder>,
    /// Cross-encoder rerank stage — absent on hashing builds unless one
    /// is attached explicitly (`with_reranker`).
    reranker: Option<Arc<dyn ragnarok_inference::Reranker>>,
    /// Retrieval-channel configuration (`[retrieval]`, R1.4): fusion
    /// mode, RRF constant, per-channel weights and the candidate
    /// overfetch factor. Request fields override per query.
    retrieval: RetrievalConfig,
    /// `[multivec]` settings (R2.4/R2.5): storage flag plus the
    /// rescore window (`rescore_factor`/`rescore_min`) and default
    /// blend `weight` — a request's `colbert_weight` overrides it.
    multivec: MultivecConfig,
    /// `[email_dedup] enabled` — feeds the R4.1 staleness probe.
    dedup_enabled: bool,
    /// Full `[email_dedup]` index-policy fingerprint (#66) — the live
    /// policy compared against per-doc `metadata["dedup.fp"]`.
    dedup_fp: String,
    /// R2.6: last multivec index-policy fingerprint verified/written
    /// to `runtime_settings` — `None` until the first indexed document
    /// checks it, so each boot costs at most one settings read.
    multivec_fp: std::sync::Mutex<Option<String>>,
}

/// Minimum fused candidates forwarded to the rescore/rerank window —
/// the overfetch floor regardless of `prefetch_factor`.
const RESCORE_MIN: usize = 32;

/// `runtime_settings` key holding the serialized [`Bm25RefreshState`]
/// checkpoint of the last/ongoing R1.7 BM25 IDF refresh.
pub const BM25_REFRESH_KEY: &str = "bm25_refresh";

/// Persisted checkpoint of a BM25 IDF refresh run (R1.7). Stored as
/// JSON under [`BM25_REFRESH_KEY`] in `runtime_settings` so an
/// interrupted refresh resumes from `last_chunk_id` on the next boot.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct Bm25RefreshState {
    /// `running` | `done` | `cancelled` | `error`.
    pub status: String,
    /// Keyset cursor — last chunk id (uuid string) fully processed.
    pub last_chunk_id: String,
    /// RFC 3339 start timestamp.
    pub started_at: String,
    /// RFC 3339 completion timestamp (`done`/`cancelled`/`error`).
    pub completed_at: Option<String>,
    pub chunks_processed: u64,
    /// Corpus chunk count snapshot taken at refresh start.
    pub total_chunks: u64,
    pub duration_ms: u64,
    /// `bm25_corpus.chunk_count` observed when the run finished —
    /// drift vs `total_chunks` means ingestion ran concurrently.
    pub corpus_chunks_at_completion: u64,
    pub error: Option<String>,
}

/// Outcome of one [`SearchEngine::bm25_refresh`] invocation.
#[derive(Debug, Clone)]
pub struct Bm25RefreshOutcome {
    /// `false` when the active BM25 flavor is `fulltext` — there are no
    /// app-side sparse vectors to rewrite.
    pub applicable: bool,
    /// `true` when the run resumed a previous `running` checkpoint
    /// instead of starting from the corpus head.
    pub resumed: bool,
    pub chunks_processed: u64,
    pub total_chunks: u64,
    pub duration_ms: u64,
}

/// Per-query channel parameters resolved from request overrides +
/// `[retrieval]` config (R1.4).
struct ChannelParams {
    dense_k: usize,
    fts_k: usize,
    dense_w: f32,
    bm25_w: f32,
    rrf_k: f32,
}

impl SearchEngine {
    pub fn new(
        vectors: VectorEngine,
        meta: Arc<MetadataStore>,
        embedder: Arc<dyn Embedder>,
    ) -> Self {
        SearchEngine {
            vectors,
            meta,
            embedder,
            reranker: None,
            retrieval: RetrievalConfig::default(),
            multivec: MultivecConfig::default(),
            dedup_enabled: false,
            dedup_fp: EmailDedupConfig {
                enabled: false,
                ..Default::default()
            }
            .index_fingerprint(),
            multivec_fp: std::sync::Mutex::new(None),
        }
    }

    /// Embedding backend name — stamped on each indexed document as
    /// `metadata["embedder"]`; the global reindexer's `only_stale` mode
    /// compares it against the live backend.
    pub fn embedder_name(&self) -> &'static str {
        self.embedder.name()
    }

    /// Dense dimensionality of the active embedder — surfaced by
    /// `/inference` so the UI can show the model's vector size.
    pub fn dense_dim(&self) -> usize {
        self.embedder.dense_dim()
    }

    /// R4.1: the live [`StalenessProbe`] — everything the unified
    /// staleness classification compares document stamps against.
    pub async fn staleness_probe(&self) -> Result<StalenessProbe> {
        let flavor = match self.retrieval.bm25.flavor {
            Bm25Flavor::Sparse => "sparse",
            Bm25Flavor::Fulltext => "fulltext",
        };
        let bm25_flavor_active = self
            .meta
            .get_setting("bm25_flavor_active")
            .await
            .ok()
            .flatten();
        let mv = self.multivec.clone();
        Ok(StalenessProbe {
            embedder: self.embedder.name().to_owned(),
            multivec_fp: self.multivec.index_fingerprint(),
            multivec_enabled_for: Arc::new(move |dt| mv.enabled_for(dt)),
            bm25_flavor: flavor.to_owned(),
            bm25_flavor_active,
            dedup: Some(crate::staleness::DedupProbe {
                enabled: self.dedup_enabled,
                scheme: ragnarok_core::config::EMAIL_DEDUP_SCHEME.to_owned(),
                fingerprint: self.dedup_fp.clone(),
            }),
        })
    }

    /// Set the live `[email_dedup]` policy used by the staleness probe
    /// (#66). Call before sharing the engine; `open` only receives the
    /// enabled flag and fills the fingerprint from defaults.
    pub fn set_dedup_policy(&mut self, cfg: &EmailDedupConfig) {
        self.dedup_enabled = cfg.enabled;
        self.dedup_fp = cfg.index_fingerprint();
    }

    /// R4.1: corpus-wide staleness report — shared by the admin
    /// endpoint, `only_stale` reindex and boot warnings.
    pub async fn staleness_report(&self) -> Result<StalenessReport> {
        let probe = self.staleness_probe().await?;
        self.meta.staleness_report(&probe).await
    }

    /// The resolved retrieval-channel configuration (`[retrieval]`,
    /// R1.4) — read-only; request fields may still override per query.
    pub fn retrieval_config(&self) -> &RetrievalConfig {
        &self.retrieval
    }

    /// Attach a cross-encoder reranker (post-RRF stage). Call at
    /// bootstrap while the engine is uniquely owned (`Arc::get_mut`).
    pub fn set_reranker(&mut self, r: Arc<dyn ragnarok_inference::Reranker>) {
        self.reranker = Some(r);
    }

    /// Whether the rerank stage is active for a request.
    fn rerank_top(&self, req: &SearchRequest) -> usize {
        if self.reranker.is_some() {
            req.rerank_top
        } else {
            0
        }
    }

    /// Open an engine: `data_dir` for local state, `meta` for the
    /// the metadata backend (postgres), `qdrant`
    /// for the vector server (S5).
    #[allow(clippy::too_many_arguments)]
    pub async fn open(
        data_dir: &Path,
        meta: Arc<MetadataStore>,
        embedder: Arc<dyn Embedder>,
        dense_dim: usize,
        qdrant: &QdrantConfig,
        retrieval: RetrievalConfig,
        multivec: MultivecConfig,
        dedup_enabled: bool,
    ) -> Result<Arc<Self>> {
        std::fs::create_dir_all(data_dir)?;
        // the store's dense dimension is model-bound — refuse to open a
        // store built for a different model dim instead of corrupting it
        match meta.get_setting("vector_dim").await {
            Ok(Some(stored)) if stored != dense_dim.to_string() => {
                return Err(ragnarok_core::Error::Internal(format!(
                    "embedding dimension changed: index was built with {stored}d \
                     vectors but the active model produces {dense_dim}d — switch \
                     the model back, or stop the daemon and run \
                     `ragnarok reset-index-locks --yes` (clears the vector_dim \
                     lock and drops the qdrant collection), then start and reindex"
                )));
            }
            Ok(None) => {
                let _ = meta.set_setting("vector_dim", &dense_dim.to_string()).await;
            }
            _ => {}
        }
        // The BM25 flavor is recorded once and locked: points carry only
        // one lexical representation (sparse vector XOR payload text),
        // so switching flavors on an existing index would silently drop
        // the channel — refuse with a reindex instruction instead, same
        // contract as `vector_dim` above.
        let flavor_name = match retrieval.bm25.flavor {
            Bm25Flavor::Sparse => "sparse",
            Bm25Flavor::Fulltext => "fulltext",
        };
        match meta.get_setting("bm25_flavor_active").await {
            Ok(Some(stored)) if stored != flavor_name => {
                return Err(ragnarok_core::Error::Internal(format!(
                    "bm25 flavor changed: index was built with \"{stored}\" but the \
                     active config selects \"{flavor_name}\" — switch the flavor \
                     back, or stop the daemon and run \
                     `ragnarok reset-index-locks --yes` (clears the \
                     bm25_flavor_active lock and drops the qdrant collection), \
                     then start and reindex all documents"
                )));
            }
            Ok(None) => {
                let _ = meta.set_setting("bm25_flavor_active", flavor_name).await;
            }
            _ => {}
        }
        let vectors = VectorEngine::open_with_token_dim(
            &qdrant.resolved_url(),
            &qdrant.resolved_collection(),
            dense_dim,
            embedder.token_dim(),
            &retrieval.bm25,
            &multivec,
        )
        .await?;
        // BM25 corpus stats must agree with the chunks table before any
        // vector is computed — one-time backfill on pre-R1.2 databases,
        // no-op otherwise. Maintained under both flavors (R1.3): the
        // sparse channel needs them for doc vectors, and keeping them
        // warm makes a flavor switch + reindex honest.
        meta.bm25_ensure_stats().await?;
        let mut engine = Self::new(vectors, meta, embedder);
        engine.retrieval = retrieval;
        engine.multivec = multivec;
        engine.dedup_enabled = dedup_enabled;
        engine.dedup_fp = EmailDedupConfig {
            enabled: dedup_enabled,
            ..Default::default()
        }
        .index_fingerprint();
        Ok(Arc::new(engine))
    }

    /// Build the lexical-channel query input for the configured flavor:
    /// app-side sparse weights for `sparse`, raw text for `fulltext`
    /// (R1.3 — qdrant tokenizes/stems/scores it server-side).
    fn bm25_query(&self, query: &str) -> Bm25Query {
        match self.retrieval.bm25.flavor {
            Bm25Flavor::Sparse => Bm25Query::Sparse(bm25::query_vector(query)),
            Bm25Flavor::Fulltext => Bm25Query::Text(query.to_string()),
        }
    }

    /// Rewrite every stored `bm25` sparse vector against a fresh corpus
    /// statistics snapshot (R1.7). Index-time IDF is baked into the
    /// vectors at ingest; as the corpus grows those weights drift.
    /// This walks `chunks` by keyset pagination, re-tokenizes each
    /// chunk, recomputes `doc_vector` with the *current* `bm25_terms`/
    /// `bm25_corpus` stats, and patches only the `bm25` named vector on
    /// each point — dense vectors are untouched and no inference runs.
    ///
    /// Checkpointing: progress is persisted to `runtime_settings` under
    /// [`BM25_REFRESH_KEY`] after every batch, so an interrupted run
    /// resumes from `last_chunk_id` (predecessors left `running` or
    /// `cancelled` resume; `done`/`error` start over). `cancel` flips
    /// the checkpoint to `cancelled` and returns
    /// `Ok` — cancellation is a normal outcome, not an error.
    ///
    /// `batch_size` is the page size (chunks per stats→vector→write
    /// cycle); `progress(done, total)` fires after each batch.
    /// No-op (`applicable: false`) for the `fulltext` flavor, whose
    /// scores live inside qdrant's text index.
    pub async fn bm25_refresh(
        &self,
        batch_size: usize,
        cancel: &tokio_util::sync::CancellationToken,
        progress: &(dyn Fn(u64, u64) + Send + Sync),
    ) -> Result<Bm25RefreshOutcome> {
        let started = std::time::Instant::now();
        let now = || chrono::Utc::now().to_rfc3339();
        if self.retrieval.bm25.flavor != Bm25Flavor::Sparse {
            return Ok(Bm25RefreshOutcome {
                applicable: false,
                resumed: false,
                chunks_processed: 0,
                total_chunks: 0,
                duration_ms: 0,
            });
        }
        let batch = batch_size.max(1) as i64;

        // Resume from an interrupted predecessor — `running` (crash)
        // or `cancelled` (deliberate stop); terminal `done`/`error`
        // states start a fresh pass from the corpus head.
        let mut state = match self.meta.get_setting(BM25_REFRESH_KEY).await {
            Ok(Some(raw)) => serde_json::from_str::<Bm25RefreshState>(&raw)
                .ok()
                .filter(|s| s.status == "running" || s.status == "cancelled")
                .unwrap_or_else(|| Bm25RefreshState {
                    status: "running".into(),
                    last_chunk_id: String::new(),
                    started_at: now(),
                    completed_at: None,
                    chunks_processed: 0,
                    total_chunks: 0,
                    duration_ms: 0,
                    corpus_chunks_at_completion: 0,
                    error: None,
                }),
            _ => Bm25RefreshState {
                status: "running".into(),
                last_chunk_id: String::new(),
                started_at: now(),
                completed_at: None,
                chunks_processed: 0,
                total_chunks: 0,
                duration_ms: 0,
                corpus_chunks_at_completion: 0,
                error: None,
            },
        };
        let resumed = !state.last_chunk_id.is_empty() || state.chunks_processed > 0;

        // One stats snapshot for the whole pass — every vector in the
        // refresh is scored against the same corpus state.
        let stats = self.meta.bm25_stats_snapshot().await?;
        if state.total_chunks == 0 {
            state.total_chunks = stats.chunk_count;
        }
        let total = state.total_chunks;
        self.bm25_refresh_checkpoint(&state).await;

        loop {
            if cancel.is_cancelled() {
                state.status = "cancelled".into();
                state.completed_at = Some(now());
                state.duration_ms = started.elapsed().as_millis() as u64;
                self.bm25_refresh_checkpoint(&state).await;
                return Ok(Bm25RefreshOutcome {
                    applicable: true,
                    resumed,
                    chunks_processed: state.chunks_processed,
                    total_chunks: total,
                    duration_ms: state.duration_ms,
                });
            }
            let page = self
                .meta
                .bm25_chunks_page(&state.last_chunk_id, batch)
                .await?;
            if page.is_empty() {
                break;
            }
            // #62: tokenize the persisted LEXICAL text (dedup-masked
            // embed source), never display text. Fully-deduped chunks
            // carry an empty lexical representation and no qdrant
            // point — skip their vector write, but still advance the
            // cursor/counter so pagination and resume progress move on.
            let mut items: Vec<(ChunkId, Vec<(u32, f32)>)> = Vec::with_capacity(page.len());
            for (id, text) in &page {
                let toks = bm25::tokenize(text);
                if toks.is_empty() {
                    continue;
                }
                items.push((*id, bm25::doc_vector(&toks, &self.retrieval.bm25, &stats)));
            }
            if !items.is_empty() {
                self.vectors.update_bm25_vectors(&items).await?;
            }
            state.last_chunk_id = page
                .last()
                .map(|(id, _)| id.to_string())
                .unwrap_or_default();
            state.chunks_processed += page.len() as u64;
            state.duration_ms = started.elapsed().as_millis() as u64;
            self.bm25_refresh_checkpoint(&state).await;
            progress(state.chunks_processed, total);
        }

        state.status = "done".into();
        state.completed_at = Some(now());
        state.duration_ms = started.elapsed().as_millis() as u64;
        state.corpus_chunks_at_completion = self
            .meta
            .bm25_stats_snapshot()
            .await
            .map(|s| s.chunk_count)
            .unwrap_or(0);
        self.bm25_refresh_checkpoint(&state).await;
        Ok(Bm25RefreshOutcome {
            applicable: true,
            resumed,
            chunks_processed: state.chunks_processed,
            total_chunks: total,
            duration_ms: state.duration_ms,
        })
    }

    /// Persist a [`Bm25RefreshState`] checkpoint; failures are logged
    /// and swallowed — a missed checkpoint only costs resume progress,
    /// never correctness (vectors already written stay written).
    async fn bm25_refresh_checkpoint(&self, st: &Bm25RefreshState) {
        if let Ok(raw) = serde_json::to_string(st) {
            if let Err(e) = self.meta.set_setting(BM25_REFRESH_KEY, &raw).await {
                tracing::warn!("bm25 refresh checkpoint write failed: {e}");
            }
        }
    }

    /// Store a fully-embedded document: metadata + chunk offsets + vectors.
    /// Re-indexing replaces both chunks and points (deterministic ids).
    pub async fn index_document(
        &self,
        record: &DocumentRecord,
        chunks: &[Chunk],
        triples: &[EmbeddingOutput],
        dedup: Option<&crate::pgmeta::DedupWrite>,
    ) -> Result<()> {
        if chunks.len() != triples.len() {
            return Err(ragnarok_core::Error::Internal(format!(
                "chunks/triples length mismatch: {} vs {}",
                chunks.len(),
                triples.len()
            )));
        }
        let meta = self.meta.clone();
        let mut record = record.clone();
        record
            .metadata
            .insert("embedder".into(), self.embedder.name().to_owned());
        // R4.1: stamp the multivec index-policy fingerprint alongside —
        // the unified staleness report compares it per document.
        record.metadata.insert(
            crate::staleness::MV_FP_META_KEY.into(),
            self.multivec.index_fingerprint(),
        );
        let chunks = chunks.to_vec();
        let triples = triples.to_vec();
        let vectors = &self.vectors;
        let doc_id = record.id.to_string();
        // chunk ids are `chunk_id(doc, idx)` — re-indexing a document
        // that now yields FEWER chunks would leave stale vector points
        // behind (they'd resurface as unresolvable hits). Remove the
        // points of every previously stored chunk not in the new set.
        let old_ids: std::collections::HashSet<_> = meta
            .chunks_for_document(record.id)
            .await?
            .into_iter()
            .map(|c| c.id)
            .collect();
        let new_ids: std::collections::HashSet<_> = chunks.iter().map(|c| c.id).collect();
        let stale_ids: Vec<ChunkId> = old_ids.difference(&new_ids).copied().collect();
        if !stale_ids.is_empty() {
            vectors.remove_many(&stale_ids).await?;
        }
        // R3.3: chunks whose embed_source is None (fully deduplicated
        // email paragraphs) keep their stored text but get NO vector
        // points — drop any points a previous index left behind.
        let deduped_ids: Vec<ChunkId> = chunks
            .iter()
            .filter(|c| c.embed_source().is_none())
            .map(|c| c.id)
            .collect();
        if !deduped_ids.is_empty() {
            vectors.remove_many(&deduped_ids).await?;
        }
        // BM25 lexical vectors (R1.2/R1.3), selected by flavor:
        // * `sparse` — tokenise once, snapshot corpus stats for the term
        //   set, then bake `idf · tf_sat` weights (point-in-time IDF;
        //   R1.7's refresh rewrites them as stats drift). The stats
        //   snapshot precedes `replace_chunks`, so the new document's
        //   own chunks are not yet counted (standard BM25 treats df as
        //   corpus state before this write).
        // * `fulltext` — no app-side weights at all: the chunk text is
        //   duplicated into the point's `text` payload field and scored
        //   by qdrant's BM25 text index server-side.
        let sparse: Vec<Vec<(u32, f32)>> = if self.retrieval.bm25.flavor == Bm25Flavor::Sparse {
            // embed_source: masked text under dedup — skipped
            // paragraphs contribute no lexical terms either
            let tokenized: Vec<Vec<String>> = chunks
                .iter()
                .map(|c| bm25::tokenize(c.embed_source().unwrap_or("")))
                .collect();
            let mut terms: Vec<String> = tokenized
                .iter()
                .flatten()
                .cloned()
                .collect::<std::collections::BTreeSet<_>>()
                .into_iter()
                .collect();
            terms.shrink_to_fit();
            let stats = self.meta.bm25_stats(&terms).await?;
            tokenized
                .iter()
                .map(|toks| bm25::doc_vector(toks, &self.retrieval.bm25, &stats))
                .collect()
        } else {
            vec![Vec::new(); chunks.len()]
        };
        let fulltext = self.retrieval.bm25.flavor == Bm25Flavor::Fulltext;
        // fully-deduped chunks (embed_source None) produce no vector
        // points on any channel — dense, sparse, fulltext, colbert
        let items: Vec<ChunkVector<'_>> = chunks
            .iter()
            .zip(triples.iter())
            .zip(sparse.iter())
            .filter(|((c, _), _)| c.embed_source().is_some())
            .map(|((c, t), bm)| ChunkVector {
                id: c.id,
                doc_id: doc_id.as_str(),
                triple: t,
                bm25: bm,
                text: fulltext.then(|| c.embed_source()).flatten(),
            })
            .collect();
        vectors.upsert_chunks(&items).await?;
        // #75: NO separate `upsert_document` commit here — the document
        // record commits inside the `replace_chunks_*` transaction
        // alongside chunk rows, BM25 stats and the dedup plan, so a
        // crash can never leave `documents.hash` ahead of the chunks
        // (the scanner's hash-skip would suppress re-ingest forever).
        // R2.6: persist per-chunk multivec row counts alongside the
        // chunk rows (same transaction) for the storage-report
        // distribution — `None` where no token rows were produced.
        let colbert_rows: Vec<Option<u32>> = chunks
            .iter()
            .zip(triples.iter())
            .map(|(c, t)| {
                c.embed_source()?;
                t.tokens
                    .as_ref()
                    .map(|te| te.rows.len().min(u32::MAX as usize) as u32)
            })
            .collect();
        match dedup {
            Some(d) => {
                meta.replace_chunks_dedup(&record, &chunks, &colbert_rows, d)
                    .await?
            }
            None => {
                meta.replace_chunks_colbert(&record, &chunks, &colbert_rows)
                    .await?
            }
        }
        self.note_multivec_fingerprint().await;
        Ok(())
    }

    /// R2.6 drift detection: persist the multivec index-policy
    /// fingerprint so boot can warn when the config no longer matches
    /// what the corpus was indexed with. Runs at most once per distinct
    /// fingerprint per engine lifetime (cached in `multivec_fp`), so the
    /// steady-state cost is zero. Never fails the index — a settings
    /// write problem must not sink ingestion.
    async fn note_multivec_fingerprint(&self) {
        let fp = self.multivec.index_fingerprint();
        if self
            .multivec_fp
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_deref()
            == Some(fp.as_str())
        {
            return;
        }
        match self.meta.get_setting(MULTIVEC_FP_KEY).await {
            Ok(stored) if stored.as_deref() == Some(fp.as_str()) => {
                *self.multivec_fp.lock().unwrap_or_else(|e| e.into_inner()) = Some(fp);
            }
            Ok(_) => match self.meta.set_setting(MULTIVEC_FP_KEY, &fp).await {
                Ok(()) => {
                    *self.multivec_fp.lock().unwrap_or_else(|e| e.into_inner()) = Some(fp);
                }
                Err(e) => {
                    tracing::warn!("multivec fingerprint write failed: {e}");
                }
            },
            Err(e) => {
                tracing::warn!("multivec fingerprint read failed: {e}");
            }
        }
    }

    /// Remove a document and all of its vectors.
    pub async fn delete_document(&self, id: DocumentId) -> Result<bool> {
        let rec = self.meta.get_document(id).await?;
        if rec.is_none() {
            return Ok(false);
        }
        // container children die with their parent — `parent#att:*`
        // (attachments) and `parent#msg:*` (mbox messages, R3.8) paths
        // are deterministic so the prefixes are exact. `#msg:` children
        // may themselves own `#att:` grandchildren, caught by the same
        // prefix rule when their message row is deleted below.
        let rec = rec.unwrap();
        let prefixes = [format!("{}#att:", rec.path), format!("{}#msg:", rec.path)];
        let orphans: Vec<DocumentId> = self
            .meta
            .list_documents(None)
            .await?
            .into_iter()
            .filter(|d| prefixes.iter().any(|p| d.path.starts_with(p)))
            .map(|d| d.id)
            .collect();
        for oid in orphans {
            if let Ok(cids) = self.meta.delete_document(oid).await {
                let _ = self.vectors.remove_many(&cids).await;
            }
        }
        let chunk_ids = self.meta.delete_document(id).await?;
        self.vectors.remove_many(&chunk_ids).await?;
        Ok(true)
    }

    /// Run the full hybrid pipeline without scope restrictions.
    pub async fn search(&self, req: &SearchRequest) -> Result<Vec<SearchHit>> {
        self.search_scoped(req, &Permitted::all()).await
    }

    /// Hybrid pipeline under a resolved document scope. The whitelist/
    /// blacklist compiles to a shard payload filter pushed into the dense
    /// and sparse traversals; enrichment double-checks each hit so a scope
    /// can never leak a document id.
    ///
    /// `expand == "prf"` runs pseudo-relevance feedback: the top terms of
    /// round-1 hits extend the query for a merged second round.
    pub async fn search_scoped(
        &self,
        req: &SearchRequest,
        perm: &Permitted,
    ) -> Result<Vec<SearchHit>> {
        // lexical mode: pure BM25 keyword search — no embedder call at all.
        if req.mode.as_deref() == Some("lexical") {
            let cands: Vec<ScoredPoint> = self
                .vectors
                .bm25_search(
                    self.bm25_query(&req.query),
                    req.limit.max(16),
                    VectorEngine::scope_filter(perm),
                )
                .await?;
            let mut hits = Vec::new();
            for (rank, cand) in cands.into_iter().enumerate() {
                let cid = cand.id;
                let score = cand.score;
                if let Some((chunk, doc)) = self.meta.get_chunk_with_doc(cid).await? {
                    if !perm.allows(&doc.id.to_string()) {
                        continue;
                    }
                    hits.push(SearchHit {
                        chunk_id: chunk.id,
                        chunk_index: chunk.chunk_index,
                        document_id: doc.id,
                        path: doc.path,
                        doc_type: doc.doc_type,
                        page: chunk.page,
                        bbox: chunk.bbox,
                        line_range: chunk.line_range,
                        text: chunk.text,
                        score,
                        rank,
                    });
                    if hits.len() >= req.limit {
                        break;
                    }
                }
            }
            return Ok(hits);
        }
        if req.expand.as_deref() == Some("prf") {
            let hits1 = self.search_once(req, perm).await?;
            let mut req2 = req.clone();
            req2.expand = None;
            req2.query = prf_expand(&req.query, &hits1);
            let hits2 = self.search_once(&req2, perm).await?;
            return Ok(merge_prf(hits1, hits2, req.limit));
        }
        self.search_once(req, perm).await
    }

    /// Resolved per-query channel parameters (R1.4): request fields win
    /// over `[retrieval]` config — `None` falls back to the configured
    /// default. Candidate counts default to `limit * prefetch_factor`
    /// floored at 64 (the historical flat default).
    fn channel_params(&self, req: &SearchRequest) -> ChannelParams {
        let default_k = || {
            req.limit
                .saturating_mul(self.retrieval.prefetch_factor)
                .max(64)
        };
        ChannelParams {
            dense_k: req.dense_candidates.unwrap_or_else(default_k),
            fts_k: req.fts_candidates.unwrap_or_else(default_k),
            dense_w: req.dense_weight.unwrap_or(self.retrieval.dense_weight),
            bm25_w: req.bm25_weight.unwrap_or(self.retrieval.bm25_weight),
            rrf_k: req.rrf_k.unwrap_or(self.retrieval.rrf_k),
        }
    }

    /// Stage 1: run the enabled retrieval channels in parallel and
    /// return `(weight, candidates)` lists for fusion. A channel error
    /// degrades to an empty list with a warning — same fallback
    /// philosophy as the rerank stage; the search still answers from
    /// the surviving channels.
    async fn fetch_channels(
        &self,
        req: &SearchRequest,
        params: &ChannelParams,
        dense: &[f32],
        filter: Option<Filter>,
    ) -> Vec<(f32, Vec<ScoredPoint>)> {
        let dense_fut = async {
            if params.dense_w <= 0.0 || params.dense_k == 0 {
                return None;
            }
            let t = std::time::Instant::now();
            let r = self
                .vectors
                .dense_search(dense, params.dense_k, filter.clone())
                .await;
            Some((t.elapsed(), r))
        };
        // BM25 keyword channel — production `bm25` vector/fulltext
        // index (R1.2/R1.3). The R1.1 spike redirection env var was
        // removed (#70); the prototype lives under `spikes/` only.
        let bm25_fut = async {
            if params.bm25_w <= 0.0 || params.fts_k == 0 {
                return None;
            }
            let t = std::time::Instant::now();
            let r = self
                .vectors
                .bm25_search(self.bm25_query(&req.query), params.fts_k, filter.clone())
                .await;
            Some((t.elapsed(), r))
        };
        let (dense_res, bm25_res) = tokio::join!(dense_fut, bm25_fut);
        let mut lists = Vec::with_capacity(2);
        for (name, w, res) in [
            ("dense", params.dense_w, dense_res),
            ("bm25", params.bm25_w, bm25_res),
        ] {
            let Some((elapsed, result)) = res else {
                continue;
            };
            match result {
                Ok(hits) => {
                    tracing::debug!(
                        channel = name,
                        candidates = hits.len(),
                        latency_ms = elapsed.as_secs_f64() * 1e3,
                        "retrieval channel"
                    );
                    lists.push((w, hits));
                }
                Err(e) => {
                    tracing::warn!(
                        "{name} retrieval channel failed ({e}) — degrading to remaining channels"
                    );
                }
            }
        }
        lists
    }

    /// Single hybrid pass — all stages up to the final hits.
    async fn search_once(&self, req: &SearchRequest, perm: &Permitted) -> Result<Vec<SearchHit>> {
        let q = self.embedder.embed_query(&req.query).await?;

        // stage 1: per-representation candidate retrieval, scope pushed
        // into the traversal as a payload filter on doc_id — dense ANN
        // + BM25 keyword channel run in parallel (R1.4).
        let params = self.channel_params(req);
        if params.dense_w <= 0.0 && params.bm25_w <= 0.0 {
            return Err(ragnarok_core::Error::InvalidInput(
                "all retrieval channel weights are 0 — nothing to search".into(),
            ));
        }
        let filter = VectorEngine::scope_filter(perm);

        // stage 2: fusion — app-side weighted RRF over the parallel
        // channel lists (R1.4). R1.6 evaluated qdrant's server-side
        // prefetch+RRF and kept this path — see
        // docs/redesign/spikes/R1.6-fusion-location.md.
        let lists = self
            .fetch_channels(req, &params, &q.dense, filter.clone())
            .await;
        let fused = reciprocal_rank_fusion_weighted(
            &lists
                .iter()
                .map(|(w, v)| (*w, v.as_slice()))
                .collect::<Vec<_>>(),
            params.rrf_k,
        );
        // Rescore window (R2.5): with `[multivec] enabled` the window is
        // `limit * multivec.rescore_factor` floored at `rescore_min`;
        // otherwise the retrieval overfetch sizing applies as before.
        let rescore_n = if self.multivec.enabled {
            req.limit
                .saturating_mul(self.multivec.rescore_factor)
                .max(self.multivec.rescore_min)
        } else {
            req.limit
                .saturating_mul(self.retrieval.prefetch_factor)
                .max(RESCORE_MIN)
        };
        let fused_max = fused.first().map(|p| p.score).unwrap_or(1.0);

        // Effective MaxSim blend weight: request `colbert_weight`
        // overrides `[multivec] weight`; the stage is inert (weight 0)
        // whenever the multivec channel is disabled — there is no
        // late-interaction signal to blend.
        let colbert_w = if self.multivec.enabled {
            req.colbert_weight.unwrap_or(self.multivec.weight)
        } else {
            0.0
        };

        // stage 3: ColBERT MaxSim rescoring (R2.5) — one server-side
        // query on the `colbert` multivector restricted to the fused
        // candidate window via `has_id` (+ the scope filter again,
        // defense-in-depth). Skipped entirely when the resolved weight
        // is 0, `[multivec]` is disabled, or the query embedder produced
        // no token rows. A failed rescore degrades to the fused order
        // (same philosophy as a failed channel).
        let rescore_rows: &[Vec<f32>] = q.tokens.as_ref().map(|t| t.rows.as_slice()).unwrap_or(&[]);
        let colbert_map: std::collections::HashMap<ChunkId, f32> =
            if colbert_w > 0.0 && !rescore_rows.is_empty() {
                let ids: Vec<ChunkId> = fused.iter().take(rescore_n).map(|p| p.id).collect();
                match self
                    .vectors
                    .colbert_search(&q.dense, rescore_rows, &ids, filter.clone())
                    .await
                {
                    Ok(hits) => hits.into_iter().map(|p| (p.id, p.score)).collect(),
                    Err(e) => {
                        tracing::warn!("colbert rescore failed ({e}) — keeping fused order");
                        std::collections::HashMap::new()
                    }
                }
            } else {
                std::collections::HashMap::new()
            };
        let mut rescored: Vec<(ScoredPoint, f32)> = fused
            .iter()
            .take(rescore_n)
            .map(|p| (*p, colbert_map.get(&p.id).copied().unwrap_or(0.0)))
            .collect();

        // Blend formula (explicit, per R2.5): both signals are
        // top-anchored normalized to [0,1] over the rescore window —
        //   rrf_norm  = fused_rrf / max(fused_rrf)
        //   ms_norm   = maxsim   / max(maxsim)   (0 when rescore off
        //               or the point has no stored rows)
        //   final     = (1 - colbert_w) * rrf_norm
        //             + colbert_w       * ms_norm
        // Raw MaxSim is NOT blended directly: it sums over query rows
        // (unbounded, query-length-dependent) while RRF is ~1/(k+rank)
        // — max-anchoring puts both on the same scale. Candidates
        // without colbert rows get ms_norm = 0 (no late-interaction
        // evidence → no rescore bonus; a strong fused rank can still
        // surface them through the rrf_norm term).
        let ms_max = rescored.iter().map(|(_, c)| *c).fold(0.0f32, f32::max);
        for (p, c) in rescored.iter_mut() {
            let rrf_norm = if fused_max > 0.0 {
                p.score / fused_max
            } else {
                0.0
            };
            let ms_norm = if ms_max > 0.0 { *c / ms_max } else { 0.0 };
            p.score = rrf_norm * (1.0 - colbert_w) + ms_norm * colbert_w;
        }
        rescored.sort_by(|a, b| {
            b.0.score
                .total_cmp(&a.0.score)
                .then(a.0.id.0.cmp(&b.0.id.0))
        });

        // enrich with stored chunk + document metadata — re-check the
        // scope here as defense-in-depth (the shard filter already did
        // it). Iterate ALL rescored candidates: a cap of `limit*2` could
        // starve the result set when the post-filter drops several
        // candidates (deny scopes, deleted-but-unindexed docs). With a
        // reranker attached we need up to `rerank_top` texts, not just
        // `limit`, so the pool extends that far.
        let want = req.limit.max(self.rerank_top(req));
        let mut pool: Vec<(f32, Chunk, DocumentRecord)> = Vec::with_capacity(want.min(64));
        for (p, _) in rescored.iter() {
            if pool.len() >= want {
                break;
            }
            if let Some((chunk, doc)) = self.meta.get_chunk_with_doc(p.id).await? {
                if !perm.allows(&doc.id.to_string()) {
                    continue;
                }
                pool.push((p.score, chunk, doc));
            }
        }

        // stage 4: cross-encoder rerank of the first `rerank_top`
        // candidates — pairwise scores replace the fused score in the
        // reranked window; a failed pass keeps the hybrid order.
        if let Some(rk) = &self.reranker {
            let top = self.rerank_top(req).min(pool.len());
            if top > 1 {
                let texts: Vec<String> =
                    pool[..top].iter().map(|(_, c, _)| c.text.clone()).collect();
                match rk.score(&req.query, &texts).await {
                    Ok(scores) if scores.len() == top => {
                        let mut order: Vec<usize> = (0..top).collect();
                        order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]));
                        let mut ranked: Vec<(f32, Chunk, DocumentRecord)> = Vec::with_capacity(top);
                        for i in order {
                            let (_, c, d) = pool[i].clone();
                            ranked.push((scores[i], c, d));
                        }
                        pool.splice(0..top, ranked);
                    }
                    Ok(scores) => {
                        tracing::warn!(
                            expected = top,
                            got = scores.len(),
                            "reranker returned wrong score count — keeping hybrid order"
                        );
                    }
                    Err(e) => {
                        tracing::warn!("reranker failed ({e}) — keeping hybrid order");
                    }
                }
            }
        }

        // stage 5: MMR diversification — greedy re-pick trading relevance
        // against dense-vector redundancy. `mmr_lambda == 0` keeps the
        // reranked order untouched (exactly).
        if req.mmr_lambda > 0.0 && pool.len() > 1 {
            let lambda = req.mmr_lambda.clamp(0.0, 1.0);
            let ids: Vec<ChunkId> = pool.iter().map(|(_, c, _)| c.id).collect();
            let vecs: std::collections::HashMap<ChunkId, Vec<f32>> = self
                .vectors
                .dense_vectors(&ids)
                .await
                .unwrap_or_default()
                .into_iter()
                .collect();
            pool = mmr(pool, &vecs, lambda);
        }

        // stage 6: literal-match boost — query terms occurring verbatim
        // in the chunk text multiply its score, then the pool re-sorts.
        // Exact wording beats semantic proximity; `0` keeps pure scores.
        if req.exact_boost > 0.0 {
            let q = req.query.trim().to_lowercase();
            let terms: Vec<&str> = q
                .split_whitespace()
                .filter(|t| t.chars().count() >= 2)
                .collect();
            if !terms.is_empty() {
                for (score, chunk, _) in pool.iter_mut() {
                    let text = chunk.text.to_lowercase();
                    let matched = terms.iter().filter(|t| text.contains(**t)).count() as f32;
                    let phrase = if q.len() >= 3 && text.contains(&q) {
                        0.5
                    } else {
                        0.0
                    };
                    *score *= 1.0 + req.exact_boost * (matched / terms.len() as f32 + phrase);
                }
                pool.sort_by(|a, b| b.0.total_cmp(&a.0));
            }
        }

        let hits = pool
            .into_iter()
            .take(req.limit)
            .enumerate()
            .map(|(rank, (score, chunk, doc))| SearchHit {
                chunk_id: chunk.id,
                chunk_index: chunk.chunk_index,
                document_id: doc.id,
                path: doc.path,
                doc_type: doc.doc_type,
                page: chunk.page,
                bbox: chunk.bbox,
                line_range: chunk.line_range,
                text: chunk.text,
                score,
                rank,
            })
            .collect();
        Ok(hits)
    }

    /// Chunk ids whose scores matter for a query (used by tests/diagnostics).
    /// Mirrors `search_once`'s stage 1+2 — same channel resolution,
    /// parallel fetch, degradation and weighted fusion.
    pub async fn raw_candidates(&self, req: &SearchRequest) -> Result<Vec<ScoredPoint>> {
        let params = self.channel_params(req);
        if params.dense_w <= 0.0 && params.bm25_w <= 0.0 {
            return Err(ragnarok_core::Error::InvalidInput(
                "all retrieval channel weights are 0 — nothing to search".into(),
            ));
        }
        let q = self.embedder.embed_query(&req.query).await?;
        let lists = self.fetch_channels(req, &params, &q.dense, None).await;
        Ok(reciprocal_rank_fusion_weighted(
            &lists
                .iter()
                .map(|(w, v)| (*w, v.as_slice()))
                .collect::<Vec<_>>(),
            params.rrf_k,
        ))
    }

    pub async fn stats(&self) -> Result<EngineStats> {
        // one point per chunk per named vector
        let points = self.vectors.len().await;
        Ok(EngineStats {
            documents: self.meta.doc_count().await?,
            chunks: self.meta.chunk_count().await?,
            dense_points: points,
        })
    }

    /// Durability is the qdrant server's job (WAL) — no local snapshot.
    /// Kept for call-site compatibility.
    pub async fn snapshot(&self) -> Result<()> {
        self.vectors.snapshot().await
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ragnarok_core::{document_id, DocType, SourceId};
    use ragnarok_inference::HashingEmbedder;

    /// Engine on a throwaway postgres database + a reserved
    /// qdrant-server collection (test harnesses). Both guards are
    /// returned so the database/collection live exactly as long as the
    /// test needs them.
    pub(super) async fn engine() -> (
        tempfile::TempDir,
        ragnarok_testsupport::PgTestDb,
        ragnarok_testsupport::QdrantTestCollection,
        Arc<SearchEngine>,
    ) {
        engine_with(Default::default()).await
    }

    /// [`engine`] with an explicit `[retrieval]` config — the
    /// flavor-mismatch, fulltext-channel and fusion-weight tests need
    /// non-defaults.
    pub(super) async fn engine_with(
        retrieval: RetrievalConfig,
    ) -> (
        tempfile::TempDir,
        ragnarok_testsupport::PgTestDb,
        ragnarok_testsupport::QdrantTestCollection,
        Arc<SearchEngine>,
    ) {
        let dir = tempfile::tempdir().unwrap();
        let pg = ragnarok_testsupport::postgres()
            .await
            .database("engine")
            .await
            .unwrap();
        let q = ragnarok_testsupport::qdrant().await;
        let col = q.reserve("engine");
        let meta = Arc::new(MetadataStore::connect(pg.url(), 4).await.unwrap());
        let e = SearchEngine::open(
            dir.path(),
            meta,
            Arc::new(HashingEmbedder::default()),
            1024,
            &qdrant_config(&col),
            retrieval,
            Default::default(),
            false,
        )
        .await
        .unwrap();
        (dir, pg, col, e)
    }

    /// QdrantConfig pointing at the shared test server + `col`'s name.
    pub(super) fn qdrant_config(col: &ragnarok_testsupport::QdrantTestCollection) -> QdrantConfig {
        QdrantConfig {
            url: Some(col.grpc_url().to_string()),
            collection: Some(col.name().to_string()),
        }
    }

    fn chunk(doc: DocumentId, i: u32, text: &str) -> Chunk {
        Chunk {
            id: ragnarok_core::chunk_id(doc, i),
            document_id: doc,
            chunk_index: i,
            page: 0,
            bbox: None,
            line_range: None,
            text: text.into(),
            token_count: text.split_whitespace().count(),
            embed_text: None,
        }
    }

    pub(super) async fn index(e: &SearchEngine, path: &str, text: &str) -> DocumentId {
        let src = SourceId::from("s1");
        let doc = document_id(&src, path);
        let rec = DocumentRecord {
            id: doc,
            source_id: src.clone(),
            path: path.into(),
            hash: "h".into(),
            doc_type: DocType::Text,
            size: text.len() as u64,
            modified: None,
            indexed_at: chrono::Utc::now(),
            chunk_count: 1,
            metadata: Default::default(),
        };
        let chunks = vec![chunk(doc, 0, text)];
        let triples = e.embedder.embed_batch(&[text.to_string()]).await.unwrap();
        e.index_document(&rec, &chunks, &triples, None)
            .await
            .unwrap();
        doc
    }

    #[tokio::test]
    async fn hybrid_search_ranks_relevant_first() {
        let (_t, _pg, _col, e) = engine().await;
        index(&e, "/cats.txt", "cats are fluffy pets that purr").await;
        index(&e, "/dogs.txt", "dogs are loyal pets that bark").await;
        index(&e, "/physics.txt", "quantum electrodynamics lecture").await;

        let hits = e.search(&SearchRequest::new("cats purr")).await.unwrap();
        assert!(!hits.is_empty());
        assert_eq!(hits[0].path, "/cats.txt");
        assert_eq!(hits[0].rank, 0);
        assert!(hits[0].score >= hits.last().unwrap().score);
    }

    #[tokio::test]
    async fn delete_document_removes_hits() {
        let (_t, _pg, _col, e) = engine().await;
        let doc = index(&e, "/a.txt", "unique pangolin sentence").await;
        let hits = e.search(&SearchRequest::new("pangolin")).await.unwrap();
        assert_eq!(hits.len(), 1);
        assert!(e.delete_document(doc).await.unwrap());
        let hits = e.search(&SearchRequest::new("pangolin")).await.unwrap();
        assert!(hits.is_empty());
        assert!(!e.delete_document(doc).await.unwrap());
    }

    #[tokio::test]
    async fn stats_and_snapshot() {
        let (t, pg, col, e) = engine().await;
        index(&e, "/a.txt", "alpha beta gamma").await;
        let s = e.stats().await.unwrap();
        assert_eq!(s.documents, 1);
        assert_eq!(s.chunks, 1);
        assert_eq!(s.dense_points, 1);
        e.snapshot().await.unwrap();
        // reopen against the same qdrant collection — the server owns
        // durability, so the second engine sees the points immediately
        drop(e);
        let meta2 = Arc::new(MetadataStore::connect(pg.url(), 4).await.unwrap());
        let e2 = SearchEngine::open(
            t.path(),
            meta2,
            Arc::new(HashingEmbedder::default()),
            1024,
            &qdrant_config(&col),
            Default::default(),
            Default::default(),
            false,
        )
        .await
        .unwrap();
        let hits = e2.search(&SearchRequest::new("alpha")).await.unwrap();
        assert_eq!(hits[0].path, "/a.txt");
    }

    #[tokio::test]
    async fn index_rejects_mismatched_lengths() {
        let (_t, _pg, _col, e) = engine().await;
        let doc = document_id(&SourceId::from("s"), "/x");
        let rec = DocumentRecord {
            id: doc,
            source_id: "s".into(),
            path: "/x".into(),
            hash: "h".into(),
            doc_type: DocType::Text,
            size: 1,
            modified: None,
            indexed_at: chrono::Utc::now(),
            chunk_count: 1,
            metadata: Default::default(),
        };
        let r = e
            .index_document(&rec, &[chunk(doc, 0, "a")], &[], None) // 1 chunk, 0 triples
            .await;
        assert!(r.is_err());
    }

    /// #75 regression: the document record and the chunk rows commit
    /// atomically. A failure inside the chunk transaction (injected
    /// here as a duplicate chunk id violating the `chunks` primary key)
    /// must roll back the record upsert too — before the fix
    /// `upsert_document` committed in a separate earlier transaction,
    /// leaving `documents.hash` ahead of the chunks so the scanner's
    /// content-hash skip suppressed re-ingest of the updated content
    /// permanently.
    #[tokio::test]
    async fn failed_index_rolls_back_document_hash_and_recovers() {
        let (_t, _pg, _col, e) = engine().await;
        let src = SourceId::from("s1");
        let doc = document_id(&src, "/crash.txt");
        let rec = |hash: &str, text: &str| DocumentRecord {
            id: doc,
            source_id: src.clone(),
            path: "/crash.txt".into(),
            hash: hash.into(),
            doc_type: DocType::Text,
            size: text.len() as u64,
            modified: None,
            indexed_at: chrono::Utc::now(),
            chunk_count: 2,
            metadata: Default::default(),
        };
        // v1 indexes cleanly.
        let chunks1 = vec![
            chunk(doc, 0, "original version one"),
            chunk(doc, 1, "original tail"),
        ];
        let triples1 = e
            .embedder
            .embed_batch(&["original version one".into(), "original tail".into()])
            .await
            .unwrap();
        e.index_document(
            &rec("h1", "original version one"),
            &chunks1,
            &triples1,
            None,
        )
        .await
        .unwrap();
        assert_eq!(e.meta.get_document(doc).await.unwrap().unwrap().hash, "h1");

        // v2 with a duplicate chunk id — the second INSERT violates the
        // chunks primary key mid-transaction, standing in for any
        // crash/failure inside the commit window.
        let mut bad = vec![
            chunk(doc, 0, "updated zoological pangolin revision"),
            chunk(doc, 1, "updated tail revision"),
        ];
        bad[1].id = bad[0].id;
        let triples2 = e
            .embedder
            .embed_batch(&[
                "updated zoological pangolin revision".into(),
                "updated tail revision".into(),
            ])
            .await
            .unwrap();
        let r = e
            .index_document(
                &rec("h2", "updated zoological pangolin revision"),
                &bad,
                &triples2,
                None,
            )
            .await;
        assert!(r.is_err(), "duplicate chunk id must fail the index");

        // The atomic rollback: hash AND chunks still describe v1.
        let stored = e.meta.get_document(doc).await.unwrap().unwrap();
        assert_eq!(
            stored.hash, "h1",
            "failed chunk transaction must not leave the new hash committed"
        );
        let texts: Vec<String> = e
            .meta
            .chunks_for_document(doc)
            .await
            .unwrap()
            .into_iter()
            .map(|c| c.text)
            .collect();
        assert_eq!(texts, vec!["original version one", "original tail"]);

        // Recovery: the scanner re-ingests because the hash differs —
        // a valid retry converges and the updated content is searchable.
        let good = vec![
            chunk(doc, 0, "updated zoological pangolin revision"),
            chunk(doc, 1, "updated tail revision"),
        ];
        e.index_document(
            &rec("h2", "updated zoological pangolin revision"),
            &good,
            &triples2,
            None,
        )
        .await
        .unwrap();
        assert_eq!(e.meta.get_document(doc).await.unwrap().unwrap().hash, "h2");
        let hits = e.search(&SearchRequest::new("pangolin")).await.unwrap();
        assert!(!hits.is_empty(), "recovered content must be searchable");
    }

    /// #75 first-insert case: a failure inside the transaction of a
    /// never-before-seen document leaves NO documents row behind — the
    /// upsert is part of the rolled-back transaction, and the
    /// `chunks.document_id` FK is satisfied because the upsert precedes
    /// the chunk inserts inside that transaction.
    #[tokio::test]
    async fn failed_first_index_leaves_no_document_row() {
        let (_t, _pg, _col, e) = engine().await;
        let src = SourceId::from("s1");
        let doc = document_id(&src, "/newcrash.txt");
        let rec = DocumentRecord {
            id: doc,
            source_id: src,
            path: "/newcrash.txt".into(),
            hash: "hnew".into(),
            doc_type: DocType::Text,
            size: 10,
            modified: None,
            indexed_at: chrono::Utc::now(),
            chunk_count: 2,
            metadata: Default::default(),
        };
        let mut bad = vec![
            chunk(doc, 0, "brand new content"),
            chunk(doc, 1, "more new"),
        ];
        bad[1].id = bad[0].id;
        let triples = e
            .embedder
            .embed_batch(&["brand new content".into(), "more new".into()])
            .await
            .unwrap();
        assert!(e.index_document(&rec, &bad, &triples, None).await.is_err());
        assert!(
            e.meta.get_document(doc).await.unwrap().is_none(),
            "rolled-back first index must not leave a documents row"
        );
        assert!(e.meta.chunks_for_document(doc).await.unwrap().is_empty());
    }

    #[tokio::test]
    async fn raw_candidates_returns_fused_ids() {
        let (_t, _pg, _col, e) = engine().await;
        let id = index(&e, "/c.txt", "candidate retrieval path").await;
        let cands = e
            .raw_candidates(&SearchRequest::new("retrieval"))
            .await
            .unwrap();
        assert_eq!(cands.len(), 1);
        assert_eq!(cands[0].id, ragnarok_core::chunk_id(id, 0));
    }

    /// The postgres tsvector channel (R1 flavor-4) contributes real
    /// candidates — a doc matching the lexical query must score higher
    /// fused than with the channel disabled.
    #[tokio::test]
    async fn fts_channel_boosts_exact_term_candidates() {
        let (_t, _pg, _col, e) = engine().await;
        let a = index(&e, "/a.txt", "ZebraQuoll Seltenheit steht hier").await;
        index(&e, "/b.txt", "gaenzlich anderer inhalt ohne begriff").await;
        let cid = ragnarok_core::chunk_id(a, 0);

        let mut req = SearchRequest::new("ZebraQuoll");
        let with_fts = e.raw_candidates(&req).await.unwrap();
        req.fts_candidates = Some(0);
        let without = e.raw_candidates(&req).await.unwrap();

        let s_on = with_fts.iter().find(|p| p.id == cid).map(|p| p.score);
        let s_off = without.iter().find(|p| p.id == cid).map(|p| p.score);
        assert!(
            s_on > s_off,
            "lexical channel should boost the matching candidate: {s_on:?} vs {s_off:?}"
        );
    }

    #[tokio::test]
    async fn reindex_replaces_old_chunks() {
        let (_t, _pg, _col, e) = engine().await;
        index(&e, "/r.txt", "version one text").await;
        index(&e, "/r.txt", "version two text").await; // same path -> same doc id
        let s = e.stats().await.unwrap();
        assert_eq!(s.documents, 1);
        assert_eq!(s.chunks, 1); // replaced, not duplicated
    }

    #[tokio::test]
    async fn limit_is_respected() {
        let (_t, _pg, _col, e) = engine().await;
        for i in 0..8 {
            index(&e, &format!("/{i}.txt"), &format!("shared token doc {i}")).await;
        }
        let mut req = SearchRequest::new("shared token");
        req.limit = 3;
        assert_eq!(e.search(&req).await.unwrap().len(), 3);
    }

    /// Content-keyed reranker — scores by whether the chunk text contains
    /// the marker word. Deterministic regardless of the hybrid order the
    /// hashing embedder happens to produce.
    struct MarkerReranker(&'static str);
    #[async_trait::async_trait]
    impl ragnarok_inference::Reranker for MarkerReranker {
        fn name(&self) -> &'static str {
            "marker"
        }
        async fn score(&self, _q: &str, docs: &[String]) -> Result<Vec<f32>> {
            Ok(docs
                .iter()
                .map(|d| if d.contains(self.0) { 1.0 } else { 0.0 })
                .collect())
        }
    }

    /// Broken reranker — engine must fall back to hybrid order.
    struct FailingReranker;
    #[async_trait::async_trait]
    impl ragnarok_inference::Reranker for FailingReranker {
        fn name(&self) -> &'static str {
            "failing"
        }
        async fn score(&self, _q: &str, _docs: &[String]) -> Result<Vec<f32>> {
            Err(ragnarok_core::Error::Inference("boom".into()))
        }
    }

    #[tokio::test]
    async fn reranker_reorders_top_candidates() {
        let (_t, _pg, _col, e) = engine().await;
        index(&e, "/a.txt", "shared token alpha").await;
        index(&e, "/b.txt", "shared token pick-me beta").await;
        index(&e, "/c.txt", "shared token gamma").await;

        let mut e = e;
        Arc::get_mut(&mut e)
            .unwrap()
            .set_reranker(Arc::new(MarkerReranker("pick-me")));

        let mut req = SearchRequest::new("shared token");
        req.limit = 3;
        req.exact_boost = 0.0; // isolate the rerank scores for exact assertions
        let hits = e.search(&req).await.unwrap();
        assert_eq!(hits.len(), 3);
        assert_eq!(hits[0].path, "/b.txt");
        assert_eq!(hits[0].score, 1.0); // rerank score replaces fused score
        assert_eq!(hits[1].score, 0.0);
        assert_eq!(
            hits.iter().map(|h| h.rank).collect::<Vec<_>>(),
            vec![0, 1, 2]
        );
    }

    #[tokio::test]
    async fn rerank_top_zero_disables_stage() {
        let (_t, _pg, _col, e) = engine().await;
        index(&e, "/a.txt", "shared token alpha").await;
        index(&e, "/b.txt", "shared token pick-me beta").await;
        let mut base_req = SearchRequest::new("shared token");
        base_req.rerank_top = 0;
        let baseline = e.search(&base_req).await.unwrap();

        let mut e = e;
        Arc::get_mut(&mut e)
            .unwrap()
            .set_reranker(Arc::new(MarkerReranker("pick-me")));

        let mut req = SearchRequest::new("shared token");
        req.rerank_top = 0;
        let hits = e.search(&req).await.unwrap();
        // rerank disabled → identical hybrid order and scores
        assert_eq!(
            hits.iter().map(|h| (&h.path, h.score)).collect::<Vec<_>>(),
            baseline
                .iter()
                .map(|h| (&h.path, h.score))
                .collect::<Vec<_>>()
        );
    }

    #[tokio::test]
    async fn failing_reranker_keeps_hybrid_order() {
        let (_t, _pg, _col, e) = engine().await;
        index(&e, "/a.txt", "shared token alpha").await;
        index(&e, "/b.txt", "shared token beta").await;
        let baseline = e.search(&SearchRequest::new("shared token")).await.unwrap();

        let mut e = e;
        Arc::get_mut(&mut e)
            .unwrap()
            .set_reranker(Arc::new(FailingReranker));
        let hits = e.search(&SearchRequest::new("shared token")).await.unwrap();
        let base_paths: Vec<_> = baseline.iter().map(|h| &h.path).collect();
        let hit_paths: Vec<_> = hits.iter().map(|h| &h.path).collect();
        assert_eq!(hit_paths, base_paths); // hybrid order preserved
    }

    #[tokio::test]
    async fn lexical_reranker_promotes_best_coverage() {
        let (_t, _pg, _col, e) = engine().await;
        // hybrid (hashing) ranks all "purr"-docs similar; the lexical
        // reranker scores query-token coverage
        index(&e, "/partial.txt", "cats sleep all day").await;
        index(&e, "/full.txt", "cats purr loudly").await;
        let mut e = e;
        Arc::get_mut(&mut e)
            .unwrap()
            .set_reranker(Arc::new(ragnarok_inference::LexicalReranker));

        let mut req = SearchRequest::new("cats purr");
        req.limit = 2;
        let hits = e.search(&req).await.unwrap();
        assert_eq!(hits.len(), 2);
        assert_eq!(hits[0].path, "/full.txt");
        assert!(hits[0].score >= hits[1].score);
    }
}

/// Greedy MMR re-ordering of the candidate pool. Each step picks the
/// candidate maximizing `lambda*relevance − (1−lambda)*maxCos(selected)`.
/// Deterministic: ties break on the input (already score-sorted) order.
fn mmr(
    pool: Vec<(f32, Chunk, DocumentRecord)>,
    vecs: &std::collections::HashMap<ChunkId, Vec<f32>>,
    lambda: f32,
) -> Vec<(f32, Chunk, DocumentRecord)> {
    let mut remaining: Vec<(f32, Chunk, DocumentRecord)> = pool;
    let mut selected: Vec<(f32, Chunk, DocumentRecord)> = Vec::with_capacity(remaining.len());
    // seed with the top candidate — always the best relevance pick
    if let Some(first) = remaining.first().cloned() {
        selected.push(first);
        remaining.remove(0);
    }
    while let Some(best_idx) = remaining
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| {
            mmr_score(a.0, &a.1.id, &selected, vecs, lambda)
                .total_cmp(&mmr_score(b.0, &b.1.id, &selected, vecs, lambda))
        })
        .map(|(i, _)| i)
    {
        selected.push(remaining.remove(best_idx));
    }
    selected
}

fn mmr_score(
    rel: f32,
    id: &ChunkId,
    selected: &[(f32, Chunk, DocumentRecord)],
    vecs: &std::collections::HashMap<ChunkId, Vec<f32>>,
    lambda: f32,
) -> f32 {
    let max_sim = selected
        .iter()
        .filter_map(|(_, c, _)| match (vecs.get(id), vecs.get(&c.id)) {
            (Some(a), Some(b)) => Some(cosine(a, b)),
            _ => None,
        })
        .fold(0.0_f32, f32::max);
    lambda * rel - (1.0 - lambda) * max_sim
}

fn cosine(a: &[f32], b: &[f32]) -> f32 {
    let (mut dot, mut na, mut nb) = (0.0f32, 0.0f32, 0.0f32);
    for (x, y) in a.iter().zip(b.iter()) {
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    if na == 0.0 || nb == 0.0 {
        0.0
    } else {
        dot / (na.sqrt() * nb.sqrt())
    }
}

/// PRF expansion: top terms of the round-1 hit texts join the query.
/// Tokens: alnum, len ≥ 4, not already in the query, top-8 by frequency.
fn prf_expand(query: &str, hits: &[SearchHit]) -> String {
    let mut freq: std::collections::HashMap<String, u32> = std::collections::HashMap::new();
    let qterms: std::collections::HashSet<String> = query
        .split(|c: char| !c.is_alphanumeric())
        .map(|t| t.to_lowercase())
        .collect();
    for h in hits.iter().take(5) {
        for t in h.text.split(|c: char| !c.is_alphanumeric()) {
            let t = t.to_lowercase();
            if t.len() >= 4 && !qterms.contains(&t) {
                *freq.entry(t).or_default() += 1;
            }
        }
    }
    let mut terms: Vec<(String, u32)> = freq.into_iter().collect();
    terms.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    let extra: Vec<String> = terms.into_iter().take(8).map(|(t, _)| t).collect();
    if extra.is_empty() {
        query.to_owned()
    } else {
        format!("{query} {}", extra.join(" "))
    }
}

/// Merge round-1 and round-2 hits: round-1 order preserved first, then
/// round-2-only hits appended by score — deterministic and dedup'd.
fn merge_prf(hits1: Vec<SearchHit>, hits2: Vec<SearchHit>, limit: usize) -> Vec<SearchHit> {
    let mut seen: std::collections::HashSet<ChunkId> = std::collections::HashSet::new();
    let mut out = Vec::with_capacity(limit);
    for h in hits1 {
        if seen.insert(h.chunk_id) {
            out.push(h);
        }
    }
    for h in hits2 {
        if out.len() >= limit {
            break;
        }
        if seen.insert(h.chunk_id) {
            out.push(h);
        }
    }
    out.truncate(limit);
    out
}

#[cfg(test)]
mod mmr_prf_tests {
    use super::tests::{engine, index};
    use ragnarok_core::SearchRequest;

    #[tokio::test]
    async fn mmr_lambda_zero_preserves_order_exactly() {
        let (_t, _pg, _col, e) = engine().await;
        index(&e, "/a.txt", "apple banana cherry fruit salad").await;
        index(&e, "/b.txt", "apple banana cherry fruit bowl").await;
        index(&e, "/c.txt", "completely different zebra topic").await;
        let mut base = SearchRequest::new("apple fruit");
        base.limit = 3;
        let h0 = e.search(&base).await.unwrap();
        let mut same = SearchRequest::new("apple fruit");
        same.limit = 3;
        same.mmr_lambda = 0.0;
        let h_same = e.search(&same).await.unwrap();
        assert_eq!(
            h0.iter().map(|h| h.chunk_id).collect::<Vec<_>>(),
            h_same.iter().map(|h| h.chunk_id).collect::<Vec<_>>()
        );
        // mmr_lambda=1 → pure relevance → same order again
        same.mmr_lambda = 1.0;
        let h1 = e.search(&same).await.unwrap();
        assert_eq!(
            h0.iter().map(|h| h.chunk_id).collect::<Vec<_>>(),
            h1.iter().map(|h| h.chunk_id).collect::<Vec<_>>()
        );
        // lambda=0.5 runs the diversification path — order must still be
        // deterministic across calls
        same.mmr_lambda = 0.5;
        let a = e.search(&same).await.unwrap();
        let b = e.search(&same).await.unwrap();
        assert_eq!(
            a.iter().map(|h| h.chunk_id).collect::<Vec<_>>(),
            b.iter().map(|h| h.chunk_id).collect::<Vec<_>>()
        );
        assert!(!a.is_empty());
    }

    #[tokio::test]
    async fn prf_expands_and_merges_deterministically() {
        let (_t, _pg, _col, e) = engine().await;
        index(
            &e,
            "/a.txt",
            "photosynthesis chlorophyll sunlight leaves energy",
        )
        .await;
        index(
            &e,
            "/b.txt",
            "chlorophyll absorption spectrum green pigment",
        )
        .await;
        index(&e, "/c.txt", "unrelated database index b-tree").await;
        let mut req = SearchRequest::new("photosynthesis");
        req.limit = 3;
        req.expand = Some("prf".into());
        let h1 = e.search(&req).await.unwrap();
        let h2 = e.search(&req).await.unwrap();
        assert_eq!(
            h1.iter().map(|h| h.chunk_id).collect::<Vec<_>>(),
            h2.iter().map(|h| h.chunk_id).collect::<Vec<_>>()
        );
        assert!(!h1.is_empty());
        // expansion pulled in related vocabulary → chlorophyll doc reachable
        let expanded = super::prf_expand("photosynthesis", &h1);
        assert!(expanded.len() > "photosynthesis".len(), "{expanded}");
    }

    #[test]
    fn prf_expand_caps_terms() {
        let hits: Vec<ragnarok_core::SearchHit> = vec![];
        // no hits → query unchanged
        assert_eq!(super::prf_expand("q", &hits), "q");
    }
}

#[cfg(test)]
mod boost_tests {
    use super::tests::*;
    use ragnarok_core::SearchRequest;

    /// Literal wording wins: a chunk containing the query terms
    /// verbatim outranks one that only overlaps loosely.
    #[tokio::test]
    async fn literal_match_boost_prefers_exact_wording() {
        let (_t, _pg, _col, e) = engine().await;
        index(&e, "/exact.txt", "Wartungsvertrag Sensorik SHM-31 Laufzeit").await;
        index(&e, "/loose.txt", "Instandhaltung Vereinbarung Zeitraum").await;

        let mut req = SearchRequest::new("Wartungsvertrag SHM-31");
        req.limit = 2;
        req.exact_boost = 0.0;
        let plain = e.search(&req).await.unwrap();

        let mut req = SearchRequest::new("Wartungsvertrag SHM-31");
        req.limit = 2;
        let boosted = e.search(&req).await.unwrap();

        let exact = boosted.iter().find(|h| h.path == "/exact.txt").unwrap();
        let base = plain.iter().find(|h| h.path == "/exact.txt").unwrap();
        assert!(exact.score > base.score, "boost must raise the score");
        assert_eq!(boosted[0].path, "/exact.txt");
    }

    /// `exact_boost = 0` leaves both score and order untouched.
    #[tokio::test]
    async fn boost_zero_is_identical() {
        let (_t, _pg, _col, e) = engine().await;
        index(&e, "/a.txt", "alpha beta gamma").await;
        index(&e, "/b.txt", "alpha beta delta").await;
        let mut req = SearchRequest::new("alpha beta");
        req.limit = 2;
        req.exact_boost = 0.0;
        let a = e.search(&req).await.unwrap();
        req.exact_boost = -1.0; // treated as disabled
        let b = e.search(&req).await.unwrap();
        let pa: Vec<_> = a.iter().map(|h| (h.path.clone(), h.score)).collect();
        let pb: Vec<_> = b.iter().map(|h| (h.path.clone(), h.score)).collect();
        assert_eq!(pa, pb);
    }
}

#[cfg(test)]
mod lexical_tests {
    use super::tests::*;
    use ragnarok_core::SearchRequest;

    /// mode=lexical skips the embedder entirely and reads the BM25
    /// channel directly (R1.2/R1.3 production path).
    #[tokio::test]
    async fn lexical_mode_matches_keywords() {
        let (_t, _pg, _col, e) = engine().await;
        index(
            &e,
            "/invoice.txt",
            "Rechnung RE-2026-084 Zahlungsziel 14 Tage",
        )
        .await;
        index(
            &e,
            "/manual.txt",
            "Bedienungsanleitung Kapitel Sensorkalibrierung",
        )
        .await;

        let mut req = SearchRequest::new("RE-2026-084");
        req.mode = Some("lexical".into());
        req.limit = 5;
        let hits = e.search(&req).await.unwrap();
        assert_eq!(hits.len(), 1, "expected only the invoice doc: {hits:?}");
        assert_eq!(hits[0].path, "/invoice.txt");
    }

    /// BM25 is an OR-scored channel, not AND: a partial match still
    /// returns, just ranked below docs covering more query terms.
    /// (Replaces the tsvector AND-semantics test — R1.2 channel.)
    #[tokio::test]
    async fn lexical_partial_match_ranks_below_full() {
        let (_t, _pg, _col, e) = engine().await;
        index(&e, "/both.txt", "alpha und beta zusammen").await;
        index(&e, "/only-one.txt", "nur alpha allein hier").await;

        let mut req = SearchRequest::new("alpha beta");
        req.mode = Some("lexical".into());
        req.limit = 5;
        let hits = e.search(&req).await.unwrap();
        assert_eq!(hits.len(), 2, "partial match still returns: {hits:?}");
        assert_eq!(hits[0].path, "/both.txt");
        assert!(hits[0].score > hits[1].score);
    }
}

#[cfg(test)]
mod bm25_channel_tests {
    use super::tests::*;
    use super::*;
    use ragnarok_core::SearchRequest;

    /// Exact-term retrieval (R1.2 acceptance): a rare meaningless token
    /// that dense embeddings handle poorly must surface its chunk via
    /// the BM25 channel — both in pure lexical mode and fused into
    /// hybrid results ahead of the dense-only neighbour.
    #[tokio::test]
    async fn exact_term_ranks_first() {
        let (_t, _pg, _col, e) = engine().await;
        index(
            &e,
            "/with-token.txt",
            "quarterly report summary xbc-2049 attached",
        )
        .await;
        index(
            &e,
            "/without-token.txt",
            "quarterly report summary generic filler text",
        )
        .await;

        // pure lexical: only the token-bearing doc can match at all
        let mut req = SearchRequest::new("xbc-2049");
        req.mode = Some("lexical".into());
        req.limit = 5;
        let hits = e.search(&req).await.unwrap();
        assert_eq!(hits.len(), 1, "lexical: {hits:?}");
        assert_eq!(hits[0].path, "/with-token.txt");

        // fused: the BM25 list puts the token doc first even when the
        // dense channel ranks the generic doc ahead
        let mut req = SearchRequest::new("xbc-2049");
        req.limit = 2;
        req.dense_candidates = Some(8);
        req.fts_candidates = Some(8);
        let hits = e.search(&req).await.unwrap();
        assert_eq!(hits[0].path, "/with-token.txt", "fused: {hits:?}");
    }

    /// Upgrade path (R1.2 acceptance): a collection created before the
    /// BM25 channel existed — dense named vector only, no sparse config
    /// — gains the `bm25` sparse vector at engine open and serves
    /// lexical queries immediately after.
    #[tokio::test]
    async fn pre_r1_2_collection_gains_bm25_vector() {
        let dir = tempfile::tempdir().unwrap();
        let pg = ragnarok_testsupport::postgres()
            .await
            .database("bm25upgrade")
            .await
            .unwrap();
        let q = ragnarok_testsupport::qdrant().await;
        let col = q.reserve("bm25upgrade");

        // simulate a pre-R1.2 collection: dense-only named vector, no
        // sparse_vectors_config at all
        let resp = reqwest::Client::new()
            .put(format!("{}/collections/{}", col.rest_url(), col.name()))
            .json(&serde_json::json!({
                "vectors": {
                    "dense": {"size": 1024, "distance": "Cosine"}
                }
            }))
            .send()
            .await
            .unwrap();
        assert!(resp.status().is_success(), "create: {}", resp.status());

        let meta = Arc::new(MetadataStore::connect(pg.url(), 4).await.unwrap());
        let e = SearchEngine::open(
            dir.path(),
            meta,
            Arc::new(ragnarok_inference::HashingEmbedder::default()),
            1024,
            &qdrant_config(&col),
            Default::default(),
            Default::default(),
            false,
        )
        .await
        .unwrap();

        // the sparse vector now exists — index + lexical query works
        index(&e, "/upgraded.txt", "migration checksum a1b2c3 verified").await;
        let mut req = SearchRequest::new("a1b2c3");
        req.mode = Some("lexical".into());
        req.limit = 5;
        let hits = e.search(&req).await.unwrap();
        assert_eq!(hits.len(), 1, "post-upgrade lexical: {hits:?}");
        assert_eq!(hits[0].path, "/upgraded.txt");
    }

    fn fulltext_retrieval() -> RetrievalConfig {
        RetrievalConfig {
            bm25: ragnarok_core::config::Bm25Config {
                flavor: Bm25Flavor::Fulltext,
                ..Default::default()
            },
            ..Default::default()
        }
    }

    /// R1.3 acceptance: the `fulltext` flavor ensures the `text` payload
    /// index at open, duplicates chunk text into point payloads, and
    /// serves lexical queries — including Snowball stemming, which the
    /// app-side sparse channel does not do.
    #[tokio::test]
    async fn fulltext_flavor_serves_lexical_and_stems() {
        let (_t, _pg, col, e) = engine_with(fulltext_retrieval()).await;

        // the text payload index exists on the collection
        let info: serde_json::Value = reqwest::Client::new()
            .get(format!("{}/collections/{}", col.rest_url(), col.name()))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert!(
            info["result"]["payload_schema"]["text"].is_object(),
            "payload_schema: {}",
            info["result"]["payload_schema"]
        );

        index(
            &e,
            "/running.txt",
            "the nightly migration is running smoothly again",
        )
        .await;
        index(&e, "/static.txt", "a static configuration reference").await;

        // exact term
        let mut req = SearchRequest::new("migration");
        req.mode = Some("lexical".into());
        req.limit = 5;
        let hits = e.search(&req).await.unwrap();
        assert_eq!(hits.len(), 1, "lexical: {hits:?}");
        assert_eq!(hits[0].path, "/running.txt");

        // stemming: english snowball reduces "running"→"run", so the
        // bare stem matches (the sparse channel has no stemmer)
        let mut req = SearchRequest::new("run");
        req.mode = Some("lexical".into());
        req.limit = 5;
        let hits = e.search(&req).await.unwrap();
        assert_eq!(hits.len(), 1, "stemmed lexical: {hits:?}");
        assert_eq!(hits[0].path, "/running.txt");
    }

    /// R1.3 acceptance: the active flavor is recorded in
    /// `runtime_settings` at first open; reopening with a different
    /// flavor refuses with a reindex instruction (points carry only one
    /// lexical representation).
    #[tokio::test]
    async fn flavor_switch_requires_reindex() {
        let (t, pg, col, e) = engine().await;
        assert_eq!(
            e.meta
                .get_setting("bm25_flavor_active")
                .await
                .unwrap()
                .as_deref(),
            Some("sparse")
        );
        drop(e);

        let meta = Arc::new(MetadataStore::connect(pg.url(), 4).await.unwrap());
        let err = SearchEngine::open(
            t.path(),
            meta,
            Arc::new(ragnarok_inference::HashingEmbedder::default()),
            1024,
            &qdrant_config(&col),
            fulltext_retrieval(),
            Default::default(),
            false,
        )
        .await
        .err()
        .expect("flavor switch must refuse to boot");
        let msg = err.to_string();
        assert!(msg.contains("bm25 flavor changed"), "{msg}");
        assert!(msg.contains("reindex"), "{msg}");

        // same flavor still opens fine
        let meta = Arc::new(MetadataStore::connect(pg.url(), 4).await.unwrap());
        SearchEngine::open(
            t.path(),
            meta,
            Arc::new(ragnarok_inference::HashingEmbedder::default()),
            1024,
            &qdrant_config(&col),
            Default::default(),
            Default::default(),
            false,
        )
        .await
        .unwrap();
    }
}

#[cfg(test)]
mod fusion_channel_tests {
    use super::tests::*;
    use super::*;
    use ragnarok_core::SearchRequest;

    fn paths(hits: &[SearchHit]) -> Vec<String> {
        hits.iter().map(|h| h.path.clone()).collect()
    }

    /// R1.4: a zero channel weight must behave exactly like disabling
    /// that channel's fetch — and `dense_weight = 0` must reduce the
    /// pipeline to pure BM25 order.
    #[tokio::test]
    async fn weight_zero_disables_channel() {
        let (_t, _pg, _col, e) = engine().await;
        index(&e, "/a.txt", "alpha beta gamma shared terms here").await;
        index(&e, "/b.txt", "alpha delta epsilon zeta terms").await;
        index(&e, "/c.txt", "unrelated omega sigma theta iota").await;

        let mut req = SearchRequest::new("alpha beta");
        req.limit = 3;
        req.exact_boost = 0.0; // isolate fusion order from the literal-match stage

        // bm25_weight = 0 ≡ fts_candidates = 0 (dense-only fusion)
        let mut w0 = req.clone();
        w0.bm25_weight = Some(0.0);
        let mut f0 = req.clone();
        f0.fts_candidates = Some(0);
        assert_eq!(
            paths(&e.search(&w0).await.unwrap()),
            paths(&e.search(&f0).await.unwrap()),
            "bm25_weight=0 must equal disabling the fts channel"
        );

        // dense_weight = 0 ≡ pure BM25 channel order
        let mut dw = req.clone();
        dw.dense_weight = Some(0.0);
        let mut lex = SearchRequest::new("alpha beta");
        lex.mode = Some("lexical".into());
        lex.limit = 3;
        assert_eq!(
            paths(&e.search(&dw).await.unwrap()),
            paths(&e.search(&lex).await.unwrap()),
            "dense_weight=0 must equal lexical-mode order"
        );

        // both weights 0 → loud error, not an empty result
        let mut none = req.clone();
        none.dense_weight = Some(0.0);
        none.bm25_weight = Some(0.0);
        let err = e.search(&none).await.expect_err("must fail");
        assert!(err.to_string().contains("weights are 0"), "{err}");
    }

    /// R1.4: request-level weight overrides demonstrably change the fused
    /// scores — same candidate set, different fusion math.
    #[tokio::test]
    async fn weight_override_changes_fused_scores() {
        let (_t, _pg, _col, e) = engine().await;
        index(&e, "/a.txt", "alpha beta gamma shared terms").await;
        index(&e, "/b.txt", "alpha delta epsilon zeta terms").await;

        let mut req = SearchRequest::new("alpha beta");
        req.limit = 5;
        let base = e.raw_candidates(&req).await.unwrap();
        let mut boosted = req.clone();
        boosted.bm25_weight = Some(8.0);
        boosted.dense_weight = Some(0.25);
        let over = e.raw_candidates(&boosted).await.unwrap();

        assert_eq!(base.len(), over.len());
        let changed = base
            .iter()
            .zip(over.iter())
            .any(|(a, b)| (a.score - b.score).abs() > 1e-6);
        assert!(changed, "weight override must change fused scores");
    }

    /// R1.4 fault injection: deleting the `bm25` named vector kills the
    /// lexical channel — the search must degrade to dense-only results
    /// instead of failing (same fallback philosophy as rerank).
    #[tokio::test]
    async fn bm25_channel_failure_degrades() {
        let (_t, _pg, col, e) = engine().await;
        index(&e, "/a.txt", "alpha beta gamma shared terms").await;
        index(&e, "/b.txt", "alpha delta epsilon zeta terms").await;
        index(&e, "/c.txt", "xbc-2049 rare token document").await;

        let mut req = SearchRequest::new("alpha beta");
        req.limit = 3;
        req.exact_boost = 0.0;
        // expected post-failure result: dense-only fusion
        let mut dense_only = req.clone();
        dense_only.fts_candidates = Some(0);
        let expected = paths(&e.search(&dense_only).await.unwrap());
        assert!(!expected.is_empty());

        // kill the channel: delete the bm25 named vector server-side
        let resp = reqwest::Client::new()
            .delete(format!(
                "{}/collections/{}/vectors/bm25",
                col.rest_url(),
                col.name()
            ))
            .send()
            .await
            .unwrap();
        assert!(
            resp.status().is_success(),
            "delete vector: {}",
            resp.status()
        );

        let after = e.search(&req).await.unwrap();
        assert_eq!(
            paths(&after),
            expected,
            "degraded search must equal dense-only results"
        );
    }
}

/// R1.7 — BM25 IDF refresh: rewrites stored sparse vectors against a
/// fresh corpus-stats snapshot, checkpoints to `runtime_settings`, and
/// resumes interrupted runs.
#[cfg(test)]
mod bm25_refresh_tests {
    use super::tests::*;
    use super::*;
    use ragnarok_core::{document_id, DocType, SourceId};
    use tokio_util::sync::CancellationToken;

    fn sparse_retrieval() -> RetrievalConfig {
        RetrievalConfig::default()
    }

    async fn chunk_ids(e: &SearchEngine) -> Vec<ChunkId> {
        e.meta
            .bm25_chunks_page("", 10_000)
            .await
            .unwrap()
            .into_iter()
            .map(|(id, _)| id)
            .collect()
    }

    async fn stored_zebra_weight(e: &SearchEngine, ids: &[ChunkId]) -> Vec<f32> {
        let zebra = bm25::term_index("zebra");
        e.vectors
            .bm25_vectors(ids)
            .await
            .unwrap()
            .into_iter()
            .filter_map(|(_, v)| v.into_iter().find(|(i, _)| *i == zebra).map(|(_, w)| w))
            .collect()
    }

    /// [`engine_with`] but with a caller-supplied embedder — the
    /// no-inference assertion needs a counting wrapper.
    async fn engine_with_embedder(
        embedder: Arc<dyn ragnarok_inference::Embedder>,
        retrieval: RetrievalConfig,
    ) -> (
        tempfile::TempDir,
        ragnarok_testsupport::PgTestDb,
        ragnarok_testsupport::QdrantTestCollection,
        Arc<SearchEngine>,
    ) {
        let dir = tempfile::tempdir().unwrap();
        let pg = ragnarok_testsupport::postgres()
            .await
            .database("engine")
            .await
            .unwrap();
        let q = ragnarok_testsupport::qdrant().await;
        let col = q.reserve("engine");
        let meta = Arc::new(MetadataStore::connect(pg.url(), 4).await.unwrap());
        let e = SearchEngine::open(
            dir.path(),
            meta,
            embedder,
            1024,
            &qdrant_config(&col),
            retrieval,
            Default::default(),
            false,
        )
        .await
        .unwrap();
        (dir, pg, col, e)
    }

    /// Embedder wrapper counting `embed` calls — proves the refresh
    /// path never touches inference.
    struct CountingEmbedder {
        inner: ragnarok_inference::HashingEmbedder,
        calls: std::sync::atomic::AtomicUsize,
    }

    #[async_trait::async_trait]
    impl ragnarok_inference::Embedder for CountingEmbedder {
        fn name(&self) -> &'static str {
            "hashing"
        }
        fn dense_dim(&self) -> usize {
            1024
        }
        async fn embed(&self, text: &str) -> Result<EmbeddingOutput> {
            self.calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            self.inner.embed(text).await
        }
    }

    /// Stale IDF baked at index time is rewritten by a refresh pass;
    /// the checkpoint lands in `runtime_settings` as `done`.
    #[tokio::test]
    async fn refresh_rewrites_vectors_when_idf_drifts() {
        let (_t, _pg, _col, e) = engine_with(sparse_retrieval()).await;
        index(&e, "/a.txt", "zebra quorum refresh alpha").await;
        index(&e, "/b.txt", "zebra beta gamma delta").await;
        index(&e, "/c.txt", "unrelated mango content").await;
        let ids = chunk_ids(&e).await;
        assert_eq!(ids.len(), 3);

        // sentinel-corrupt every stored vector, then refresh
        let bogus = vec![(bm25::term_index("zebra"), 999.0f32)];
        e.vectors
            .update_bm25_vectors(
                &ids.iter()
                    .map(|id| (*id, bogus.clone()))
                    .collect::<Vec<_>>(),
            )
            .await
            .unwrap();
        assert!(stored_zebra_weight(&e, &ids)
            .await
            .iter()
            .all(|w| *w == 999.0));

        let cancel = CancellationToken::new();
        let outcome = e.bm25_refresh(2, &cancel, &|_, _| {}).await.unwrap();
        assert!(outcome.applicable);
        assert!(!outcome.resumed);
        assert_eq!(outcome.chunks_processed, 3);
        assert_eq!(outcome.total_chunks, 3);

        let weights = stored_zebra_weight(&e, &ids).await;
        assert_eq!(weights.len(), 2, "only zebra-bearing chunks carry the term");
        assert!(weights.iter().all(|w| *w > 0.0 && *w < 100.0));

        let raw = e.meta.get_setting(BM25_REFRESH_KEY).await.unwrap().unwrap();
        let st: Bm25RefreshState = serde_json::from_str(&raw).unwrap();
        assert_eq!(st.status, "done");
        assert_eq!(st.chunks_processed, 3);
        assert_eq!(st.corpus_chunks_at_completion, 3);
    }

    /// A predecessor checkpoint left `running` resumes from its cursor
    /// instead of restarting at the corpus head.
    #[tokio::test]
    async fn refresh_resumes_from_running_checkpoint() {
        let (_t, _pg, _col, e) = engine_with(sparse_retrieval()).await;
        index(&e, "/a.txt", "resume alpha one").await;
        index(&e, "/b.txt", "resume beta two").await;
        index(&e, "/c.txt", "resume gamma three").await;

        // fake an interrupted run: cursor sits on the smallest chunk id,
        // so the refresh must process only the remaining two
        let first = e
            .meta
            .bm25_chunks_page("", 1)
            .await
            .unwrap()
            .into_iter()
            .next()
            .unwrap()
            .0;
        let prior = Bm25RefreshState {
            status: "running".into(),
            last_chunk_id: first.to_string(),
            started_at: chrono::Utc::now().to_rfc3339(),
            completed_at: None,
            chunks_processed: 1,
            total_chunks: 3,
            duration_ms: 0,
            corpus_chunks_at_completion: 0,
            error: None,
        };
        e.meta
            .set_setting(BM25_REFRESH_KEY, &serde_json::to_string(&prior).unwrap())
            .await
            .unwrap();

        let cancel = CancellationToken::new();
        let outcome = e.bm25_refresh(10, &cancel, &|_, _| {}).await.unwrap();
        assert!(outcome.resumed);
        assert_eq!(
            outcome.chunks_processed, 3,
            "cursor chunk counted as already done"
        );
        assert_eq!(outcome.total_chunks, 3);
    }

    /// A real interrupted run — cancel fires mid-pass from the progress
    /// callback — leaves a `running` checkpoint the next invocation
    /// resumes from, without reprocessing finished chunks.
    #[tokio::test]
    async fn refresh_cancel_mid_run_then_resumes() {
        let (_t, _pg, _col, e) = engine_with(sparse_retrieval()).await;
        index(&e, "/a.txt", "midrun alpha one").await;
        index(&e, "/b.txt", "midrun beta two").await;
        index(&e, "/c.txt", "midrun gamma three").await;
        index(&e, "/d.txt", "midrun delta four").await;

        // batch_size=1 → one progress callback per chunk; cancel after
        // the second batch so two chunks are durably done
        let cancel = CancellationToken::new();
        let c2 = cancel.clone();
        let outcome = e
            .bm25_refresh(1, &cancel, &move |done, _| {
                if done >= 2 {
                    c2.cancel();
                }
            })
            .await
            .unwrap();
        assert!(outcome.applicable);
        assert_eq!(outcome.chunks_processed, 2);
        let raw = e.meta.get_setting(BM25_REFRESH_KEY).await.unwrap().unwrap();
        let st: Bm25RefreshState = serde_json::from_str(&raw).unwrap();
        assert_eq!(st.status, "cancelled");
        assert_eq!(st.chunks_processed, 2);
        assert!(!st.last_chunk_id.is_empty());

        // resume: processes only the remaining two chunks
        let cancel2 = CancellationToken::new();
        let outcome2 = e.bm25_refresh(10, &cancel2, &|_, _| {}).await.unwrap();
        assert!(outcome2.resumed);
        assert_eq!(outcome2.chunks_processed, 4);
        let raw = e.meta.get_setting(BM25_REFRESH_KEY).await.unwrap().unwrap();
        let st: Bm25RefreshState = serde_json::from_str(&raw).unwrap();
        assert_eq!(st.status, "done");
        assert_eq!(st.chunks_processed, 4);
    }

    /// Index a document whose chunks carry byte-length-aligned masked
    /// embed_text (`Some`), mirroring the R3 dedup output.
    async fn index_masked_chunks(
        e: &SearchEngine,
        path: &str,
        specs: &[(&str, &str)],
    ) -> (DocumentId, Vec<ChunkId>) {
        let src = SourceId::from("s1");
        let doc = document_id(&src, path);
        let chunks: Vec<Chunk> = specs
            .iter()
            .enumerate()
            .map(|(i, (text, masked))| {
                assert_eq!(text.len(), masked.len());
                Chunk {
                    id: ragnarok_core::chunk_id(doc, i as u32),
                    document_id: doc,
                    chunk_index: i as u32,
                    page: 0,
                    bbox: None,
                    line_range: None,
                    text: (*text).into(),
                    token_count: text.split_whitespace().count(),
                    embed_text: Some((*masked).into()),
                }
            })
            .collect();
        let rec = DocumentRecord {
            id: doc,
            source_id: src,
            path: path.into(),
            hash: "h".into(),
            doc_type: DocType::Email,
            size: 100,
            modified: None,
            indexed_at: chrono::Utc::now(),
            chunk_count: chunks.len() as u32,
            metadata: Default::default(),
        };
        let texts: Vec<String> = chunks
            .iter()
            .map(|c| c.embed_source().unwrap_or_default().to_string())
            .collect();
        let triples = e.embedder.embed_batch(&texts).await.unwrap();
        e.index_document(&rec, &chunks, &triples, None)
            .await
            .unwrap();
        (doc, chunks.iter().map(|c| c.id).collect())
    }

    /// #62: refresh tokenizes persisted `lex_text` (masked input) —
    /// deduped quote terms never reappear in sparse vectors, and a
    /// fully-deduped chunk (no qdrant point) does not fail the pass.
    #[tokio::test]
    async fn refresh_uses_masked_lex_text_and_skips_fully_deduped() {
        let (_t, _pg, _col, e) = engine_with(sparse_retrieval()).await;
        let partial_text = "newterm maskedquote";
        let partial_masked = format!("newterm {}", " ".repeat("maskedquote".len()));
        let full_text = "fully quoted words";
        let full_masked = " ".repeat(full_text.len());
        let (_doc, ids) = index_masked_chunks(
            &e,
            "/reply.eml",
            &[(partial_text, &partial_masked), (full_text, &full_masked)],
        )
        .await;
        let (partial_id, full_id) = (ids[0], ids[1]);

        // only the partial chunk has a point; its vector uses masked terms
        let vecs = e
            .vectors
            .bm25_vectors(&[partial_id, full_id])
            .await
            .unwrap();
        assert_eq!(vecs.len(), 1, "fully-deduped chunk has no point");
        assert_eq!(vecs[0].0, partial_id);
        let has = |id: ChunkId, term: &str| -> bool {
            vecs.iter()
                .any(|(cid, v)| *cid == id && v.iter().any(|(i, _)| *i == bm25::term_index(term)))
        };
        assert!(has(partial_id, "newterm"));
        assert!(!has(partial_id, "maskedquote"), "quote term leaked");

        // corrupt the stored vector, then refresh
        let bogus = vec![(bm25::term_index("newterm"), 999.0f32)];
        e.vectors
            .update_bm25_vectors(&[(partial_id, bogus)])
            .await
            .unwrap();
        let cancel = CancellationToken::new();
        let outcome = e.bm25_refresh(10, &cancel, &|_, _| {}).await.unwrap();
        assert!(outcome.applicable);
        assert_eq!(outcome.chunks_processed, 2, "both rows advanced");
        assert_eq!(outcome.total_chunks, 2);

        let vecs = e
            .vectors
            .bm25_vectors(&[partial_id, full_id])
            .await
            .unwrap();
        assert_eq!(vecs.len(), 1);
        let pairs = &vecs[0].1;
        let weight = |term: &str| -> Option<f32> {
            let idx = bm25::term_index(term);
            pairs.iter().find(|(i, _)| *i == idx).map(|(_, w)| *w)
        };
        assert!(
            weight("newterm").is_some_and(|w| w > 0.0 && w < 100.0),
            "refresh rewrote the partial chunk"
        );
        assert!(
            weight("maskedquote").is_none(),
            "refresh reintroduced deduped quote terms"
        );
        // stats describe masked lexical input only
        let stats = e
            .meta
            .bm25_stats(&["newterm".into(), "maskedquote".into(), "fully".into()])
            .await
            .unwrap();
        assert_eq!(stats.df["newterm"], 1);
        assert_eq!(stats.df.get("maskedquote").copied().unwrap_or(0), 0);
        assert_eq!(stats.df.get("fully").copied().unwrap_or(0), 0);
    }

    /// #72: `lex_text` earns its storage only when it differs from
    /// display text — ordinary chunks must persist NULL (reads
    /// COALESCE to `text`), partially masked chunks the masked input,
    /// fully-deduped chunks the empty-string marker. Corpus stats must
    /// be identical either way.
    #[tokio::test]
    async fn lex_text_null_unless_masked() {
        let (_t, pg, _col, e) = engine_with(sparse_retrieval()).await;
        let src = SourceId::from("s1");
        let doc = document_id(&src, "/mixed.eml");
        let plain = "plainwords alpha beta";
        let part_text = "newterm maskedquote";
        let part_masked = format!("newterm {}", " ".repeat("maskedquote".len()));
        let full_text = "fully quoted words";
        let full_masked = " ".repeat(full_text.len());
        let specs: Vec<(&str, Option<String>)> = vec![
            (plain, None),
            (part_text, Some(part_masked.clone())),
            (full_text, Some(full_masked)),
        ];
        let chunks: Vec<Chunk> = specs
            .iter()
            .enumerate()
            .map(|(i, (text, embed))| Chunk {
                id: ragnarok_core::chunk_id(doc, i as u32),
                document_id: doc,
                chunk_index: i as u32,
                page: 0,
                bbox: None,
                line_range: None,
                text: (*text).into(),
                token_count: text.split_whitespace().count(),
                embed_text: embed.clone(),
            })
            .collect();
        let rec = DocumentRecord {
            id: doc,
            source_id: src,
            path: "/mixed.eml".into(),
            hash: "h".into(),
            doc_type: DocType::Email,
            size: 100,
            modified: None,
            indexed_at: chrono::Utc::now(),
            chunk_count: chunks.len() as u32,
            metadata: Default::default(),
        };
        let texts: Vec<String> = chunks
            .iter()
            .map(|c| c.embed_source().unwrap_or_default().to_string())
            .collect();
        let triples = e.embedder.embed_batch(&texts).await.unwrap();
        e.index_document(&rec, &chunks, &triples, None)
            .await
            .unwrap();

        let client = pg.connect().await.unwrap();
        let rows = client
            .query(
                "SELECT chunk_index, lex_text FROM chunks
                 WHERE document_id=$1 ORDER BY chunk_index",
                &[&doc.to_string()],
            )
            .await
            .unwrap();
        assert_eq!(rows.len(), 3);
        let lex_at = |i: i32| -> Option<String> {
            rows.iter()
                .find(|r| r.get::<usize, i32>(0usize) == i)
                .map(|r| r.get(1usize))
                .unwrap()
        };
        assert_eq!(lex_at(0), None, "ordinary chunk must store NULL");
        assert_eq!(
            lex_at(1).as_deref(),
            Some(part_masked.as_str()),
            "partially masked chunk keeps the masked input"
        );
        assert_eq!(
            lex_at(2).as_deref(),
            Some(""),
            "fully-deduped chunk keeps the empty-string marker"
        );

        // stats are unaffected: ordinary chunk terms count (via
        // COALESCE), masked-out terms do not
        let stats = e
            .meta
            .bm25_stats(&["plainwords".into(), "newterm".into(), "maskedquote".into()])
            .await
            .unwrap();
        assert_eq!(stats.df["plainwords"], 1);
        assert_eq!(stats.df["newterm"], 1);
        assert_eq!(stats.df.get("maskedquote").copied().unwrap_or(0), 0);
        drop(client);
    }

    /// #62 upgrade path (schema v7): a database migrated only to v5
    /// holding a deduped email chunk gets its carrier stamped stale by
    /// migration v7; the prescribed `only_stale` reindex rewrites
    /// `lex_text`, and `bm25_refresh` never reintroduces quoted terms.
    #[tokio::test]
    async fn pre_v6_dedup_carrier_is_stale_and_refresh_stays_masked() {
        // --- v5-shaped database: one dedup carrier + one plain email --
        let pg = ragnarok_testsupport::postgres()
            .await
            .database("lexup")
            .await
            .unwrap();
        let mut client = pg.connect().await.unwrap();
        for (v, sql) in crate::pgmigrate::MIGRATIONS.iter().filter(|(v, _)| *v <= 5) {
            let tx = client.build_transaction().start().await.unwrap();
            tx.batch_execute(sql).await.unwrap();
            tx.execute("INSERT INTO _schema_migrations(version) VALUES ($1)", &[v])
                .await
                .unwrap();
            tx.commit().await.unwrap();
        }
        let src = SourceId::from("s1");
        let carrier = document_id(&src, "/carrier.eml");
        let plain = document_id(&src, "/plain.eml");
        let now = chrono::Utc::now().timestamp();
        for (id, path, text) in [
            (&carrier, "/carrier.eml", "newterm quotedsecret tail"),
            (&plain, "/plain.eml", "plaindoc alpha beta"),
        ] {
            client
                .execute(
                    "INSERT INTO documents(id, source_id, path, hash, doc_type,
                        size, indexed_at, chunk_count, metadata)
                     VALUES($1,'s1',$2,'h','email',100,$3,1,
                        '{\"dedup.scheme\":\"dedup_v1\",\"embedder\":\"hashing\"}'::jsonb)",
                    &[&id.to_string(), &path, &now],
                )
                .await
                .unwrap();
            client
                .execute(
                    "INSERT INTO chunks(id, document_id, chunk_index, page,
                        text, token_count)
                     VALUES($1,$2,0,0,$3,3)",
                    &[&format!("chunk-{path}"), &id.to_string(), &text],
                )
                .await
                .unwrap();
        }
        client
            .execute(
                "INSERT INTO dedup_paragraphs(hash, scheme, owner_doc_id,
                    first_seen_at) VALUES('h1','dedup_v1','owner-doc',$1)",
                &[&now],
            )
            .await
            .unwrap();
        client
            .execute(
                "INSERT INTO dedup_refs(doc_id, para_hash) VALUES($1,'h1')",
                &[&carrier.to_string()],
            )
            .await
            .unwrap();
        drop(client);

        // --- open the engine: migrations 6+7 apply on connect ---------
        let dir = tempfile::tempdir().unwrap();
        let q = ragnarok_testsupport::qdrant().await;
        let col = q.reserve("lexup");
        let meta = Arc::new(MetadataStore::connect(pg.url(), 4).await.unwrap());
        let e = SearchEngine::open(
            dir.path(),
            meta,
            Arc::new(ragnarok_inference::HashingEmbedder::default()),
            1024,
            &qdrant_config(&col),
            sparse_retrieval(),
            Default::default(),
            // dedup enabled live: the scheme-stamped fixtures are
            // policy-fresh, so only the lex_input_v marker can flag
            true,
        )
        .await
        .unwrap();

        // migration v7 stamped exactly the pre-v6 dedup carrier
        let m = e.meta.get_document(carrier).await.unwrap().unwrap();
        assert_eq!(
            m.metadata
                .get(crate::staleness::LEX_INPUT_V_META_KEY)
                .map(String::as_str),
            Some(crate::staleness::LEX_INPUT_V_STALE)
        );
        assert!(!e
            .meta
            .get_document(plain)
            .await
            .unwrap()
            .unwrap()
            .metadata
            .contains_key(crate::staleness::LEX_INPUT_V_META_KEY));

        // the staleness report flags the carrier (Dedup dimension) —
        // `only_stale` reindex is the prescribed recovery; the plain
        // email stays fresh on every dimension
        let report = e.staleness_report().await.unwrap();
        let stale = report.docs.iter().find(|d| d.id == carrier).unwrap();
        assert!(stale
            .dimensions
            .contains(&crate::staleness::StaleDimension::Dedup));
        assert!(!report.docs.iter().any(|d| d.id == plain));

        // --- recovery: reindex rewrites chunks with masked lex_text --
        // (store-level equivalent of the pipeline rewrite — same masked
        // embed_text, fresh metadata; upsert replaces metadata so the
        // stamp clears itself)
        let text = "newterm quotedsecret tail";
        let masked = format!("newterm{}tail", " ".repeat(14));
        assert_eq!(text.len(), masked.len());
        let (_d, ids) = index_masked_chunks(&e, "/carrier.eml", &[(text, &masked)]).await;
        let rec = e.meta.get_document(carrier).await.unwrap().unwrap();
        assert!(!rec
            .metadata
            .contains_key(crate::staleness::LEX_INPUT_V_META_KEY));
        let page = e.meta.bm25_chunks_page("", 100).await.unwrap();
        let lex = page
            .iter()
            .find(|(id, _)| *id == ids[0])
            .map(|(_, t)| t.clone())
            .unwrap();
        assert_eq!(lex, masked, "persisted lexical input must be masked");

        // corrupt the stored vector, then refresh — quoted terms must
        // not re-enter through lex_text
        let bogus = vec![(bm25::term_index("quotedsecret"), 999.0f32)];
        e.vectors
            .update_bm25_vectors(&[(ids[0], bogus)])
            .await
            .unwrap();
        let cancel = CancellationToken::new();
        let outcome = e.bm25_refresh(10, &cancel, &|_, _| {}).await.unwrap();
        assert!(outcome.applicable);
        let vecs = e.vectors.bm25_vectors(&ids).await.unwrap();
        assert_eq!(vecs.len(), 1);
        assert!(
            !vecs[0]
                .1
                .iter()
                .any(|(i, _)| *i == bm25::term_index("quotedsecret")),
            "refresh reintroduced deduped quote terms"
        );
        let stats = e
            .meta
            .bm25_stats(&["quotedsecret".into(), "newterm".into()])
            .await
            .unwrap();
        assert_eq!(stats.df.get("quotedsecret").copied().unwrap_or(0), 0);
        assert_eq!(stats.df["newterm"], 1);
    }

    /// #62: a point deleted concurrently (present in postgres, gone
    /// from qdrant) must not abort the refresh batch — surviving
    /// points still get updated.
    #[tokio::test]
    async fn refresh_tolerates_point_deleted_mid_pass() {
        let (_t, _pg, _col, e) = engine_with(sparse_retrieval()).await;
        let a = index(&e, "/a.txt", "zebra alpha keepme").await;
        let b = index(&e, "/b.txt", "zebra beta deletedpoint").await;
        let ida = ragnarok_core::chunk_id(a, 0);
        let idb = ragnarok_core::chunk_id(b, 0);
        // corrupt a so we can prove the refresh updated it
        let bogus = vec![(bm25::term_index("zebra"), 999.0f32)];
        e.vectors
            .update_bm25_vectors(&[(ida, bogus)])
            .await
            .unwrap();
        // simulate concurrent deletion of b's qdrant point (pg row stays)
        e.vectors.remove_many(&[idb]).await.unwrap();

        let cancel = CancellationToken::new();
        let outcome = e.bm25_refresh(10, &cancel, &|_, _| {}).await.unwrap();
        assert_eq!(outcome.chunks_processed, 2);
        let vecs = e.vectors.bm25_vectors(&[ida, idb]).await.unwrap();
        assert_eq!(vecs.len(), 1, "missing point skipped, not fatal");
        assert_eq!(vecs[0].0, ida);
        let zebra = bm25::term_index("zebra");
        let w = vecs[0]
            .1
            .iter()
            .find(|(i, _)| *i == zebra)
            .map(|(_, w)| *w)
            .expect("zebra weight");
        assert!(w > 0.0 && w < 100.0, "surviving point was rewritten");
    }

    /// Ingestion running concurrently with a refresh must not corrupt
    /// either side — spot-check: refresh completes, stats stay
    /// consistent, and a post-refresh query still answers.
    #[tokio::test]
    async fn refresh_tolerates_concurrent_ingest() {
        let (_t, _pg, _col, e) = engine_with(sparse_retrieval()).await;
        for i in 0..4 {
            index(
                &e,
                &format!("/pre{i}.txt"),
                &format!("preexisting doc number {i} alpha"),
            )
            .await;
        }
        let cancel = CancellationToken::new();
        let refresh = {
            let e = e.clone();
            let c = cancel.clone();
            tokio::spawn(async move { e.bm25_refresh(1, &c, &|_, _| {}).await })
        };
        // ingest while the refresh walks the corpus
        for i in 0..4 {
            index(
                &e,
                &format!("/during{i}.txt"),
                &format!("concurrent doc number {i} beta"),
            )
            .await;
        }
        let outcome = refresh.await.unwrap().unwrap();
        assert!(outcome.applicable);
        // stats must remain consistent: chunk_count tracks real chunks
        let stats = e.meta.bm25_stats_snapshot().await.unwrap();
        let real = e.meta.bm25_chunks_page("", 10_000).await.unwrap().len() as u64;
        assert_eq!(stats.chunk_count, real);
        let hits = e
            .search(&SearchRequest::new("concurrent beta"))
            .await
            .unwrap();
        assert!(!hits.is_empty());
    }

    /// The refresh path performs zero inference — only sparse-vector
    /// math over stored text.
    #[tokio::test]
    async fn refresh_invokes_no_inference() {
        let counter = Arc::new(CountingEmbedder {
            inner: ragnarok_inference::HashingEmbedder::default(),
            calls: std::sync::atomic::AtomicUsize::new(0),
        });
        let (_t, _pg, _col, e) = engine_with_embedder(counter.clone(), sparse_retrieval()).await;
        index(&e, "/a.txt", "counting alpha").await;
        index(&e, "/b.txt", "counting beta").await;
        let before = counter.calls.load(std::sync::atomic::Ordering::SeqCst);
        assert!(before > 0, "indexing itself must embed");

        let cancel = CancellationToken::new();
        let outcome = e.bm25_refresh(10, &cancel, &|_, _| {}).await.unwrap();
        assert!(outcome.applicable);
        assert_eq!(
            counter.calls.load(std::sync::atomic::Ordering::SeqCst),
            before,
            "refresh must not call the embedder"
        );
    }

    /// A terminal (`done`) checkpoint does NOT resume — the next run
    /// starts from the head.
    #[tokio::test]
    async fn refresh_done_checkpoint_starts_fresh() {
        let (_t, _pg, _col, e) = engine_with(sparse_retrieval()).await;
        index(&e, "/a.txt", "fresh alpha").await;
        index(&e, "/b.txt", "fresh beta").await;
        let cancel = CancellationToken::new();
        e.bm25_refresh(10, &cancel, &|_, _| {}).await.unwrap();
        let outcome = e.bm25_refresh(10, &cancel, &|_, _| {}).await.unwrap();
        assert!(!outcome.resumed);
        assert_eq!(outcome.chunks_processed, 2);
    }

    /// Cancellation flips the checkpoint to `cancelled` and returns Ok.
    #[tokio::test]
    async fn refresh_cancel_marks_state() {
        let (_t, _pg, _col, e) = engine_with(sparse_retrieval()).await;
        index(&e, "/a.txt", "cancel alpha").await;
        index(&e, "/b.txt", "cancel beta").await;
        let cancel = CancellationToken::new();
        cancel.cancel();
        let outcome = e.bm25_refresh(10, &cancel, &|_, _| {}).await.unwrap();
        assert!(outcome.applicable);
        assert_eq!(outcome.chunks_processed, 0);
        let raw = e.meta.get_setting(BM25_REFRESH_KEY).await.unwrap().unwrap();
        let st: Bm25RefreshState = serde_json::from_str(&raw).unwrap();
        assert_eq!(st.status, "cancelled");
    }

    /// The drift R1.7 exists to fix, demonstrated deterministically:
    /// identical chunk texts indexed while the corpus grows carry
    /// different baked-in IDF — BM25 idf rises with corpus size N, so
    /// the early doc's weight is *under*-stated relative to later
    /// identical docs. After a refresh all weights are equal. This is
    /// the closeout's frozen-vs-refreshed evidence.
    #[tokio::test]
    async fn identical_chunks_diverge_until_refresh() {
        let (_t, _pg, _col, e) = engine_with(sparse_retrieval()).await;
        let mut ids = Vec::new();
        // interleave: zebra doc, then corpus growth, repeat — each new
        // zebra doc is indexed against a larger corpus (higher idf)
        for i in 0..4 {
            let d = index(
                &e,
                &format!("/zebra{i}.txt"),
                "zebra identical payload token",
            )
            .await;
            let c = e
                .meta
                .chunks_for_document(d)
                .await
                .unwrap()
                .into_iter()
                .next()
                .unwrap()
                .id;
            ids.push(c);
            for j in 0..3 {
                index(
                    &e,
                    &format!("/filler{i}-{j}.txt"),
                    &format!("filler document {i} variant {j} lorem ipsum"),
                )
                .await;
            }
        }

        let before = stored_zebra_weight(&e, &ids).await;
        assert_eq!(before.len(), 4);
        // same text, different point-in-time stats → divergent weights;
        // the earliest doc is under-weighted (idf grows with N)
        assert_ne!(
            before[0], before[3],
            "stale weights must diverge: {before:?}"
        );
        assert!(
            before[0] < before[3],
            "early doc under-weighted: {before:?}"
        );

        let cancel = CancellationToken::new();
        e.bm25_refresh(50, &cancel, &|_, _| {}).await.unwrap();
        let after = stored_zebra_weight(&e, &ids).await;
        assert_eq!(after.len(), 4);
        for w in &after {
            assert_eq!(
                *w, after[0],
                "refreshed identical chunks must weigh identically"
            );
        }
        // the refreshed weight differs from at least the stale extremes —
        // proof the vectors were actually rewritten, not just equalized
        assert!(after[0] != before[0] || after[0] != before[3]);
    }

    /// The `fulltext` flavor has no app-side vectors to rewrite.
    #[tokio::test]
    async fn refresh_noop_on_fulltext_flavor() {
        let mut retrieval = sparse_retrieval();
        retrieval.bm25.flavor = Bm25Flavor::Fulltext;
        let (_t, _pg, _col, e) = engine_with(retrieval).await;
        index(&e, "/a.txt", "fulltext alpha").await;
        let cancel = CancellationToken::new();
        let outcome = e.bm25_refresh(10, &cancel, &|_, _| {}).await.unwrap();
        assert!(!outcome.applicable);
        assert_eq!(outcome.chunks_processed, 0);
    }
}

#[cfg(test)]
mod multivec_storage_tests {
    use super::tests::{engine, index, qdrant_config};
    use super::*;
    use ragnarok_core::config::MultivecConfig;
    use ragnarok_core::{chunk_id, SearchRequest};
    use std::sync::Arc;

    pub(super) async fn engine_mv() -> (
        tempfile::TempDir,
        ragnarok_testsupport::PgTestDb,
        ragnarok_testsupport::QdrantTestCollection,
        Arc<SearchEngine>,
    ) {
        engine_mv_embedder(Arc::new(ragnarok_inference::HashingEmbedder::default())).await
    }

    /// [`engine_mv`] with an explicit embedder — the late-token
    /// adversarial fixture needs position-independent token rows that
    /// the hashing embedder's position salt cannot express.
    async fn engine_mv_embedder(
        embedder: Arc<dyn Embedder>,
    ) -> (
        tempfile::TempDir,
        ragnarok_testsupport::PgTestDb,
        ragnarok_testsupport::QdrantTestCollection,
        Arc<SearchEngine>,
    ) {
        let dir = tempfile::tempdir().unwrap();
        let pg = ragnarok_testsupport::postgres()
            .await
            .database("engine_mv")
            .await
            .unwrap();
        let q = ragnarok_testsupport::qdrant().await;
        let col = q.reserve("engine_mv");
        let meta = Arc::new(MetadataStore::connect(pg.url(), 4).await.unwrap());
        let e = SearchEngine::open(
            dir.path(),
            meta,
            embedder,
            1024,
            &qdrant_config(&col),
            RetrievalConfig::default(),
            MultivecConfig {
                enabled: true,
                ..Default::default()
            },
            false,
        )
        .await
        .unwrap();
        (dir, pg, col, e)
    }

    /// R2.4 write path: indexing a document with `[multivec] enabled`
    /// lands the embedder's token rows on the chunk's qdrant point.
    #[tokio::test]
    async fn index_writes_colbert_rows() {
        let (_t, _pg, _col, e) = engine_mv().await;
        let doc = index(&e, "/mv.txt", "alpha beta gamma delta epsilon zeta").await;
        let rows = e
            .vectors
            .colbert_rows_of(chunk_id(doc, 0))
            .await
            .expect("colbert rows missing on indexed chunk");
        assert!(!rows.is_empty());
        assert!(rows.iter().all(|r| r.len() == 128));
    }

    /// Same document through a multivec-disabled engine: the embedder
    /// still produces rows (HashingEmbedder default) but the store
    /// must not write them — zero footprint.
    #[tokio::test]
    async fn index_skips_colbert_when_disabled() {
        let (_t, _pg, _col, e) = engine().await;
        let doc = index(&e, "/mv-off.txt", "alpha beta gamma delta epsilon zeta").await;
        assert!(e.vectors.colbert_rows_of(chunk_id(doc, 0)).await.is_none());
        // dense search still works
        let hits = e
            .search(&SearchRequest::new("alpha".to_string()))
            .await
            .unwrap();
        assert!(hits.iter().any(|h| h.path == "/mv-off.txt"));
    }
    // ---- R2.5: MaxSim rescore ---------------------------------------------

    /// Adversarial fixture: `q` is 10 distinctive tokens. `/ordered`
    /// carries them as a prefix (positions 0..9 — the hashing embedder's
    /// rows are position-salted, so only the aligned prefix produces
    /// exact MaxSim matches) followed by filler that dilutes its dense
    /// vector; `/shuffled` carries the same token multiset scrambled —
    /// identical dense/bm25 profile to the query but no aligned rows.
    /// Fused ranking prefers `/shuffled`; MaxSim prefers `/ordered`.
    const RESCORE_QUERY: &str = "zxq1 zxq2 zxq3 zxq4 zxq5 zxq6 zxq7 zxq8 zxq9 zxq10";
    const ORDERED_TEXT: &str = "zxq1 zxq2 zxq3 zxq4 zxq5 zxq6 zxq7 zxq8 zxq9 zxq10 zxqf1 zxqf2 zxqf3 zxqf4 zxqf5 zxqf6 zxqf7 zxqf8 zxqf9 zxqf10 zxqf11 zxqf12 zxqf13 zxqf14 zxqf15 zxqf16 zxqf17 zxqf18 zxqf19 zxqf20 zxqf21 zxqf22 zxqf23 zxqf24 zxqf25 zxqf26 zxqf27 zxqf28 zxqf29 zxqf30 zxqf31 zxqf32 zxqf33 zxqf34 zxqf35 zxqf36 zxqf37 zxqf38 zxqf39 zxqf40 zxqf41 zxqf42 zxqf43 zxqf44 zxqf45 zxqf46 zxqf47 zxqf48 zxqf49 zxqf50 zxqf51 zxqf52 zxqf53 zxqf54 zxqf55 zxqf56 zxqf57 zxqf58 zxqf59 zxqf60 zxqf61 zxqf62 zxqf63 zxqf64 zxqf65 zxqf66 zxqf67 zxqf68 zxqf69 zxqf70 zxqf71 zxqf72 zxqf73 zxqf74 zxqf75 zxqf76 zxqf77 zxqf78 zxqf79 zxqf80 zxqf81 zxqf82 zxqf83 zxqf84 zxqf85 zxqf86 zxqf87 zxqf88 zxqf89 zxqf90";
    const SHUFFLED_TEXT: &str = "zxq7 zxq3 zxq10 zxq1 zxq8 zxq2 zxq9 zxq4 zxq6 zxq5";

    async fn rescore_fixture() -> (
        tempfile::TempDir,
        ragnarok_testsupport::PgTestDb,
        ragnarok_testsupport::QdrantTestCollection,
        Arc<SearchEngine>,
    ) {
        let (_t, pg, col, e) = engine_mv().await;
        index(&e, "/ordered.txt", ORDERED_TEXT).await;
        index(&e, "/shuffled.txt", SHUFFLED_TEXT).await;
        index(
            &e,
            "/unrelated.txt",
            "completely different filler words here",
        )
        .await;
        (_t, pg, col, e)
    }

    fn rescore_req(weight: f32) -> SearchRequest {
        let mut req = SearchRequest::new(RESCORE_QUERY.to_string());
        req.limit = 3;
        req.colbert_weight = Some(weight);
        req.exact_boost = 0.0; // isolate the rescore signal from phrase boost
        req
    }

    /// With `colbert_weight = 1.0` the final score IS the normalized
    /// MaxSim — `/ordered` (aligned token rows) must outrank
    /// `/shuffled` (same tokens, scrambled positions) even though the
    /// fused channels prefer `/shuffled`.
    #[tokio::test]
    async fn rescore_reorders_by_maxsim() {
        let (_t, _pg, _col, e) = rescore_fixture().await;

        // control: weight 0 → pure fused order, `/shuffled` first
        let hits = e.search(&rescore_req(0.0)).await.unwrap();
        assert_eq!(hits[0].path, "/shuffled.txt", "fused order: {hits:?}");

        // treatment: weight 1.0 → MaxSim order, `/ordered` first
        let hits = e.search(&rescore_req(1.0)).await.unwrap();
        assert_eq!(hits[0].path, "/ordered.txt", "rescore order: {hits:?}");
    }

    /// The rescore candidate window is restricted by `has_id` + the
    /// scope filter — an out-of-scope doc cannot leak MaxSim evidence
    /// into the ranking.
    #[tokio::test]
    async fn rescore_respects_scope_deny() {
        let (_t, _pg, _col, e) = rescore_fixture().await;
        let doc_id =
            ragnarok_core::document_id(&ragnarok_core::SourceId::from("s1"), "/ordered.txt")
                .to_string();
        let perm = Permitted {
            allow: None,
            deny: std::collections::HashSet::from([doc_id]),
        };
        let hits = e.search_scoped(&rescore_req(1.0), &perm).await.unwrap();
        assert!(
            hits.iter().all(|h| h.path != "/ordered.txt"),
            "denied doc resurfaced: {hits:?}"
        );
        // both surviving docs still surface — the deny narrowed, not
        // broke, the result set
        assert!(hits.iter().any(|h| h.path == "/shuffled.txt"));
    }

    /// `colbert_weight = 0` is the per-request off switch: identical
    /// order to a multivec-disabled engine.
    #[tokio::test]
    async fn rescore_weight_zero_disables() {
        let (_t, _pg, _col, e) = rescore_fixture().await;
        let on = e.search(&rescore_req(0.0)).await.unwrap();
        // multivec-disabled engine over the same corpus shape
        let (_t2, _pg2, _col2, e2) = engine().await;
        index(&e2, "/ordered.txt", ORDERED_TEXT).await;
        index(&e2, "/shuffled.txt", SHUFFLED_TEXT).await;
        index(
            &e2,
            "/unrelated.txt",
            "completely different filler words here",
        )
        .await;
        let off = e2.search(&rescore_req(0.5)).await.unwrap();
        let paths = |v: &[SearchHit]| v.iter().map(|h| h.path.clone()).collect::<Vec<_>>();
        assert_eq!(paths(&on), paths(&off));
    }

    // ---- R2.5: late-token adversarial fixture --------------------------
    //
    // `LateTokenEmbedder` exists because the hashing embedder salts
    // every token row by position — a token can only MaxSim-match at
    // the same index, so "key tokens appear late" is unconstructible
    // there. Here token rows are POSITION-INDEPENDENT (one basis vector
    // per token type, so a query token matches a stored row wherever it
    // appears) while the dense vector is a position-DECAYED bag of
    // words (early tokens dominate). Consequence: fused dense ranking
    // prefers the doc carrying query terms early; MaxSim prefers the
    // doc carrying ALL of them — including past the old 64-row
    // truncation point (the late doc stores >90 rows).

    /// splitmix64 finalizer — same PRNG family as the hashing embedder.
    fn mix64(mut z: u64) -> u64 {
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn token_seed(token: &str, domain: u64) -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        for b in token.bytes() {
            h = (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3);
        }
        h ^ domain
    }

    /// Deterministic pseudo-gaussian vector for one token — NO position
    /// salt, so identical tokens produce identical rows at any offset.
    fn basis(token: &str, dim: usize, domain: u64) -> Vec<f32> {
        let mut state = token_seed(token, domain);
        (0..dim)
            .map(|_| {
                state = mix64(state);
                let a = ((state >> 40) as f32) / ((1u64 << 24) as f32);
                state = mix64(state);
                let b = ((state >> 40) as f32) / ((1u64 << 24) as f32);
                a + b - 1.0
            })
            .collect()
    }

    fn l2_normalize(v: &mut [f32]) {
        let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
        if norm > 0.0 {
            v.iter_mut().for_each(|x| *x /= norm);
        }
    }

    fn words(text: &str) -> Vec<String> {
        text.split_whitespace()
            .map(|w| {
                w.trim_matches(|c: char| !c.is_alphanumeric())
                    .to_lowercase()
            })
            .filter(|w| !w.is_empty())
            .collect()
    }

    struct LateTokenEmbedder;

    #[async_trait::async_trait]
    impl Embedder for LateTokenEmbedder {
        fn name(&self) -> &'static str {
            "late-token-test"
        }

        async fn embed(&self, text: &str) -> Result<EmbeddingOutput> {
            let toks = words(text);
            // dense: position-decayed bag of words — early tokens
            // dominate, so a doc carrying query terms late scores low
            // here even though every term is present.
            let mut dense = vec![0.0f32; ragnarok_inference::DENSE_DIM];
            for (i, t) in toks.iter().enumerate() {
                let w = 0.9f32.powi(i as i32);
                for (d, b) in dense
                    .iter_mut()
                    .zip(basis(t, ragnarok_inference::DENSE_DIM, 1))
                {
                    *d += b * w;
                }
            }
            l2_normalize(&mut dense);
            // token rows: one position-independent basis vector per
            // token, ALL rows kept (no selection/budget) — the late
            // doc's >64 rows prove the old truncation is dead.
            let rows = toks
                .iter()
                .map(|t| {
                    let mut v = basis(t, ragnarok_inference::COLBERT_DIM, 2);
                    l2_normalize(&mut v);
                    v
                })
                .collect();
            Ok(EmbeddingOutput {
                dense,
                tokens: Some(ragnarok_core::TokenEmbeddings { rows }),
            })
        }
    }

    const LATE_FILLER: &str = "filler0 filler1 filler2 filler3 filler4 filler5 filler6 filler7 filler8 filler9 filler10 filler11 filler12 filler13 filler14 filler15 filler16 filler17 filler18 filler19 filler20 filler21 filler22 filler23 filler24 filler25 filler26 filler27 filler28 filler29 filler30 filler31 filler32 filler33 filler34 filler35 filler36 filler37 filler38 filler39 filler40 filler41 filler42 filler43 filler44 filler45 filler46 filler47 filler48 filler49 filler50 filler51 filler52 filler53 filler54 filler55 filler56 filler57 filler58 filler59 filler60 filler61 filler62 filler63 filler64 filler65 filler66 filler67 filler68 filler69 filler70 filler71 filler72 filler73 filler74 filler75 filler76 filler77 filler78 filler79 filler80 filler81 filler82 filler83 filler84";

    /// The R2.5 acceptance case: query terms that only match deep in
    /// the document — beyond the old 64-row window — must still be
    /// found by MaxSim and able to overturn the fused ranking.
    #[tokio::test]
    async fn rescore_late_tokens_beyond_old_truncation() {
        let embedder: Arc<dyn Embedder> = Arc::new(LateTokenEmbedder);
        let (_t, _pg, _col, e) = engine_mv_embedder(embedder).await;

        // `/late`: 85 filler tokens THEN all ten query tokens — the
        // matches sit at token positions 85..94, past the old 64-row
        // truncation. `/early`: the first five query tokens as a
        // prefix, then the same filler.
        let late_doc = index(
            &e,
            "/late.txt",
            &format!("{LATE_FILLER} zxq1 zxq2 zxq3 zxq4 zxq5 zxq6 zxq7 zxq8 zxq9 zxq10"),
        )
        .await;
        index(
            &e,
            "/early.txt",
            &format!("zxq1 zxq2 zxq3 zxq4 zxq5 {LATE_FILLER}"),
        )
        .await;
        index(
            &e,
            "/noise.txt",
            "completely unrelated words about nothing in particular",
        )
        .await;

        // proof the late rows are actually stored: >64 multivec rows
        // on the chunk (the old design truncated at 64).
        let rows = e
            .vectors
            .colbert_rows_of(chunk_id(late_doc, 0))
            .await
            .expect("late doc missing colbert rows");
        assert!(
            rows.len() > 64,
            "expected >64 stored rows, got {}",
            rows.len()
        );

        let mut req =
            SearchRequest::new("zxq1 zxq2 zxq3 zxq4 zxq5 zxq6 zxq7 zxq8 zxq9 zxq10".to_string());
        req.limit = 3;
        req.bm25_weight = Some(0.0); // isolate the dense-vs-MaxSim contest
        req.exact_boost = 0.0;

        // control: rescore off → fused (dense) order, `/early` first —
        // its query terms sit in the high-weight prefix positions.
        req.colbert_weight = Some(0.0);
        let hits = e.search(&req).await.unwrap();
        assert_eq!(hits[0].path, "/early.txt", "fused order: {hits:?}");

        // treatment: weight 1.0 → final score IS normalized MaxSim;
        // `/late` matches all ten query rows deep in the document.
        req.colbert_weight = Some(1.0);
        let hits = e.search(&req).await.unwrap();
        assert_eq!(hits[0].path, "/late.txt", "rescore order: {hits:?}");
    }

    // ---- R2.6: adaptive budgets + per-doc-type policy ---------------------

    /// `index()` variant that embeds through the TYPED path (as the
    /// ingest pipeline does) and stamps the record's doc type — the
    /// per-type multivec policy only sees types on this path.
    async fn index_typed(
        e: &SearchEngine,
        path: &str,
        text: &str,
        doc_type: ragnarok_core::DocType,
    ) -> DocumentId {
        let src = ragnarok_core::SourceId::from("s1");
        let doc = ragnarok_core::document_id(&src, path);
        let rec = DocumentRecord {
            id: doc,
            source_id: src.clone(),
            path: path.into(),
            hash: "h".into(),
            doc_type,
            size: text.len() as u64,
            modified: None,
            indexed_at: chrono::Utc::now(),
            chunk_count: 1,
            metadata: Default::default(),
        };
        let chunks = vec![Chunk {
            id: ragnarok_core::chunk_id(doc, 0),
            document_id: doc,
            chunk_index: 0,
            page: 0,
            bbox: None,
            line_range: None,
            text: text.into(),
            token_count: text.split_whitespace().count(),
            embed_text: None,
        }];
        let triples = e
            .embedder
            .embed_batch_typed(&[(text.to_string(), Some(doc_type))])
            .await
            .unwrap();
        e.index_document(&rec, &chunks, &triples, None)
            .await
            .unwrap();
        doc
    }

    /// Mixed-type corpus through the typed path: a doc type disabled in
    /// `[multivec.doc_types]` stores ZERO colbert rows while enabled
    /// types store the adaptive-budget count — and the pg-side
    /// `colbert_rows` column + `multivec_row_stats` reflect it exactly.
    #[tokio::test]
    async fn per_doc_type_policy_conformance() {
        use ragnarok_core::DocType;
        use ragnarok_inference::tokenselect::row_budget_for;

        let dir = tempfile::tempdir().unwrap();
        let pg = ragnarok_testsupport::postgres()
            .await
            .database("engine_mv_types")
            .await
            .unwrap();
        let q = ragnarok_testsupport::qdrant().await;
        let col = q.reserve("engine_mv_types");
        let meta = Arc::new(MetadataStore::connect(pg.url(), 4).await.unwrap());

        let mut doc_types = std::collections::BTreeMap::new();
        doc_types.insert("code".to_string(), false);
        let mvcfg = MultivecConfig {
            enabled: true,
            doc_types,
            ..Default::default()
        };
        // hashing embedder mirroring the same policy (the pool would
        // inject the type; here the typed batch carries it)
        let embedder = Arc::new(ragnarok_inference::HashingEmbedder::new(512, mvcfg.clone()));
        let e = SearchEngine::open(
            dir.path(),
            meta.clone(),
            embedder,
            1024,
            &qdrant_config(&col),
            RetrievalConfig::default(),
            mvcfg,
            false,
        )
        .await
        .unwrap();

        // 20 whitespace tokens → adaptive budget = max(8, 20*25%) = 8
        let text = (0..20)
            .map(|i| format!("tok{i}"))
            .collect::<Vec<_>>()
            .join(" ");
        let email_doc = index_typed(&e, "/mail.eml", &text, DocType::Email).await;
        let code_doc = index_typed(&e, "/mod.rs", &text, DocType::Code).await;

        // qdrant side: enabled type has rows, disabled type has none
        let email_rows = e
            .vectors
            .colbert_rows_of(chunk_id(email_doc, 0))
            .await
            .expect("email doc missing colbert rows");
        let expected = row_budget_for(
            20,
            DocType::Email,
            &MultivecConfig {
                enabled: true,
                ..Default::default()
            },
        );
        assert_eq!(email_rows.len(), expected.min(20));
        assert!(
            e.vectors
                .colbert_rows_of(chunk_id(code_doc, 0))
                .await
                .is_none(),
            "disabled doc type must store no colbert rows"
        );

        // pg side: colbert_rows column + distribution stats agree
        let stats = meta.multivec_row_stats().await.unwrap();
        assert_eq!(stats.chunks_with_rows, 1);
        assert_eq!(stats.chunks_without_rows, 1);
        assert_eq!(stats.total_rows, expected.min(20) as i64);
        let by_type = stats
            .by_doc_type
            .iter()
            .find(|t| t.doc_type == "email")
            .expect("email breakdown missing");
        assert_eq!(by_type.chunks_with_rows, 1);
    }

    /// The index-policy fingerprint lands in runtime_settings on the
    /// first indexed document — the value boot compares against.
    #[tokio::test]
    async fn multivec_fingerprint_persisted_on_index() {
        let (_t, _pg, _col, e) = engine_mv().await;
        assert!(e.meta.get_setting(MULTIVEC_FP_KEY).await.unwrap().is_none());
        index(&e, "/fp.txt", "fingerprint me please").await;
        let stored = e
            .meta
            .get_setting(MULTIVEC_FP_KEY)
            .await
            .unwrap()
            .expect("fingerprint not persisted");
        let expected = MultivecConfig {
            enabled: true,
            ..Default::default()
        }
        .index_fingerprint();
        assert_eq!(stored, expected);
        // idempotent: a second doc does not change it
        index(&e, "/fp2.txt", "another document entirely").await;
        assert_eq!(
            e.meta.get_setting(MULTIVEC_FP_KEY).await.unwrap().unwrap(),
            expected
        );
    }
}

#[cfg(test)]
mod staleness_tests {
    use super::multivec_storage_tests::engine_mv;
    use super::tests::{engine, index, qdrant_config};
    use super::*;
    use crate::staleness::StaleDimension;
    use ragnarok_core::config::MultivecConfig;
    use ragnarok_inference::HashingEmbedder;
    use std::sync::Arc;

    /// Freshly indexed documents carry both stamps and report clean.
    #[tokio::test]
    async fn fresh_index_reports_clean() {
        let (_t, _pg, _col, e) = engine().await;
        let doc = index(&e, "/a.txt", "staleness alpha").await;
        index(&e, "/b.txt", "staleness beta").await;

        let rec = e.meta.get_document(doc).await.unwrap().unwrap();
        assert_eq!(
            rec.metadata.get("embedder").map(String::as_str),
            Some(e.embedder_name())
        );
        assert!(rec.metadata.contains_key(crate::staleness::MV_FP_META_KEY));

        let r = e.staleness_report().await.unwrap();
        assert_eq!(r.total, 2);
        assert_eq!(r.stale_docs, 0);
        assert_eq!(r.stale_by_embedder, 0);
        assert_eq!(r.stale_by_multivec, 0);
        assert!(r.docs.is_empty());
    }

    /// Removing/corrupting the embedder stamp flags exactly that doc.
    #[tokio::test]
    async fn embedder_stamp_drift_flags_doc() {
        let (_t, pg, _col, e) = engine().await;
        let stale = index(&e, "/old.txt", "old embedder stamp").await;
        let fresh = index(&e, "/new.txt", "new embedder stamp").await;

        let client = pg.connect().await.unwrap();
        let id = stale.to_string();
        client
            .execute(
                "UPDATE documents SET metadata = metadata - 'embedder' WHERE id=$1",
                &[&id],
            )
            .await
            .unwrap();
        // sanity: the untouched doc keeps its stamp
        let rec = e.meta.get_document(fresh).await.unwrap().unwrap();
        assert!(rec.metadata.contains_key("embedder"));

        let r = e.staleness_report().await.unwrap();
        assert_eq!(r.total, 2);
        assert_eq!(r.stale_docs, 1);
        assert_eq!(r.stale_by_embedder, 1);
        assert_eq!(r.docs.len(), 1);
        assert_eq!(r.docs[0].id, stale);
        assert_eq!(r.docs[0].dimensions, vec![StaleDimension::Embedder]);
    }

    /// R4.1 × R3.3: with `[email_dedup]` enabled, email docs lacking
    /// the `dedup.scheme` stamp flag the Dedup dimension; stamping
    /// clears it; non-email docs never flag.
    #[tokio::test]
    async fn dedup_scheme_stamp_flags_unstamped_email() {
        let dir = tempfile::tempdir().unwrap();
        let pg = ragnarok_testsupport::postgres()
            .await
            .database("engine_stale_dedup")
            .await
            .unwrap();
        let q = ragnarok_testsupport::qdrant().await;
        let col = q.reserve("engine_stale_dedup");
        let meta = Arc::new(MetadataStore::connect(pg.url(), 4).await.unwrap());
        let e = SearchEngine::open(
            dir.path(),
            meta,
            Arc::new(HashingEmbedder::default()),
            1024,
            &qdrant_config(&col),
            Default::default(),
            Default::default(),
            true,
        )
        .await
        .unwrap();

        // an email doc with NO dedup stamp (pre-R3.3 index) + a text doc
        let eml = index(&e, "/m.eml", "email body text").await;
        let txt = index(&e, "/t.txt", "plain text doc").await;
        let client = pg.connect().await.unwrap();
        client
            .execute(
                "UPDATE documents SET doc_type='email' WHERE id=$1",
                &[&eml.to_string()],
            )
            .await
            .unwrap();

        let r = e.staleness_report().await.unwrap();
        assert_eq!(r.stale_by_dedup, 1);
        let d = r.docs.iter().find(|d| d.id == eml).unwrap();
        assert!(d.dimensions.contains(&StaleDimension::Dedup));
        assert!(!r.docs.iter().any(|d| d.id == txt));

        // stamp it → clean
        client
            .execute(
                "UPDATE documents SET metadata = metadata ||                  '{\"dedup.scheme\": \"dedup_v1\"}'::jsonb WHERE id=$1",
                &[&eml.to_string()],
            )
            .await
            .unwrap();
        let r = e.staleness_report().await.unwrap();
        assert_eq!(r.stale_by_dedup, 0);
        assert_eq!(r.stale_docs, 0);
    }

    /// #66: live dedup policy changes (enable→disable, disable→enable,
    /// inline-context / gate knob changes) flag documents stamped
    /// under the old fingerprint; matching policy clears the flag.
    #[tokio::test]
    async fn dedup_policy_drift_flags_docs() {
        let dir = tempfile::tempdir().unwrap();
        let pg = ragnarok_testsupport::postgres()
            .await
            .database("engine_stale_dedup_fp")
            .await
            .unwrap();
        let q = ragnarok_testsupport::qdrant().await;
        let col = q.reserve("engine_stale_dedup_fp");
        let meta = Arc::new(MetadataStore::connect(pg.url(), 4).await.unwrap());
        let mut e = SearchEngine::open(
            dir.path(),
            meta,
            Arc::new(HashingEmbedder::default()),
            1024,
            &qdrant_config(&col),
            Default::default(),
            Default::default(),
            true,
        )
        .await
        .unwrap();
        let default_cfg = EmailDedupConfig::default();
        Arc::get_mut(&mut e).unwrap().set_dedup_policy(&default_cfg);

        let eml = index(&e, "/m.eml", "email body text").await;
        let client = pg.connect().await.unwrap();
        let fp = default_cfg.index_fingerprint();
        client
            .execute(
                "UPDATE documents SET doc_type='email',
                 metadata = metadata || jsonb_build_object('dedup.fp', $2::text, 'dedup.scheme', 'dedup_v1')
                 WHERE id=$1",
                &[&eml.to_string(), &fp],
            )
            .await
            .unwrap();
        let r = e.staleness_report().await.unwrap();
        assert_eq!(r.stale_by_dedup, 0, "matching policy is fresh");

        // enable → disable
        let disabled = EmailDedupConfig {
            enabled: false,
            ..default_cfg.clone()
        };
        Arc::get_mut(&mut e).unwrap().set_dedup_policy(&disabled);
        assert_eq!(e.staleness_report().await.unwrap().stale_by_dedup, 1);

        // inline-context knob change
        let tuned = EmailDedupConfig {
            inline_context_max_chars: 120,
            ..default_cfg.clone()
        };
        Arc::get_mut(&mut e).unwrap().set_dedup_policy(&tuned);
        assert_eq!(e.staleness_report().await.unwrap().stale_by_dedup, 1);

        // back to matching policy → clean
        Arc::get_mut(&mut e).unwrap().set_dedup_policy(&default_cfg);
        assert_eq!(e.staleness_report().await.unwrap().stale_by_dedup, 0);
    }

    /// Reopening under a different `[multivec]` policy makes every
    /// stamped document multivec-stale — the R2.6 fingerprint now has a
    /// per-document consumer.
    #[tokio::test]
    async fn multivec_policy_drift_flags_docs() {
        let dir = tempfile::tempdir().unwrap();
        let pg = ragnarok_testsupport::postgres()
            .await
            .database("engine_stale_mv")
            .await
            .unwrap();
        let q = ragnarok_testsupport::qdrant().await;
        let col = q.reserve("engine_stale_mv");
        let meta = Arc::new(MetadataStore::connect(pg.url(), 4).await.unwrap());
        let cfg_a = MultivecConfig {
            enabled: true,
            row_budget: 64,
            ..Default::default()
        };
        let e = SearchEngine::open(
            dir.path(),
            meta.clone(),
            Arc::new(HashingEmbedder::default()),
            1024,
            &qdrant_config(&col),
            RetrievalConfig::default(),
            cfg_a,
            false,
        )
        .await
        .unwrap();
        index(&e, "/mv.txt", "multivec policy alpha").await;
        drop(e);

        // same corpus, different index policy → every doc stale
        let cfg_b = MultivecConfig {
            enabled: true,
            row_budget: 32,
            ..Default::default()
        };
        let e2 = SearchEngine::open(
            dir.path(),
            meta,
            Arc::new(HashingEmbedder::default()),
            1024,
            &qdrant_config(&col),
            RetrievalConfig::default(),
            cfg_b,
            false,
        )
        .await
        .unwrap();
        let r = e2.staleness_report().await.unwrap();
        assert_eq!(r.stale_docs, 1);
        assert_eq!(r.stale_by_multivec, 1);
        assert_eq!(r.docs[0].dimensions, vec![StaleDimension::Multivec]);
    }

    /// Legacy documents (no `mv_fp` stamp — written before R4.1): a doc
    /// that already carries colbert rows is NOT stale; one whose rows
    /// are absent IS — the stamp is only required going forward.
    #[tokio::test]
    async fn legacy_docs_fall_back_to_row_presence() {
        let (_t, pg, _col, e) = engine_mv().await;
        let with_rows = index(&e, "/rows.txt", "legacy with rows").await;
        let no_rows = index(&e, "/norows.txt", "legacy without rows").await;

        let client = pg.connect().await.unwrap();
        for id in [with_rows, no_rows] {
            client
                .execute(
                    "UPDATE documents SET metadata = metadata - 'mv_fp' WHERE id=$1",
                    &[&id.to_string()],
                )
                .await
                .unwrap();
        }
        client
            .execute(
                "UPDATE chunks SET colbert_rows = NULL WHERE document_id=$1",
                &[&no_rows.to_string()],
            )
            .await
            .unwrap();

        let r = e.staleness_report().await.unwrap();
        assert_eq!(r.total, 2);
        assert_eq!(r.stale_docs, 1);
        assert_eq!(r.stale_by_multivec, 1);
        assert_eq!(r.docs[0].id, no_rows);
    }

    /// Multivec disabled → the dimension is inert even for unstamped
    /// row-less docs (nothing to produce rows for).
    #[tokio::test]
    async fn multivec_disabled_reports_no_multivec_staleness() {
        let (_t, _pg, _col, e) = engine().await; // MultivecConfig::default()
        index(&e, "/plain.txt", "no multivec here").await;
        let r = e.staleness_report().await.unwrap();
        assert_eq!(r.stale_docs, 0);
        assert_eq!(r.stale_by_multivec, 0);
    }

    /// A doc whose type is disabled by the live `[multivec.doc_types]`
    /// table needs no reindex — the channel is off for it.
    #[tokio::test]
    async fn disabled_doc_type_is_not_multivec_stale() {
        let dir = tempfile::tempdir().unwrap();
        let pg = ragnarok_testsupport::postgres()
            .await
            .database("engine_stale_dt")
            .await
            .unwrap();
        let q = ragnarok_testsupport::qdrant().await;
        let col = q.reserve("engine_stale_dt");
        let meta = Arc::new(MetadataStore::connect(pg.url(), 4).await.unwrap());
        // text disabled, everything else enabled — index under the
        // all-enabled policy first
        let e = SearchEngine::open(
            dir.path(),
            meta.clone(),
            Arc::new(HashingEmbedder::default()),
            1024,
            &qdrant_config(&col),
            RetrievalConfig::default(),
            MultivecConfig {
                enabled: true,
                ..Default::default()
            },
            false,
        )
        .await
        .unwrap();
        index(&e, "/t.txt", "type disabled later").await;
        drop(e);

        let mut types = std::collections::BTreeMap::new();
        types.insert("text".to_string(), false);
        let e2 = SearchEngine::open(
            dir.path(),
            meta,
            Arc::new(HashingEmbedder::default()),
            1024,
            &qdrant_config(&col),
            RetrievalConfig::default(),
            MultivecConfig {
                enabled: true,
                doc_types: types,
                ..Default::default()
            },
            false,
        )
        .await
        .unwrap();
        let r = e2.staleness_report().await.unwrap();
        // fingerprint differs (doc_types changed) but `text` is disabled
        // now → the doc needs no token rows → not stale.
        assert_eq!(r.stale_by_multivec, 0);
        assert_eq!(r.stale_docs, 0);
    }
}
