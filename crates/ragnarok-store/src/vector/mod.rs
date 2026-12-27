//! Vector engine backed by a **Qdrant server** over gRPC
//! (`qdrant-client`), replacing the embedded `qdrant-edge` shard (S5).
//!
//! Client pick (S5.1): the official `qdrant-client` crate — full API
//! coverage (named vectors, payload filters, field indexes, batched
//! upserts), maintained by qdrant, and gRPC is the honest transport for
//! the query shapes epic R1/R2 will need (prefetch fusion, grouped
//! queries). Hand-rolled REST was rejected: the surface needed here is
//! already non-trivial and R1.6's fusion spike will need more.
//!
//! Collection layout — deliberately **dense-only** (S5 bridge):
//!
//! * `dense` — `{dense_dim}`-dim cosine, HNSW m=16/ef_construct=128,
//!   int8 scalar quantization pinned in RAM (mirrors the old edge config)
//! * payload `doc_id` — keyword-indexed; scope filtering pushes a
//!   `match_any`/`must_not` filter into the traversal
//!
//! The ColBERT multivector returns properly compressed/configurable in
//! epic R2 (`// TODO(R2)` marks the gaps); the lexical sparse vector is
//! already dead weight — no new code may reference it (R1.5 retires the
//! remaining FTS5 path formally).

use qdrant_client::qdrant::{
    payload_index_params, quantization_config, r#match::MatchValue, vector_output, vectors_config,
    vectors_config_diff, vectors_output, Condition, CreateCollectionBuilder,
    CreateFieldIndexCollectionBuilder, CreateVectorNameRequestBuilder, Datatype,
    DenseVectorCreationConfigBuilder, Distance, FieldType, Filter, GetPointsBuilder,
    HnswConfigDiffBuilder, Memory, MultiDenseVector, MultiVectorComparator, MultiVectorConfig,
    PointId, PointStruct, PointVectors, PrefetchQueryBuilder, Query, QueryPointsBuilder,
    ScalarQuantizationBuilder, SparseVectorConfig, SparseVectorCreationConfigBuilder,
    SparseVectorParams, TextIndexParamsBuilder, TextQueryBuilder, TokenizerType,
    UpdateCollectionBuilder, UpdatePointVectorsBuilder, UpsertPointsBuilder, Vector,
    VectorParamsBuilder, VectorParamsDiffBuilder, VectorParamsDiffMap, Vectors,
    VectorsConfigBuilder, VectorsConfigDiff,
};
use qdrant_client::{Qdrant, QdrantError};
use ragnarok_core::config::{Bm25Config, Bm25Flavor, MultivecConfig};
use ragnarok_core::scope::Permitted;
use ragnarok_core::{ChunkId, EmbeddingOutput, Error, Result};
use std::collections::HashMap;
use std::str::FromStr;

/// Named-vector identifier inside the collection.
const VEC_DENSE: &str = "dense";
/// Named multivector carrying selected ColBERT token rows (R2.4) —
/// turbo4-quantized, `max_sim` comparator, on-disk (`m=0`, `memory=Cold`)
/// per the R2.1 spike's verified config vocabulary.
const VEC_COLBERT: &str = "colbert";
/// Named sparse vector carrying application-side BM25 weights (R1.2).
/// Defined once in [`crate::bm25`]; re-exported here for the engine.
pub(crate) use crate::bm25::VEC_BM25;
/// Payload key carrying the owning document id (scope filter target).
const PAYLOAD_DOC_ID: &str = "doc_id";
/// Payload field + fulltext index name for the R1.3 `fulltext` BM25
/// flavor — the chunk text is duplicated into the payload and scored
/// server-side (`TextIndexParams` BM25).
const FIELD_TEXT: &str = "text";

/// Minimum qdrant server version `(major, minor)` — 1.20 is the floor
/// of `qdrant-client` 1.21's own compatibility window (same major,
/// minor diff ≤ 1). Keep in sync with the pinned image in
/// `docker-compose.yml` and `QDRANT_VERSION` in ragnarok-testsupport.
pub const MIN_QDRANT_VERSION: (u64, u64) = (1, 20);

/// One retrieval result: point id + similarity score (higher = better).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ScoredPoint {
    pub id: ChunkId,
    pub score: f32,
}

/// ColBERT late-interaction score: mean over query rows of the best matching
/// document token (`Σ_i max_j q_i·d_j / |Q|`). All rows must be
/// L2-normalized for the result to stay in `[0, 1]`.
///
/// Unused while the multivector channel is absent (S5); kept for R2.
pub fn maxsim(query: &[Vec<f32>], doc: &[Vec<f32>]) -> f32 {
    if query.is_empty() || doc.is_empty() {
        return 0.0;
    }
    let mut total = 0.0f32;
    for q in query {
        let mut best = 0.0f32;
        for d in doc {
            let dot: f32 = q.iter().zip(d.iter()).map(|(a, b)| a * b).sum();
            if dot > best {
                best = dot;
            }
        }
        total += best;
    }
    total / query.len() as f32
}

/// Reciprocal Rank Fusion over multiple ranked candidate lists:
/// `score(id) = Σ_lists 1 / (k + rank)` with ranks starting at 1.
/// Output is sorted by fused score, descending.
pub fn reciprocal_rank_fusion(lists: &[&[ScoredPoint]], k: f32) -> Vec<ScoredPoint> {
    reciprocal_rank_fusion_weighted(&lists.iter().map(|l| (1.0, *l)).collect::<Vec<_>>(), k)
}

/// Weighted RRF (R1.4): `score(id) = Σ_c weight_c / (k + rank_c)` —
/// each list is `(channel_weight, ranked_candidates)`. Non-positive
/// weights are skipped entirely; empty lists simply add no terms.
pub fn reciprocal_rank_fusion_weighted(
    lists: &[(f32, &[ScoredPoint])],
    k: f32,
) -> Vec<ScoredPoint> {
    let mut fused: std::collections::HashMap<ChunkId, f32> = std::collections::HashMap::new();
    for (weight, list) in lists {
        // non-positive weights contribute nothing — skip the list
        // entirely so its ids never materialize with score 0
        if *weight <= 0.0 {
            continue;
        }
        for (rank, p) in list.iter().enumerate() {
            *fused.entry(p.id).or_insert(0.0) += weight / (k + rank as f32 + 1.0);
        }
    }
    let mut out: Vec<ScoredPoint> = fused
        .into_iter()
        .map(|(id, score)| ScoredPoint { id, score })
        .collect();
    // deterministic order even for tied scores — HashMap iteration is
    // otherwise random per call, which makes equal-scored ranks unstable
    out.sort_by(|a, b| b.score.total_cmp(&a.score).then(a.id.0.cmp(&b.id.0)));
    out
}

pub(crate) fn qdrant_err(e: QdrantError) -> Error {
    Error::VectorStore(format!("qdrant: {e}"))
}

/// `scheme://host:port` rendering — strips userinfo so credentials in
/// the configured URL never reach logs or error messages.
fn scrub_url(url: &str) -> String {
    let after_scheme = url.split("://").nth(1).unwrap_or(url);
    let authority = after_scheme.split('/').next().unwrap_or(after_scheme);
    let host_port = authority.rsplit('@').next().unwrap_or(authority);
    let scheme = url.split("://").next().unwrap_or("http");
    format!("{scheme}://{host_port}")
}

/// Probe `health_check` and refuse servers below [`MIN_QDRANT_VERSION`].
/// The version string is `major.minor.patch` (possibly with a pre-release
/// suffix) — only the leading numeric components are compared.
async fn check_server_version(client: &Qdrant, url: &str) -> Result<()> {
    let endpoint = scrub_url(url);
    let health = client.health_check().await.map_err(|e| {
        Error::VectorStore(format!(
            "cannot reach qdrant at {endpoint} — is the service running? \
             (see docs/deployment.md): {e}"
        ))
    })?;
    let raw = health.version;
    match parse_version(&raw) {
        Some(v) if v >= MIN_QDRANT_VERSION => Ok(()),
        Some(_) => Err(Error::VectorStore(format!(
            "qdrant {raw} at {endpoint} is too old — version {MIN_QDRANT_VERSION:?} \
             or newer required (compose pins v1.21.0; see docs/deployment.md)"
        ))),
        None => Err(Error::VectorStore(format!(
            "qdrant at {endpoint} reported unparseable version '{raw}' — \
             expected major.minor.patch"
        ))),
    }
}

/// Parse the leading `major.minor` of a dotted version string.
fn parse_version(v: &str) -> Option<(u64, u64)> {
    let mut it = v.split('.');
    let major = it.next()?.trim_start_matches('v').parse().ok()?;
    let minor = it.next()?.parse().ok()?;
    Some((major, minor))
}

/// Sparse-vector config for the `bm25` named vector: plain dot-product
/// scoring (`Modifier::None`) — the app-side weights already carry IDF,
/// so no server-side modifier may touch them.
fn sparse_vector_config() -> SparseVectorConfig {
    let mut sparse = SparseVectorConfig::default();
    sparse
        .map
        .insert(VEC_BM25.to_string(), SparseVectorParams::default());
    sparse
}

pub(crate) fn point_id(id: ChunkId) -> PointId {
    PointId::from(id.into_uuid().to_string())
}

/// Drop the configured qdrant collection if it exists (operator
/// recovery path for embedding-dimension / BM25-flavor changes, #65).
/// Returns `true` when a collection was removed. Destructive: every
/// vector is gone; metadata stays in postgres and a reindex rebuilds.
pub async fn drop_collection(url: &str, collection: &str) -> Result<bool> {
    let client = Qdrant::from_url(url).build().map_err(|e| {
        Error::VectorStore(format!(
            "cannot reach qdrant at {} — is the service running? \
             (see docs/deployment.md): {e}",
            scrub_url(url)
        ))
    })?;
    check_server_version(&client, url).await?;
    if !client
        .collection_exists(collection)
        .await
        .map_err(qdrant_err)?
    {
        return Ok(false);
    }
    client
        .delete_collection(collection)
        .await
        .map_err(qdrant_err)?;
    Ok(true)
}

/// A `PointVectors` patch carrying only the `bm25` named sparse vector.
fn bm25_point(id: ChunkId, bm25: &[(u32, f32)]) -> PointVectors {
    let mut named: HashMap<String, Vector> = HashMap::new();
    named.insert(VEC_BM25.to_string(), bm25.into());
    PointVectors {
        id: Some(point_id(id)),
        vectors: Some(Vectors::from(named)),
    }
}

pub(crate) fn chunk_id(id: &PointId) -> Option<ChunkId> {
    let PointId {
        point_id_options: Some(qdrant_client::qdrant::point_id::PointIdOptions::Uuid(u)),
    } = id
    else {
        return None;
    };
    uuid::Uuid::from_str(u).ok().map(ChunkId::from_uuid)
}

/// Point/config counts qdrant reports for a collection — the raw
/// material for `storage-report` byte estimates (R0.1).
#[derive(Debug, Clone, serde::Serialize)]
pub struct CollectionStats {
    pub points_count: u64,
    pub segments_count: u64,
    pub indexed_vectors_count: u64,
    /// Named `dense` vector size, when the collection exists.
    pub vector_dim: Option<u64>,
    /// Named `colbert` multivector row width, when present (#60).
    pub colbert_dim: Option<u64>,
    /// True when the dense vector carries a quantization config
    /// (int8 scalar in our layout).
    pub quantized: bool,
}

/// One chunk's vectors for [`VectorEngine::upsert_chunks`]: the dense
/// embedding plus the lexical representation selected by the configured
/// BM25 flavor — sparse `(index, weight)` pairs for `sparse`, the chunk
/// text as a `text` payload field for `fulltext` (R1.3).
pub struct ChunkVector<'a> {
    pub id: ChunkId,
    pub doc_id: &'a str,
    pub triple: &'a EmbeddingOutput,
    /// `(index, weight)` sparse pairs from [`crate::bm25::doc_vector`].
    pub bm25: &'a [(u32, f32)],
    /// Chunk text duplicated into the payload — only set under the
    /// `fulltext` flavor, which scores it server-side.
    pub text: Option<&'a str>,
}

/// Query-side input to [`VectorEngine::bm25_search`]: the app pre-builds
/// the sparse vector for `sparse` flavor, passes raw text for `fulltext`.
pub enum Bm25Query {
    Sparse(Vec<(u32, f32)>),
    Text(String),
}

/// Combined engine: a `qdrant-client` handle + collection name. All
/// methods are async — the server owns durability (WAL), so there is no
/// local flush/snapshot step.
pub struct VectorEngine {
    client: Qdrant,
    collection: String,
    /// BM25 flavor + params — selects which lexical index is ensured at
    /// open and how [`bm25_search`](Self::bm25_search) dispatches.
    bm25: Bm25Config,
    /// `[multivec]` settings — `enabled` adds the `colbert` named
    /// multivector to the schema and the write path (R2.4); selection
    /// already happened embedder-side, the store only persists rows.
    multivec: MultivecConfig,
    /// Width of each token row in the `colbert` multivector — native
    /// hidden width for ONNX models, 128 for synthetic hashing rows
    /// (#60). The qdrant schema is created with this size; a mismatch
    /// on an existing collection is an explicit reindex error.
    token_dim: usize,
}

impl VectorEngine {
    /// Connect to the qdrant server at `url` (gRPC, e.g.
    /// `http://127.0.0.1:6334`) and open `collection`, creating it with
    /// the dense-only layout when absent. An existing collection whose
    /// `dense` vector size differs from `dense_dim` is a boot error —
    /// same "reindex required" contract `SearchEngine::open` enforces
    /// on the metadata side. `bm25` selects the lexical index ensured at
    /// open: the `bm25` sparse vector is always present, the `text`
    /// payload index is added under the `fulltext` flavor (R1.3).
    pub async fn open(
        url: &str,
        collection: &str,
        dense_dim: usize,
        bm25: &Bm25Config,
        multivec: &MultivecConfig,
    ) -> Result<Self> {
        Self::open_with_token_dim(
            url,
            collection,
            dense_dim,
            ragnarok_inference::COLBERT_DIM,
            bm25,
            multivec,
        )
        .await
    }

    /// [`open`] with an explicit token-row width for the `colbert`
    /// multivector (#60): ONNX models store NATIVE hidden-dim rows
    /// (e.g. 1024 for bge-m3) instead of the legacy strided 128d
    /// resample. An existing collection whose `colbert` width differs
    /// is refused with a reindex instruction — never silently reused.
    pub async fn open_with_token_dim(
        url: &str,
        collection: &str,
        dense_dim: usize,
        token_dim: usize,
        bm25: &Bm25Config,
        multivec: &MultivecConfig,
    ) -> Result<Self> {
        let client = Qdrant::from_url(url).build().map_err(|e| {
            Error::VectorStore(format!(
                "cannot reach qdrant at {} — is the service running? \
                 (see docs/deployment.md): {e}",
                scrub_url(url)
            ))
        })?;
        check_server_version(&client, url).await?;
        let engine = Self {
            client,
            collection: collection.to_string(),
            bm25: bm25.clone(),
            multivec: multivec.clone(),
            token_dim,
        };
        if !engine
            .client
            .collection_exists(engine.collection.as_str())
            .await
            .map_err(qdrant_err)?
        {
            engine.create_collection(dense_dim).await?;
        } else {
            engine.verify_collection(dense_dim).await?;
        }
        engine.ensure_doc_id_index().await?;
        engine.ensure_bm25_sparse().await?;
        engine.ensure_multivec().await?;
        if bm25.flavor == Bm25Flavor::Fulltext {
            engine.ensure_text_index(&bm25.language).await?;
        }
        Ok(engine)
    }

    /// Same as [`open`]; kept for call-site clarity.
    pub async fn create(
        url: &str,
        collection: &str,
        dense_dim: usize,
        bm25: &Bm25Config,
        multivec: &MultivecConfig,
    ) -> Result<Self> {
        Self::open(url, collection, dense_dim, bm25, multivec).await
    }

    /// Connect for READ-ONLY inspection (`storage-report`): builds the
    /// client and checks the server version, but never creates or
    /// verifies the collection — a diagnostic must not write.
    pub async fn inspect(url: &str, collection: &str) -> Result<Self> {
        let client = Qdrant::from_url(url).build().map_err(|e| {
            Error::VectorStore(format!(
                "cannot reach qdrant at {} — is the service running? \
                 (see docs/deployment.md): {e}",
                scrub_url(url)
            ))
        })?;
        check_server_version(&client, url).await?;
        Ok(Self {
            client,
            collection: collection.to_string(),
            bm25: Bm25Config::default(),
            multivec: MultivecConfig::default(),
            token_dim: ragnarok_inference::COLBERT_DIM,
        })
    }

    /// What qdrant actually reports about the collection — counts and
    /// config, no byte accounting (the server does not expose per-vector
    /// storage sizes over the API; byte estimates are derived by the
    /// caller, see `ragnarok_core::storage_report`). `None` when the
    /// collection does not exist yet.
    pub async fn collection_stats(&self) -> Result<Option<CollectionStats>> {
        if !self
            .client
            .collection_exists(self.collection.as_str())
            .await
            .map_err(qdrant_err)?
        {
            return Ok(None);
        }
        let info = self.collection_info().await?;
        let dense_params = info
            .config
            .clone()
            .and_then(|c| c.params)
            .and_then(|p| p.vectors_config)
            .and_then(|v| v.config)
            .and_then(|c| match c {
                vectors_config::Config::ParamsMap(map) => map.map.get(VEC_DENSE).cloned(),
                _ => None,
            });
        let colbert_dim = info
            .config
            .and_then(|c| c.params)
            .and_then(|p| p.vectors_config)
            .and_then(|v| v.config)
            .and_then(|c| match c {
                vectors_config::Config::ParamsMap(map) => map.map.get(VEC_COLBERT).map(|p| p.size),
                _ => None,
            });
        Ok(Some(CollectionStats {
            points_count: info.points_count.unwrap_or(0),
            segments_count: info.segments_count,
            indexed_vectors_count: info.indexed_vectors_count.unwrap_or(0),
            vector_dim: dense_params.as_ref().map(|p| p.size),
            colbert_dim,
            quantized: dense_params
                .map(|p| p.quantization_config.is_some())
                .unwrap_or(false),
        }))
    }

    /// Server version reported by `health_check` (for the boot summary).
    pub async fn server_version(&self) -> Result<String> {
        Ok(self
            .client
            .health_check()
            .await
            .map_err(qdrant_err)?
            .version)
    }

    /// Cheap liveness probe for `/metrics` — one `health_check` call.
    pub async fn is_up(&self) -> bool {
        self.client.health_check().await.is_ok()
    }

    /// Named-vector params for the `colbert` multivector (R2.4/#60) —
    /// the R2.1 spike's verified shape with a per-embedder row width
    /// (`self.token_dim`: native hidden dim for ONNX, 128 for synthetic
    /// hashing rows): `Dot` distance (rows are L2-normalized so dot ==
    /// cosine), `max_sim` comparator, turbo4 on-disk storage, no HNSW
    /// graph (`m=0` — exact scan while multivec is rescore-only),
    /// `memory=Cold`.
    fn colbert_vector_params(&self) -> VectorParamsBuilder {
        VectorParamsBuilder::new(self.token_dim as u64, Distance::Dot)
            .datatype(Datatype::Turbo4)
            .multivector_config(MultiVectorConfig {
                comparator: MultiVectorComparator::MaxSim as i32,
            })
            .hnsw_config(HnswConfigDiffBuilder::default().m(0))
            .memory(Memory::Cold)
    }

    async fn create_collection(&self, dense_dim: usize) -> Result<()> {
        let mut vectors = VectorsConfigBuilder::default();
        vectors.add_named_vector_params(
            VEC_DENSE,
            VectorParamsBuilder::new(dense_dim as u64, Distance::Cosine)
                .hnsw_config(
                    HnswConfigDiffBuilder::default()
                        .m(16)
                        .ef_construct(128)
                        .full_scan_threshold(10_000),
                )
                // int8 quantization must stay in RAM — qdrant refuses
                // disk placement for int8 without rescore access.
                .quantization_config(quantization_config::Quantization::Scalar(
                    ScalarQuantizationBuilder::default()
                        .quantile(0.99)
                        .always_ram(true)
                        .into(),
                )),
        );
        if self.multivec.enabled {
            vectors.add_named_vector_params(VEC_COLBERT, self.colbert_vector_params());
        }
        self.client
            .create_collection(
                CreateCollectionBuilder::new(&self.collection)
                    .vectors_config(vectors)
                    .sparse_vectors_config(sparse_vector_config()),
            )
            .await
            .map_err(qdrant_err)?;
        Ok(())
    }

    /// Idempotent upgrade path (R1.2): collections created before the
    /// BM25 channel existed get the named sparse vector `bm25` added via
    /// `create_vector_name` (`PUT /collections/{c}/vectors/{v}`) —
    /// `update_collection` only modifies params of vectors that already
    /// exist. Existing points simply carry no `bm25` values until
    /// reindexed (they never match lexical queries; R1.7's refresh can
    /// backfill).
    async fn ensure_bm25_sparse(&self) -> Result<()> {
        let info = self
            .client
            .collection_info(self.collection.as_str())
            .await
            .map_err(qdrant_err)?
            .result
            .ok_or_else(|| Error::VectorStore("qdrant: empty collection info".into()))?;
        let has_bm25 = info
            .config
            .and_then(|c| c.params)
            .and_then(|p| p.sparse_vectors_config)
            .map(|s| s.map.contains_key(VEC_BM25))
            .unwrap_or(false);
        if has_bm25 {
            return Ok(());
        }
        self.client
            .create_vector_name(
                CreateVectorNameRequestBuilder::new(
                    self.collection.as_str(),
                    VEC_BM25,
                    SparseVectorCreationConfigBuilder::new(),
                )
                .wait(true),
            )
            .await
            .map_err(qdrant_err)?;
        Ok(())
    }

    /// Multivec upgrade path (R2.4): collections created before the
    /// `colbert` vector existed get it added via `create_vector_name`
    /// (immutable props: size/distance/comparator/datatype) followed by
    /// an `update_collection` params diff for the mutable ones
    /// (`hnsw m=0`, `memory=Cold`) — `create_vector_name`'s creation
    /// config carries no index/memory fields. Points written before
    /// the vector existed simply carry no `colbert` rows until
    /// reindexed; missing multivec on a point scores zero in rescore
    /// (verified in tests).
    async fn ensure_multivec(&self) -> Result<()> {
        if !self.multivec.enabled {
            return Ok(());
        }
        let info = self
            .client
            .collection_info(self.collection.as_str())
            .await
            .map_err(qdrant_err)?
            .result
            .ok_or_else(|| Error::VectorStore("qdrant: empty collection info".into()))?;
        let existing_colbert = info
            .config
            .and_then(|c| c.params)
            .and_then(|p| p.vectors_config)
            .and_then(|v| v.config)
            .and_then(|c| match c {
                vectors_config::Config::ParamsMap(map) => map.map.get(VEC_COLBERT).cloned(),
                _ => None,
            });
        if let Some(params) = existing_colbert {
            if params.size as usize != self.token_dim {
                return Err(Error::Internal(format!(
                    "multivec token dimension changed: collection '{}' was built with \
                     {}-dim colbert rows but the active embedder produces {}-dim rows — \
                     reindex required: stop the daemon and run \
                     `ragnarok reset-index-locks --yes` (drops the qdrant collection), \
                     then start and reindex",
                    self.collection, params.size, self.token_dim
                )));
            }
            return Ok(());
        }
        self.client
            .create_vector_name(
                CreateVectorNameRequestBuilder::new(
                    self.collection.as_str(),
                    VEC_COLBERT,
                    DenseVectorCreationConfigBuilder::new(self.token_dim as u64, Distance::Dot)
                        .multivector_config(MultiVectorConfig {
                            comparator: MultiVectorComparator::MaxSim as i32,
                        })
                        .datatype(Datatype::Turbo4),
                )
                .wait(true),
            )
            .await
            .map_err(qdrant_err)?;
        // mutable params the creation config cannot carry
        let mut map = HashMap::new();
        map.insert(
            VEC_COLBERT.to_string(),
            VectorParamsDiffBuilder::default()
                .hnsw_config(HnswConfigDiffBuilder::default().m(0))
                .memory(Memory::Cold)
                .build(),
        );
        self.client
            .update_collection(
                UpdateCollectionBuilder::new(self.collection.as_str()).vectors_config(
                    VectorsConfigDiff {
                        config: Some(vectors_config_diff::Config::ParamsMap(
                            VectorParamsDiffMap { map },
                        )),
                    },
                ),
            )
            .await
            .map_err(qdrant_err)?;
        Ok(())
    }

    /// `fulltext` flavor (R1.3): a `text` payload field index with word
    /// tokenizer + lowercase + Snowball stemming (`language`) + server-
    /// side BM25 scoring. Idempotent — skips when the schema already
    /// carries the field. Points upserted before the index existed get
    /// indexed retroactively by qdrant's optimizer.
    async fn ensure_text_index(&self, language: &str) -> Result<()> {
        let info = self
            .client
            .collection_info(self.collection.as_str())
            .await
            .map_err(qdrant_err)?
            .result
            .ok_or_else(|| Error::VectorStore("qdrant: empty collection info".into()))?;
        if info.payload_schema.contains_key(FIELD_TEXT) {
            return Ok(());
        }
        let params = TextIndexParamsBuilder::new(TokenizerType::Word)
            .lowercase(true)
            .snowball_stemmer(language.to_string())
            .bm25_scoring()
            .build();
        self.client
            .create_field_index(
                CreateFieldIndexCollectionBuilder::new(
                    self.collection.as_str(),
                    FIELD_TEXT,
                    FieldType::Text,
                )
                .field_index_params(payload_index_params::IndexParams::TextIndexParams(params))
                .wait(true),
            )
            .await
            .map_err(qdrant_err)?;
        Ok(())
    }

    /// Refuse to open a collection built for a different embedding model —
    /// the vector space is model-bound, same contract as `vector_dim`.
    async fn verify_collection(&self, dense_dim: usize) -> Result<()> {
        let info = self
            .client
            .collection_info(self.collection.as_str())
            .await
            .map_err(qdrant_err)?
            .result
            .ok_or_else(|| Error::VectorStore("qdrant: empty collection info".into()))?;
        let stored = info
            .config
            .and_then(|c| c.params)
            .and_then(|p| p.vectors_config)
            .and_then(|v| v.config)
            .and_then(|c| match c {
                vectors_config::Config::ParamsMap(map) => map.map.get(VEC_DENSE).map(|p| p.size),
                _ => None,
            });
        match stored {
            Some(size) if size as usize == dense_dim => Ok(()),
            Some(size) => Err(Error::Internal(format!(
                "embedding dimension changed: vector collection was built with \
                 {size}d vectors but the active model produces {dense_dim}d — \
                 switch the model back, or stop the daemon and run \
                 `ragnarok reset-index-locks --yes` (clears the vector_dim lock \
                 and drops the qdrant collection), then start and reindex"
            ))),
            None => Err(Error::VectorStore(format!(
                "qdrant: collection '{}' has no '{VEC_DENSE}' named vector",
                self.collection
            ))),
        }
    }

    /// Payload index on `doc_id` — scope-filtered traversals depend on it.
    /// Idempotent: skipped when the schema already lists the field.
    async fn ensure_doc_id_index(&self) -> Result<()> {
        let info = self
            .client
            .collection_info(self.collection.as_str())
            .await
            .map_err(qdrant_err)?
            .result
            .ok_or_else(|| Error::VectorStore("qdrant: empty collection info".into()))?;
        if info.payload_schema.contains_key(PAYLOAD_DOC_ID) {
            return Ok(());
        }
        self.client
            .create_field_index(
                CreateFieldIndexCollectionBuilder::new(
                    self.collection.as_str(),
                    PAYLOAD_DOC_ID,
                    FieldType::Keyword,
                )
                .wait(true),
            )
            .await
            .map_err(qdrant_err)?;
        Ok(())
    }

    /// Insert or replace the dense vector of one chunk. `doc_id` goes
    /// into the point payload so scoped searches can push a `match_any`
    /// filter into the traversal. The signature still receives the full
    /// [`EmbeddingOutput`] — `.dense` always, `.tokens` rows when
    /// `[multivec] enabled` (R2.4).
    pub async fn upsert(&self, id: ChunkId, doc_id: &str, triple: &EmbeddingOutput) -> Result<()> {
        self.upsert_batch(&[(id, doc_id, triple)]).await
    }

    /// Batched [`upsert`](Self::upsert) — one `upsert_points` call per
    /// invocation (chunked server-side for large docs).
    pub async fn upsert_batch(&self, items: &[(ChunkId, &str, &EmbeddingOutput)]) -> Result<()> {
        let owned: Vec<ChunkVector<'_>> = items
            .iter()
            .map(|(id, doc_id, t)| ChunkVector {
                id: *id,
                doc_id,
                triple: t,
                bm25: &[],
                text: None,
            })
            .collect();
        self.upsert_chunks(&owned).await
    }

    /// Batched upsert carrying dense + BM25 sparse vectors on the same
    /// point (R1.2) — a point upsert replaces the whole point, so both
    /// named vectors must ride one call. `bm25` empty omits the sparse
    /// vector (the point then never matches lexical queries).
    pub async fn upsert_chunks(&self, items: &[ChunkVector<'_>]) -> Result<()> {
        if items.is_empty() {
            return Ok(());
        }
        if self.multivec.enabled {
            for item in items {
                if let Some(rows) = item
                    .triple
                    .tokens
                    .as_ref()
                    .map(|t| &t.rows)
                    .filter(|r| !r.is_empty())
                {
                    if let Some(row) = rows.iter().find(|r| r.len() != self.token_dim) {
                        return Err(Error::Internal(format!(
                            "multivec row width {} != collection token_dim {} — \
                             embedder/store representation mismatch (#60)",
                            row.len(),
                            self.token_dim
                        )));
                    }
                }
            }
        }
        let points: Vec<PointStruct> = items
            .iter()
            .map(|item| {
                let mut named: HashMap<String, Vector> = HashMap::new();
                named.insert(VEC_DENSE.to_string(), item.triple.dense.as_slice().into());
                if !item.bm25.is_empty() {
                    named.insert(VEC_BM25.to_string(), item.bm25.into());
                }
                // R2.4: selected token rows ride the point as the
                // `colbert` multivector. Empty row sets (whitespace
                // chunks, multivec disabled, remote backend) omit the
                // vector — the point keeps dense+bm25 and simply has
                // no late-interaction representation.
                if self.multivec.enabled {
                    if let Some(rows) = item
                        .triple
                        .tokens
                        .as_ref()
                        .map(|t| &t.rows)
                        .filter(|r| !r.is_empty())
                    {
                        named.insert(
                            VEC_COLBERT.to_string(),
                            MultiDenseVector::from(rows.clone()).into(),
                        );
                    }
                }
                let mut payload = serde_json::Map::new();
                payload.insert(PAYLOAD_DOC_ID.into(), (*item.doc_id).into());
                if let Some(text) = item.text {
                    payload.insert(FIELD_TEXT.into(), (*text).into());
                }
                PointStruct::new(point_id(item.id), Vectors::from(named), payload)
            })
            .collect();
        self.client
            .upsert_points_chunked(
                UpsertPointsBuilder::new(self.collection.as_str(), points).wait(true),
                256,
            )
            .await
            .map_err(qdrant_err)?;
        Ok(())
    }

    /// Rewrite only the `bm25` named sparse vector on existing points
    /// (R1.7 IDF refresh). `update_vectors` leaves every other named
    /// vector — including `dense` — untouched. #62: qdrant's batch
    /// `update_vectors` errors on a missing point ("No point with id
    /// ... found") instead of skipping it, so on batch failure we retry
    /// per point and skip ids that no longer exist (fully-deduped
    /// chunks never had a point; concurrent deletes can remove one
    /// mid-refresh). The refresh is safe over a changing corpus.
    pub async fn update_bm25_vectors(&self, items: &[(ChunkId, Vec<(u32, f32)>)]) -> Result<()> {
        for chunk in items.chunks(256) {
            let points: Vec<PointVectors> = chunk
                .iter()
                .map(|(id, bm25)| bm25_point(*id, bm25))
                .collect();
            if self
                .client
                .update_vectors(
                    UpdatePointVectorsBuilder::new(self.collection.as_str(), points).wait(true),
                )
                .await
                .is_ok()
            {
                continue;
            }
            // one missing point fails the whole batch — retry
            // individually so surviving points still update
            for (id, bm25) in chunk {
                let point = vec![bm25_point(*id, bm25)];
                if let Err(e) = self
                    .client
                    .update_vectors(
                        UpdatePointVectorsBuilder::new(self.collection.as_str(), point).wait(true),
                    )
                    .await
                {
                    if self.point_exists(*id).await? {
                        return Err(qdrant_err(e));
                    }
                    // point was deleted between refresh read and write
                }
            }
        }
        Ok(())
    }

    /// Whether a chunk's point still exists in the collection.
    async fn point_exists(&self, id: ChunkId) -> Result<bool> {
        let resp = self
            .client
            .get_points(
                GetPointsBuilder::new(self.collection.as_str(), vec![point_id(id)])
                    .with_vectors(false)
                    .with_payload(false),
            )
            .await
            .map_err(qdrant_err)?;
        Ok(!resp.result.is_empty())
    }

    /// Read back the `bm25` sparse vectors of the given chunks — used by
    /// refresh tests and diagnostics; not on the query path.
    pub async fn bm25_vectors(&self, ids: &[ChunkId]) -> Result<Vec<(ChunkId, Vec<(u32, f32)>)>> {
        if ids.is_empty() {
            return Ok(Vec::new());
        }
        let resp = self
            .client
            .get_points(
                GetPointsBuilder::new(
                    self.collection.as_str(),
                    ids.iter().map(|id| point_id(*id)).collect::<Vec<_>>(),
                )
                .with_vectors(true)
                .with_payload(false),
            )
            .await
            .map_err(qdrant_err)?;
        let mut out = Vec::with_capacity(resp.result.len());
        for rec in resp.result {
            let Some(id) = rec.id.as_ref().and_then(chunk_id) else {
                continue;
            };
            let sparse = rec
                .vectors
                .and_then(|v| v.vectors_options)
                .and_then(|o| match o {
                    vectors_output::VectorsOptions::Vectors(named) => {
                        named.vectors.get(VEC_BM25).cloned()
                    }
                    _ => None,
                })
                .and_then(|v| v.vector)
                .and_then(|o| match o {
                    vector_output::Vector::Sparse(s) => Some(s),
                    _ => None,
                });
            if let Some(s) = sparse {
                let pairs: Vec<(u32, f32)> = s.indices.into_iter().zip(s.values).collect();
                out.push((id, pairs));
            }
        }
        Ok(out)
    }

    /// Test-only read-back of a point's `colbert` rows (R2.4 tests).
    #[cfg(test)]
    pub(crate) async fn colbert_rows_of(&self, id: ChunkId) -> Option<Vec<Vec<f32>>> {
        let resp = self
            .client
            .get_points(
                GetPointsBuilder::new(self.collection.as_str(), vec![point_id(id)])
                    .with_vectors(true)
                    .with_payload(false),
            )
            .await
            .ok()?;
        resp.result
            .into_iter()
            .next()
            .and_then(|r| r.vectors)
            .and_then(|v| v.vectors_options)
            .and_then(|o| match o {
                vectors_output::VectorsOptions::Vectors(named) => {
                    named.vectors.get(VEC_COLBERT).cloned()
                }
                _ => None,
            })
            .and_then(|v| v.vector)
            .and_then(|o| match o {
                vector_output::Vector::MultiDense(m) => Some(
                    m.vectors
                        .into_iter()
                        .map(|d| d.data)
                        .collect::<Vec<Vec<f32>>>(),
                ),
                _ => None,
            })
    }

    /// Delete one chunk's point.
    pub async fn remove(&self, id: ChunkId) -> Result<()> {
        self.remove_many(&[id]).await
    }

    /// Delete many chunk points in one call.
    pub async fn remove_many(&self, ids: &[ChunkId]) -> Result<()> {
        if ids.is_empty() {
            return Ok(());
        }
        self.client
            .delete_points(
                qdrant_client::qdrant::DeletePointsBuilder::new(self.collection.as_str())
                    .points(ids.iter().map(|id| point_id(*id)).collect::<Vec<_>>())
                    .wait(true),
            )
            .await
            .map_err(qdrant_err)?;
        Ok(())
    }

    /// Whether the `colbert` multivector channel is enabled (R2.4) —
    /// query-side rescore (R2.5) gates on this.
    pub fn multivec_enabled(&self) -> bool {
        self.multivec.enabled
    }

    /// Top-k nearest neighbours on the dense vector, optionally
    /// restricted by a payload filter (scope enforcement).
    pub async fn dense_search(
        &self,
        query: &[f32],
        k: usize,
        filter: Option<Filter>,
    ) -> Result<Vec<ScoredPoint>> {
        let mut req = QueryPointsBuilder::new(self.collection.as_str())
            .query(query.to_vec())
            .using(VEC_DENSE)
            .limit(k as u64)
            .with_payload(false);
        if let Some(f) = filter {
            req = req.filter(f);
        }
        let resp = self.client.query(req).await.map_err(qdrant_err)?;
        Ok(resp
            .result
            .iter()
            .filter_map(|p| {
                p.id.as_ref()
                    .and_then(chunk_id)
                    .map(|id| ScoredPoint { id, score: p.score })
            })
            .collect())
    }

    /// BM25 lexical candidates, dispatched on the configured flavor
    /// (R1.2/R1.3): `Sparse` runs the app-side `(index, weight)` vector
    /// from [`crate::bm25::query_vector`] against the `bm25` named
    /// vector — the stored document vectors already carry `idf ·
    /// tf_sat`, so the dot product is textbook BM25. `Text` issues a
    /// server-side `TextQuery` against the `text` payload index with the
    /// configured k1/b. Same scope-filter machinery as dense.
    pub async fn bm25_search(
        &self,
        query: Bm25Query,
        k: usize,
        filter: Option<Filter>,
    ) -> Result<Vec<ScoredPoint>> {
        if k == 0 {
            return Ok(Vec::new());
        }
        let (q, using): (Query, &str) = match (self.bm25.flavor, query) {
            (Bm25Flavor::Sparse, Bm25Query::Sparse(v)) if !v.is_empty() => (v.into(), VEC_BM25),
            (Bm25Flavor::Sparse, _) => return Ok(Vec::new()),
            (Bm25Flavor::Fulltext, Bm25Query::Text(t)) if !t.trim().is_empty() => (
                TextQueryBuilder::new(t)
                    .k(self.bm25.k1)
                    .b(self.bm25.b)
                    .build()
                    .into(),
                FIELD_TEXT,
            ),
            (Bm25Flavor::Fulltext, _) => return Ok(Vec::new()),
        };
        let mut req = QueryPointsBuilder::new(self.collection.as_str())
            .query(q)
            .using(using)
            .limit(k as u64)
            .with_payload(false);
        if let Some(f) = filter {
            req = req.filter(f);
        }
        let resp = self.client.query(req).await.map_err(qdrant_err)?;
        Ok(resp
            .result
            .iter()
            .filter_map(|p| {
                p.id.as_ref()
                    .and_then(chunk_id)
                    .map(|id| ScoredPoint { id, score: p.score })
            })
            .collect())
    }

    /// Translate a resolved [`Permitted`] into a qdrant payload filter:
    /// whitelist → `doc_id ∈ allow` must-match, blacklist →
    /// `doc_id ∉ deny` must-not. Both clauses live in one `Filter`, so the
    /// traversal never visits out-of-scope candidates.
    pub fn scope_filter(perm: &Permitted) -> Option<Filter> {
        let mut filter = Filter::default();
        if let Some(allow) = &perm.allow {
            filter.must = vec![Condition::matches(
                PAYLOAD_DOC_ID,
                MatchValue::from(allow.iter().cloned().collect::<Vec<String>>()),
            )];
        }
        if !perm.deny.is_empty() {
            filter.must_not = vec![Condition::matches(
                PAYLOAD_DOC_ID,
                MatchValue::from(perm.deny.iter().cloned().collect::<Vec<String>>()),
            )];
        }
        (!filter.must.is_empty() || !filter.must_not.is_empty()).then_some(filter)
    }

    /// MaxSim rescore over an explicit candidate set (R2.5), in the
    /// R2.1-verified composed shape: a dense `prefetch` restricted to
    /// `ids` via `has_id` (+ the scope `filter` merged into `must` —
    /// defense-in-depth, rescore must never see out-of-scope points)
    /// feeds the multivec main query, so MaxSim runs over exactly the
    /// fused window instead of scanning the whole collection's token
    /// rows. `dense_query` only steers the prefetch traversal — the
    /// `has_id` filter bound makes its scores irrelevant. Points
    /// without stored rows are absent from the result. Returns
    /// `Ok(vec![])` when multivec is disabled or inputs are empty.
    pub async fn colbert_search(
        &self,
        dense_query: &[f32],
        query_rows: &[Vec<f32>],
        ids: &[ChunkId],
        filter: Option<Filter>,
    ) -> Result<Vec<ScoredPoint>> {
        if !self.multivec.enabled || query_rows.is_empty() || ids.is_empty() {
            return Ok(Vec::new());
        }
        if let Some(row) = query_rows.iter().find(|r| r.len() != self.token_dim) {
            return Err(Error::Internal(format!(
                "multivec query row width {} != collection token_dim {} — \
                 embedder/store representation mismatch (#60)",
                row.len(),
                self.token_dim
            )));
        }
        let mut f = filter.unwrap_or_default();
        f.must.push(Condition::has_id(
            ids.iter().map(|id| point_id(*id)).collect::<Vec<_>>(),
        ));
        let prefetch = PrefetchQueryBuilder::default()
            .query(dense_query.to_vec())
            .using(VEC_DENSE)
            .limit(ids.len() as u64)
            .filter(f.clone())
            .build();
        let resp = self
            .client
            .query(
                QueryPointsBuilder::new(self.collection.as_str())
                    .prefetch(vec![prefetch])
                    .query(Query::new_nearest(query_rows.to_vec()))
                    .using(VEC_COLBERT)
                    .limit(ids.len() as u64)
                    .filter(f)
                    .with_payload(false),
            )
            .await
            .map_err(qdrant_err)?;
        Ok(resp
            .result
            .iter()
            .filter_map(|p| {
                p.id.as_ref()
                    .and_then(chunk_id)
                    .map(|id| ScoredPoint { id, score: p.score })
            })
            .collect())
    }

    /// Fetch the dense vectors of the given chunks — used by the MMR
    /// diversification stage for cosine similarity between candidates.
    pub async fn dense_vectors(&self, ids: &[ChunkId]) -> Result<Vec<(ChunkId, Vec<f32>)>> {
        if ids.is_empty() {
            return Ok(Vec::new());
        }
        let resp = self
            .client
            .get_points(
                GetPointsBuilder::new(
                    self.collection.as_str(),
                    ids.iter().map(|id| point_id(*id)).collect::<Vec<_>>(),
                )
                .with_vectors(true)
                .with_payload(false),
            )
            .await
            .map_err(qdrant_err)?;
        let mut out = Vec::with_capacity(resp.result.len());
        for rec in resp.result {
            let Some(id) = rec.id.as_ref().and_then(chunk_id) else {
                continue;
            };
            let dense = rec
                .vectors
                .and_then(|v| v.vectors_options)
                .and_then(|o| match o {
                    vectors_output::VectorsOptions::Vectors(named) => {
                        named.vectors.get(VEC_DENSE).cloned()
                    }
                    _ => None,
                })
                .and_then(|v| v.vector)
                .and_then(|o| match o {
                    vector_output::Vector::Dense(d) => Some(d.data),
                    _ => None,
                });
            if let Some(data) = dense {
                out.push((id, data));
            }
        }
        Ok(out)
    }

    /// Number of points in the collection.
    pub async fn len(&self) -> usize {
        self.collection_info()
            .await
            .map(|i| i.points_count.unwrap_or(0) as usize)
            .unwrap_or(0)
    }

    /// Number of indexed (HNSW) vectors — diagnostics only.
    pub async fn indexed_len(&self) -> usize {
        self.collection_info()
            .await
            .map(|i| i.indexed_vectors_count.unwrap_or(0) as usize)
            .unwrap_or(0)
    }

    pub async fn is_empty(&self) -> bool {
        self.len().await == 0
    }

    async fn collection_info(&self) -> Result<qdrant_client::qdrant::CollectionInfo> {
        self.client
            .collection_info(self.collection.as_str())
            .await
            .map_err(qdrant_err)?
            .result
            .ok_or_else(|| Error::VectorStore("qdrant: empty collection info".into()))
    }

    /// Durability is the server's job (WAL + replication) — nothing to
    /// flush locally. Kept for call-site compatibility; returns `Ok`.
    pub async fn snapshot(&self) -> Result<()> {
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn triple(seed: f32) -> EmbeddingOutput {
        let mut dense = vec![0.0f32; 1024];
        for (i, d) in dense.iter_mut().enumerate() {
            *d = ((i as f32 * 0.37) + seed).sin();
        }
        let n: f32 = dense.iter().map(|x| x * x).sum::<f32>().sqrt();
        dense.iter_mut().for_each(|x| *x /= n);
        let mut row = vec![0.0f32; 128];
        for (j, v) in row.iter_mut().enumerate() {
            *v = ((j as f32 * 0.13) + seed).sin();
        }
        let n: f32 = row.iter().map(|x| x * x).sum::<f32>().sqrt();
        row.iter_mut().for_each(|x| *x /= n);
        EmbeddingOutput {
            dense,
            tokens: Some(ragnarok_core::TokenEmbeddings { rows: vec![row] }),
        }
    }

    #[test]
    fn rrf_fuses_lists() {
        let a = ScoredPoint {
            id: ChunkId::new(),
            score: 0.9,
        };
        let b = ScoredPoint {
            id: ChunkId::new(),
            score: 0.5,
        };
        let fused = reciprocal_rank_fusion(&[&[a, b], &[b, a]], 60.0);
        assert!(fused.iter().all(|p| p.score > 0.0));
        assert_eq!(fused.len(), 2);
    }

    #[test]
    fn weighted_rrf_scales_channel_contribution() {
        // hand-computed: k=60, ranks start at 1 → term = w/(60+rank)
        // doc A: dense rank1 (w=1) + bm25 rank2 (w=3) → 1/61 + 3/62
        // doc B: dense rank2 (w=1) only             → 1/62
        // doc C: bm25 rank1 (w=3) only               → 3/61
        let a = ScoredPoint {
            id: ChunkId::new(),
            score: 0.0,
        };
        let b = ScoredPoint {
            id: ChunkId::new(),
            score: 0.0,
        };
        let c = ScoredPoint {
            id: ChunkId::new(),
            score: 0.0,
        };
        let dense = [a, b];
        let bm25 = [c, a];
        let fused = reciprocal_rank_fusion_weighted(
            &[(1.0, dense.as_slice()), (3.0, bm25.as_slice())],
            60.0,
        );
        let score = |id| fused.iter().find(|p| p.id == id).unwrap().score;
        let expected_a = 1.0 / 61.0 + 3.0 / 62.0;
        let expected_b = 1.0 / 62.0;
        let expected_c = 3.0 / 61.0;
        assert!(
            (score(a.id) - expected_a).abs() < 1e-6,
            "{} vs {expected_a}",
            score(a.id)
        );
        assert!((score(b.id) - expected_b).abs() < 1e-6);
        assert!((score(c.id) - expected_c).abs() < 1e-6);
        // A (≈0.0648) beats C (≈0.0492): appearing in BOTH lists at
        // moderate weight outranks a single triple-weighted top rank —
        // and B's lone dense rank-2 (≈0.0161) trails both.
        assert_eq!(fused[0].id, a.id);
        assert_eq!(fused[1].id, c.id);
        // weight 0 contributes nothing — same as an empty list
        let fused0 = reciprocal_rank_fusion_weighted(
            &[(1.0, dense.as_slice()), (0.0, bm25.as_slice())],
            60.0,
        );
        assert!(fused0.iter().all(|p| p.id != c.id));
    }

    #[test]
    fn maxsim_scores_best_token_matches() {
        let q = vec![vec![1.0, 0.0], vec![0.0, 1.0]];
        let doc = vec![vec![0.9, 0.1], vec![0.0, 0.99]];
        let s = maxsim(&q, &doc);
        assert!(s > 0.9 && s <= 1.0);
        assert_eq!(maxsim(&[], &doc), 0.0);
        assert_eq!(maxsim(&q, &[]), 0.0);
    }

    #[test]
    fn parse_version_extracts_major_minor() {
        assert_eq!(parse_version("1.21.0"), Some((1, 21)));
        assert_eq!(parse_version("v1.20.3"), Some((1, 20)));
        assert_eq!(parse_version("1.21.0-rc.1"), Some((1, 21)));
        assert_eq!(parse_version(""), None);
        assert_eq!(parse_version("1"), None);
        assert_eq!(parse_version("x.y.z"), None);
    }

    /// Fresh collection per test; `VectorEngine::open` creates it with
    /// the production dense-only layout.
    async fn engine(prefix: &str) -> (ragnarok_testsupport::QdrantTestCollection, VectorEngine) {
        let q = ragnarok_testsupport::qdrant().await;
        let col = q.reserve(prefix);
        let e = VectorEngine::open(
            q.grpc_url(),
            col.name(),
            1024,
            &Default::default(),
            &Default::default(),
        )
        .await
        .unwrap();
        (col, e)
    }

    #[tokio::test]
    async fn engine_roundtrip_dense() {
        let (_col, e) = engine("vec_roundtrip").await;
        let a = ChunkId::new();
        let b = ChunkId::new();
        e.upsert(a, "doc-a", &triple(0.0)).await.unwrap();
        e.upsert(b, "doc-b", &triple(9.0)).await.unwrap();
        assert_eq!(e.len().await, 2);

        let q = triple(0.0);
        let dense_hits = e.dense_search(&q.dense, 5, None).await.unwrap();
        assert_eq!(dense_hits.first().unwrap().id, a);
    }

    #[tokio::test]
    async fn remove_and_persist() {
        let q = ragnarok_testsupport::qdrant().await;
        let col = q.reserve("vec_persist");
        let a = ChunkId::new();
        {
            let e = VectorEngine::open(
                q.grpc_url(),
                col.name(),
                1024,
                &Default::default(),
                &Default::default(),
            )
            .await
            .unwrap();
            e.upsert(a, "doc-a", &triple(1.0)).await.unwrap();
            e.upsert(ChunkId::new(), "doc-b", &triple(2.0))
                .await
                .unwrap();
            e.snapshot().await.unwrap();
        }
        // reopen against the same server collection — no rebuild needed
        let e = VectorEngine::open(
            q.grpc_url(),
            col.name(),
            1024,
            &Default::default(),
            &Default::default(),
        )
        .await
        .unwrap();
        assert_eq!(e.len().await, 2);
        e.remove(a).await.unwrap();
        assert_eq!(e.len().await, 1);
        let qv = triple(1.0);
        assert!(e
            .dense_search(&qv.dense, 5, None)
            .await
            .unwrap()
            .iter()
            .all(|p| p.id != a));
    }

    #[tokio::test]
    async fn scope_filter_restricts_candidates() {
        use ragnarok_core::scope::Permitted;
        use std::collections::HashSet;

        let (_col, e) = engine("vec_scope").await;
        let a = ChunkId::new();
        let b = ChunkId::new();
        e.upsert(a, "doc-a", &triple(0.0)).await.unwrap();
        e.upsert(b, "doc-b", &triple(0.05)).await.unwrap();

        let q = triple(0.0);
        // whitelist: only doc-b visible
        let perm = Permitted {
            allow: Some(HashSet::from(["doc-b".to_string()])),
            deny: HashSet::new(),
        };
        let hits = e
            .dense_search(&q.dense, 5, VectorEngine::scope_filter(&perm))
            .await
            .unwrap();
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].id, b);

        // blacklist: doc-a excluded → only doc-b remains
        let perm = Permitted {
            allow: None,
            deny: HashSet::from(["doc-a".to_string()]),
        };
        let hits = e
            .dense_search(&q.dense, 5, VectorEngine::scope_filter(&perm))
            .await
            .unwrap();
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].id, b);
        assert!(VectorEngine::scope_filter(&Permitted::all()).is_none());
    }

    #[tokio::test]
    async fn dense_vectors_roundtrip() {
        let (_col, e) = engine("vec_densevecs").await;
        let a = ChunkId::new();
        let t = triple(3.0);
        e.upsert(a, "doc-a", &t).await.unwrap();
        let got = e.dense_vectors(&[a]).await.unwrap();
        assert_eq!(got.len(), 1);
        assert_eq!(got[0].0, a);
        assert_eq!(got[0].1, t.dense);
    }
    // ---- R2.4: colbert multivector storage --------------------------------

    fn multivec_on() -> MultivecConfig {
        MultivecConfig {
            enabled: true,
            ..Default::default()
        }
    }

    async fn engine_mv(prefix: &str) -> (ragnarok_testsupport::QdrantTestCollection, VectorEngine) {
        let q = ragnarok_testsupport::qdrant().await;
        let col = q.reserve(prefix);
        let e = VectorEngine::open(
            q.grpc_url(),
            col.name(),
            1024,
            &Default::default(),
            &multivec_on(),
        )
        .await
        .unwrap();
        (col, e)
    }

    /// Read back the `colbert` multivector of one point as dense rows.
    async fn colbert_rows(e: &VectorEngine, id: ChunkId) -> Option<Vec<Vec<f32>>> {
        e.colbert_rows_of(id).await
    }

    #[tokio::test]
    async fn multivec_roundtrip() {
        let (_col, e) = engine_mv("vec_mv_rt").await;
        let a = ChunkId::new();
        let t = triple(4.0);
        let expected = t.tokens.as_ref().unwrap().rows.clone();
        e.upsert(a, "doc-a", &t).await.unwrap();

        let rows = colbert_rows(&e, a).await.expect("colbert vector missing");
        assert_eq!(rows.len(), expected.len());
        for (got, want) in rows.iter().zip(expected.iter()) {
            assert_eq!(got.len(), 128);
            // turbo4 is a 4-bit quantization — rows round-trip
            // approximately, not bit-exact
            let dot: f32 = got.iter().zip(want.iter()).map(|(x, y)| x * y).sum();
            let gn: f32 = got.iter().map(|x| x * x).sum::<f32>().sqrt();
            let wn: f32 = want.iter().map(|x| x * x).sum::<f32>().sqrt();
            assert!(
                dot / (gn * wn) > 0.98,
                "quantized row diverged: cos={}",
                dot / (gn * wn)
            );
        }
    }

    #[tokio::test]
    async fn multivec_disabled_by_default() {
        let (_col, e) = engine("vec_mv_off").await;
        let a = ChunkId::new();
        e.upsert(a, "doc-a", &triple(1.0)).await.unwrap();
        assert!(colbert_rows(&e, a).await.is_none());
    }

    #[tokio::test]
    async fn multivec_empty_rows_omitted() {
        let (_col, e) = engine_mv("vec_mv_empty").await;
        let a = ChunkId::new();
        let b = ChunkId::new();
        let mut no_tokens = triple(2.0);
        no_tokens.tokens = None;
        let mut empty = triple(3.0);
        empty.tokens = Some(ragnarok_core::TokenEmbeddings { rows: vec![] });
        e.upsert(a, "doc-a", &no_tokens).await.unwrap();
        e.upsert(b, "doc-b", &empty).await.unwrap();
        assert!(colbert_rows(&e, a).await.is_none());
        assert!(colbert_rows(&e, b).await.is_none());
        // dense still round-trips — the point is not malformed
        let hits = e.dense_search(&no_tokens.dense, 5, None).await.unwrap();
        assert!(hits.iter().any(|h| h.id == a));

        // query-side tolerance: a max_sim query on `colbert` must not
        // fail on points lacking the vector — they score 0 / drop out
        // of the top-k rather than erroring (R2.5 relies on this).
        let c = ChunkId::new();
        let with_rows = triple(5.0);
        let qrows = with_rows.tokens.as_ref().unwrap().rows.clone();
        e.upsert(c, "doc-c", &with_rows).await.unwrap();
        let resp = e
            .client
            .query(
                QueryPointsBuilder::new(e.collection.as_str())
                    .query(Query::new_nearest(qrows))
                    .using(VEC_COLBERT)
                    .limit(10)
                    .with_payload(false),
            )
            .await
            .unwrap();
        let scored: Vec<(ChunkId, f32)> = resp
            .result
            .iter()
            .filter_map(|p| p.id.as_ref().and_then(chunk_id).map(|id| (id, p.score)))
            .collect();
        assert!(scored.iter().any(|(id, s)| *id == c && *s > 0.0));
        assert!(scored
            .iter()
            .all(|(id, s)| !(*id == a || *id == b) || *s <= 0.0));
    }

    #[tokio::test]
    async fn multivec_delete_removes_rows() {
        let (_col, e) = engine_mv("vec_mv_del").await;
        let a = ChunkId::new();
        let b = ChunkId::new();
        e.upsert(a, "doc-a", &triple(1.0)).await.unwrap();
        e.upsert(b, "doc-b", &triple(2.0)).await.unwrap();
        assert!(colbert_rows(&e, a).await.is_some());
        e.remove(a).await.unwrap();
        assert_eq!(e.len().await, 1);
        assert!(colbert_rows(&e, a).await.is_none());
        assert!(colbert_rows(&e, b).await.is_some());
    }

    #[tokio::test]
    async fn multivec_upgrade_adds_vector() {
        let q = ragnarok_testsupport::qdrant().await;
        let col = q.reserve("vec_mv_upg");
        {
            // collection created BEFORE multivec was enabled
            let e = VectorEngine::open(
                q.grpc_url(),
                col.name(),
                1024,
                &Default::default(),
                &MultivecConfig::default(),
            )
            .await
            .unwrap();
            e.upsert(ChunkId::new(), "doc-old", &triple(1.0))
                .await
                .unwrap();
        }
        // reopen with multivec on — ensure_multivec must add the vector
        let e = VectorEngine::open(
            q.grpc_url(),
            col.name(),
            1024,
            &Default::default(),
            &multivec_on(),
        )
        .await
        .unwrap();
        let a = ChunkId::new();
        e.upsert(a, "doc-new", &triple(2.0)).await.unwrap();
        let rows = colbert_rows(&e, a)
            .await
            .expect("colbert vector missing after upgrade");
        assert_eq!(rows.len(), 1);
    }

    /// #60: native-dim token rows (1024d for bge-m3) round-trip through
    /// the qdrant multivector; wrong-width rows are rejected loudly.
    #[tokio::test]
    async fn multivec_native_token_dim_roundtrip_and_validation() {
        let q = ragnarok_testsupport::qdrant().await;
        let col = q.reserve("vec_mv_native");
        let e = VectorEngine::open_with_token_dim(
            q.grpc_url(),
            col.name(),
            1024,
            1024,
            &Default::default(),
            &multivec_on(),
        )
        .await
        .unwrap();
        let mut t = triple(3.0);
        let mut row = vec![0.0f32; 1024];
        for (j, v) in row.iter_mut().enumerate() {
            *v = ((j as f32 * 0.11) + 3.0).sin();
        }
        let n: f32 = row.iter().map(|x| x * x).sum::<f32>().sqrt();
        row.iter_mut().for_each(|x| *x /= n);
        t.tokens = Some(ragnarok_core::TokenEmbeddings {
            rows: vec![row.clone()],
        });
        let a = ChunkId::new();
        e.upsert(a, "doc-a", &t).await.unwrap();
        let rows = colbert_rows(&e, a).await.expect("native colbert rows");
        assert_eq!(rows[0].len(), 1024);
        let dot: f32 = rows[0].iter().zip(row.iter()).map(|(x, y)| x * y).sum();
        assert!(dot > 0.98, "native 1024d row round-trips, dot={dot}");
        let stats = e.collection_stats().await.unwrap().unwrap();
        assert_eq!(
            stats.colbert_dim,
            Some(1024),
            "collection reports native token dim"
        );

        // a 128d row against a 1024d collection is an explicit error
        let err = e
            .upsert(ChunkId::new(), "doc-bad", &triple(1.0))
            .await
            .unwrap_err();
        let msg = err.to_string();
        assert!(
            msg.contains("multivec row width 128") && msg.contains("token_dim 1024"),
            "unexpected error: {msg}"
        );
    }

    /// #60: an existing collection with legacy 128d colbert rows refuses
    /// to open under a native-dim embedder with an executable reindex
    /// instruction (never silently reuses the wrong schema).
    #[tokio::test]
    async fn multivec_token_dim_schema_mismatch_is_explicit() {
        let q = ragnarok_testsupport::qdrant().await;
        let col = q.reserve("vec_mv_dim_mismatch");
        {
            let e = VectorEngine::open(
                q.grpc_url(),
                col.name(),
                1024,
                &Default::default(),
                &multivec_on(),
            )
            .await
            .unwrap();
            e.upsert(ChunkId::new(), "doc-old", &triple(1.0))
                .await
                .unwrap();
        }
        let err = VectorEngine::open_with_token_dim(
            q.grpc_url(),
            col.name(),
            1024,
            1024,
            &Default::default(),
            &multivec_on(),
        )
        .await
        .err()
        .expect("dim mismatch must refuse to open");
        let msg = err.to_string();
        assert!(
            msg.contains("multivec token dimension changed")
                && msg.contains("128")
                && msg.contains("1024")
                && msg.contains("reset-index-locks"),
            "unexpected error: {msg}"
        );
    }
    /// R2.4 measurement harness (ignored in CI): upserts `N` chunks
    /// with and without the colbert multivector against whatever
    /// qdrant testsupport resolves (set RAGNAROK_TEST_QDRANT_URL /
    /// _GRPC_URL to point at a persistent instance for `du` ground
    /// truth). Prints ingest timings; disk numbers come from the
    /// qdrant storage dir afterwards.
    #[tokio::test]
    #[ignore = "measurement harness — run explicitly"]
    async fn bench_multivec_storage() {
        const N: usize = 2000;
        const ROWS: usize = 64;

        fn fixture(seed: f32, rows: usize) -> EmbeddingOutput {
            let mut dense = vec![0.0f32; 1024];
            for (i, d) in dense.iter_mut().enumerate() {
                *d = ((i as f32 * 0.37) + seed).sin();
            }
            let n: f32 = dense.iter().map(|x| x * x).sum::<f32>().sqrt();
            dense.iter_mut().for_each(|x| *x /= n);
            let token_rows = (0..rows)
                .map(|r| {
                    let mut row = vec![0.0f32; 128];
                    for (j, v) in row.iter_mut().enumerate() {
                        *v = ((j as f32 * 0.13) + seed + r as f32 * 0.01).sin();
                    }
                    let n: f32 = row.iter().map(|x| x * x).sum::<f32>().sqrt();
                    row.iter_mut().for_each(|x| *x /= n);
                    row
                })
                .collect();
            EmbeddingOutput {
                dense,
                tokens: Some(ragnarok_core::TokenEmbeddings { rows: token_rows }),
            }
        }

        for enabled in [false, true] {
            let q = ragnarok_testsupport::qdrant().await;
            let col = q.reserve(if enabled {
                "bench_mv_on"
            } else {
                "bench_mv_off"
            });
            let cfg = MultivecConfig {
                enabled,
                ..Default::default()
            };
            let e = VectorEngine::open(q.grpc_url(), col.name(), 1024, &Default::default(), &cfg)
                .await
                .unwrap();
            let items: Vec<(ChunkId, String, EmbeddingOutput)> = (0..N)
                .map(|i| {
                    (
                        ChunkId::new(),
                        format!("doc-{}", i % 100),
                        fixture(i as f32, ROWS),
                    )
                })
                .collect();
            let start = std::time::Instant::now();
            for chunk in items.chunks(100) {
                let refs: Vec<(ChunkId, &str, &EmbeddingOutput)> = chunk
                    .iter()
                    .map(|(id, d, t)| (*id, d.as_str(), t))
                    .collect();
                e.upsert_batch(&refs).await.unwrap();
            }
            let elapsed = start.elapsed();
            println!(
                "multivec={enabled}: {N} chunks x {ROWS} rows upserted in {elapsed:?}                  ({:.0} chunks/s, {:.1} MB payload)",
                N as f64 / elapsed.as_secs_f64(),
                (N * (1024 * 4 + ROWS * 128 * 4)) as f64 / 1e6,
            );
            // keep the collection for post-hoc `du` measurement
            std::mem::forget(col);
        }
    }
}
