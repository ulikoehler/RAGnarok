//! R1.1 spike — BM25 flavor prototypes for the lexical retrieval channel.
//!
//! Selected by `RAGNAROK_SPIKE_BM25` (`app` | `qdrant` | `fulltext`); unset
//! means the channel stays on the postgres `lexical_search` path (which the
//! spike implements as flavor 4: `tsvector`/`ts_rank`). Each flavor writes to
//! a companion qdrant collection `<collection>-lexspike` so the spike never
//! touches the dense collection:
//!
//! * `app`      — sparse named vector `bm25` (modifier `idf`), vectors built
//!   app-side: `v = (k1+1)·tf / (tf + k1·(1−b+b·dl/avgdl))` per unique term.
//!   avgdl tracked from a frozen prefix (`RAGNAROK_SPIKE_AVGDL_FREEZE=<chunks>`).
//! * `qdrant`   — same collection shape, but vectors are `Document{text,
//!   model:"qdrant/bm25"}` inference objects; qdrant's own BM25 model tokenizes
//!   and weights document side; queries are `Document` too.
//! * `fulltext` — payload-only points (`{doc_id, text}`) + a `text` payload
//!   index with `word` tokenizer, lowercase, BM25 scoring; queries are
//!   `TextQuery` (`Query::Text`) against that field.
//!
//! Scope filtering rides the same `doc_id` payload filter as the dense
//! channel. All flavors are measurement scaffolding for the R1.2–R1.8 epic —
//! the report lives in `docs/redesign/`.

use crate::vector::{chunk_id, point_id, qdrant_err, ScoredPoint};
use qdrant_client::qdrant::{
    payload_index_params, vectors_config, CreateCollectionBuilder,
    CreateFieldIndexCollectionBuilder, DeletePointsBuilder, Document, FieldType, Filter, Modifier,
    PointStruct, Query, QueryPointsBuilder, SparseVectorConfig, SparseVectorParamsBuilder,
    TextIndexParamsBuilder, TokenizerType, UpsertPointsBuilder, Vector, VectorInput,
    VectorParamsMap, Vectors, VectorsConfig,
};
use qdrant_client::Qdrant;
use ragnarok_core::{ChunkId, Error, Result};
use std::collections::HashMap;
use std::sync::Mutex;

/// Companion-collection suffix — kept in one place so eval runs and the
/// report agree on naming.
pub const SPIKE_SUFFIX: &str = "-lexspike";

/// Named sparse vector carrying app/qdrant-BM25 vectors.
const VEC_BM25: &str = "bm25";
/// Payload text field for the `fulltext` flavor (+ its index name).
const FIELD_TEXT: &str = "text";
const PAYLOAD_DOC_ID: &str = "doc_id";

/// qdrant `qdrant/bm25` model identifier (server-side inference).
const QDRANT_BM25_MODEL: &str = "qdrant/bm25";

/// BM25 parameters shared by the app-side flavor and (as defaults) the
/// qdrant BM25 model / fulltext `TextQuery`.
const K1: f32 = 1.2;
const B: f32 = 0.75;

/// Which prototype is active.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpikeFlavor {
    /// Sparse vectors computed in-process (own tokenizer + BM25 weights).
    App,
    /// `Document` inference objects tokenized/weighted by qdrant's BM25 model.
    Qdrant,
    /// Payload text field + BM25-scored fulltext index (`TextQuery`).
    FullText,
}

impl SpikeFlavor {
    /// `RAGNAROK_SPIKE_BM25` value, or `None` when the env var is unset or
    /// unrecognized (an unrecognized value is logged-and-ignored, not fatal —
    /// the spike must never brick a boot).
    pub fn from_env() -> Option<Self> {
        match std::env::var("RAGNAROK_SPIKE_BM25").ok().as_deref() {
            Some("app") => Some(Self::App),
            Some("qdrant") => Some(Self::Qdrant),
            Some("fulltext") => Some(Self::FullText),
            Some(other) => {
                tracing::warn!(
                    flavor = other,
                    "unknown RAGNAROK_SPIKE_BM25 — lexical spike disabled"
                );
                None
            }
            None => None,
        }
    }

    /// Human label for logs/artifacts.
    pub fn label(self) -> &'static str {
        match self {
            Self::App => "app-bm25",
            Self::Qdrant => "qdrant-bm25",
            Self::FullText => "fulltext-bm25",
        }
    }
}

/// Running token/chunk totals for the app-side avgdl. Frozen once
/// `RAGNAROK_SPIKE_AVGDL_FREEZE` chunks have been counted — the freeze makes
/// the document-length normalizer identical across eval runs that ingest
/// the same corpus prefix regardless of later corpus growth.
#[derive(Default)]
struct AppStats {
    chunks: u64,
    tokens: u64,
    frozen: bool,
}

/// One BM25 flavor prototype bound to a companion qdrant collection.
pub struct SpikeLexical {
    flavor: SpikeFlavor,
    client: Qdrant,
    collection: String,
    stats: Mutex<AppStats>,
}

impl SpikeLexical {
    /// Open the companion collection for `flavor`; creates it (and the
    /// fulltext index) when absent. `url`/`collection` are the *dense*
    /// engine's — the spike derives `<collection>-lexspike`.
    pub async fn open(url: &str, collection: &str, flavor: SpikeFlavor) -> Result<Self> {
        let client = Qdrant::from_url(url).build().map_err(qdrant_err)?;
        let spike = Self {
            flavor,
            client,
            collection: format!("{collection}{SPIKE_SUFFIX}"),
            stats: Mutex::new(AppStats::default()),
        };
        spike.ensure_collection().await?;
        if let SpikeFlavor::FullText = flavor {
            spike.ensure_text_index().await?;
        }
        Ok(spike)
    }

    /// Flavor of this prototype (for provenance in eval artifacts).
    pub fn flavor(&self) -> SpikeFlavor {
        self.flavor
    }

    async fn ensure_collection(&self) -> Result<()> {
        if self
            .client
            .collection_exists(self.collection.as_str())
            .await
            .map_err(qdrant_err)?
        {
            return Ok(());
        }
        let builder = match self.flavor {
            SpikeFlavor::App | SpikeFlavor::Qdrant => {
                // sparse-only companion collection — `idf` modifier applies
                // document-frequency weighting at query time
                let mut sparse = SparseVectorConfig::default();
                sparse.map.insert(
                    VEC_BM25.to_string(),
                    SparseVectorParamsBuilder::default()
                        .modifier(Modifier::Idf as i32)
                        .build(),
                );
                CreateCollectionBuilder::new(&self.collection).sparse_vectors_config(sparse)
            }
            SpikeFlavor::FullText => {
                // payload-only points — no vectors at all; BM25 runs over
                // the `text` payload field index. An explicit empty
                // `ParamsMap` is the gRPC spelling of REST `"vectors":{}`.
                CreateCollectionBuilder::new(&self.collection).vectors_config(VectorsConfig {
                    config: Some(vectors_config::Config::ParamsMap(VectorParamsMap {
                        map: HashMap::new(),
                    })),
                })
            }
        };
        self.client
            .create_collection(builder)
            .await
            .map_err(qdrant_err)?;
        Ok(())
    }

    /// `text` payload index: word tokenizer + lowercase + BM25 scoring.
    /// No stemmer — keeps the three qdrant-side flavors comparable; the
    /// report notes stemming as an untested knob.
    async fn ensure_text_index(&self) -> Result<()> {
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

    /// Upsert one companion point per chunk. `items` carries the chunk text
    /// (not the embedding triple — the spike reads text only).
    pub async fn upsert(&self, items: &[(ChunkId, &str, &str)]) -> Result<()> {
        if items.is_empty() {
            return Ok(());
        }
        let points: Vec<PointStruct> = match self.flavor {
            SpikeFlavor::App => {
                let mut pts = Vec::with_capacity(items.len());
                for (id, doc_id, text) in items {
                    let tokens = tokenize(text);
                    let dl = tokens.len() as f32;
                    let avgdl = self.avgdl();
                    let mut named = HashMap::new();
                    named.insert(
                        VEC_BM25.to_string(),
                        Vector::from(bm25_doc_vector(&tokens, dl, avgdl)),
                    );
                    pts.push(point_struct(*id, doc_id, Vectors::from(named), None));
                }
                pts
            }
            SpikeFlavor::Qdrant => items
                .iter()
                .map(|(id, doc_id, text)| {
                    let mut named = HashMap::new();
                    named.insert(
                        VEC_BM25.to_string(),
                        Vector::from(Document {
                            text: (*text).to_string(),
                            model: QDRANT_BM25_MODEL.to_string(),
                            options: HashMap::new(),
                        }),
                    );
                    point_struct(*id, doc_id, Vectors::from(named), None)
                })
                .collect(),
            SpikeFlavor::FullText => items
                .iter()
                .map(|(id, doc_id, text)| {
                    // empty *named* vectors map — the gRPC spelling of
                    // REST `"vector":{}`. `Vectors::default()` (absent
                    // oneof) is rejected with "No Vector Provided".
                    point_struct(
                        *id,
                        doc_id,
                        Vectors::from(HashMap::<String, Vector>::new()),
                        Some(text),
                    )
                })
                .collect(),
        };
        // track avgdl *after* building points so the batch's own
        // document-length normalization uses the pre-batch average
        if let SpikeFlavor::App = self.flavor {
            let mut stats = self.stats.lock().unwrap();
            if !stats.frozen {
                for (_, _, text) in items {
                    stats.chunks += 1;
                    stats.tokens += tokenize(text).len() as u64;
                    if let Ok(freeze) = std::env::var("RAGNAROK_SPIKE_AVGDL_FREEZE") {
                        if let Ok(n) = freeze.parse::<u64>() {
                            if stats.chunks >= n {
                                stats.frozen = true;
                            }
                        }
                    }
                }
            }
        }
        self.client
            .upsert_points_chunked(
                UpsertPointsBuilder::new(self.collection.as_str(), points).wait(true),
                256,
            )
            .await
            .map_err(qdrant_err)?;
        Ok(())
    }

    /// Current average tokens/chunk (app flavor only).
    fn avgdl(&self) -> f32 {
        let stats = self.stats.lock().unwrap();
        if stats.chunks == 0 {
            1.0
        } else {
            (stats.tokens as f32 / stats.chunks as f32).max(1.0)
        }
    }

    /// Delete companion points by chunk id.
    pub async fn remove_many(&self, ids: &[ChunkId]) -> Result<()> {
        if ids.is_empty() {
            return Ok(());
        }
        self.client
            .delete_points(
                DeletePointsBuilder::new(self.collection.as_str())
                    .points(ids.iter().map(|id| point_id(*id)).collect::<Vec<_>>())
                    .wait(true),
            )
            .await
            .map_err(qdrant_err)?;
        Ok(())
    }

    /// Lexical candidates for `query`, best-first, scope-filtered by the
    /// same `doc_id` payload filter the dense channel uses.
    pub async fn search(
        &self,
        query: &str,
        k: usize,
        filter: Option<Filter>,
    ) -> Result<Vec<ScoredPoint>> {
        if k == 0 {
            return Ok(Vec::new());
        }
        let using = match self.flavor {
            SpikeFlavor::App | SpikeFlavor::Qdrant => VEC_BM25,
            SpikeFlavor::FullText => FIELD_TEXT,
        };
        let q: Query = match self.flavor {
            SpikeFlavor::App => {
                // unique query terms, unit weight — idf is applied by the
                // sparse index's `idf` modifier at scoring time
                let mut seen = std::collections::HashSet::new();
                let mut v: Vec<(u32, f32)> = Vec::new();
                for t in tokenize(query) {
                    let idx = term_index(&t);
                    if seen.insert(idx) {
                        v.push((idx, 1.0));
                    }
                }
                v.sort_unstable_by_key(|(i, _)| *i);
                v.into()
            }
            SpikeFlavor::Qdrant => Query::from(VectorInput::from(Document {
                text: query.to_string(),
                model: QDRANT_BM25_MODEL.to_string(),
                options: HashMap::new(),
            })),
            SpikeFlavor::FullText => qdrant_client::qdrant::TextQueryBuilder::new(query)
                .k(K1)
                .b(B)
                .build()
                .into(),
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
}

/// Shared point constructor — `text` only matters for the fulltext flavor
/// (stored as a payload field); other flavors leave it `None`.
fn point_struct(id: ChunkId, doc_id: &str, vectors: Vectors, text: Option<&str>) -> PointStruct {
    let mut payload = serde_json::Map::new();
    payload.insert(PAYLOAD_DOC_ID.into(), doc_id.into());
    if let Some(t) = text {
        payload.insert(FIELD_TEXT.into(), t.into());
    }
    PointStruct::new(point_id(id), vectors, payload)
}

/// Lowercase alphanumeric-run tokenizer shared by the app flavor's document
/// and query sides. min length 2 drops noise tokens (`a`, `I`, `-`).
fn tokenize(text: &str) -> Vec<String> {
    text.split(|c: char| !c.is_alphanumeric())
        .map(str::to_lowercase)
        .filter(|t| t.chars().count() >= 2)
        .collect()
}

/// Stable term → sparse index: FNV-1a over the token bytes folded into u32.
/// Collisions are possible but rare at corpus scale; the eval report notes
/// the approximation.
fn term_index(term: &str) -> u32 {
    let mut h: u64 = 0xcbf29ce484222325;
    for b in term.as_bytes() {
        h ^= *b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    (h >> 32) as u32
}

/// BM25 document-side weight per unique term (without idf — the sparse
/// index's `idf` modifier supplies it at query time):
/// `v = (k1+1)·tf / (tf + k1·(1−b+b·dl/avgdl))`.
fn bm25_doc_vector(tokens: &[String], dl: f32, avgdl: f32) -> Vec<(u32, f32)> {
    let mut tf: HashMap<u32, (u32, String)> = HashMap::new();
    for t in tokens {
        let idx = term_index(t);
        tf.entry(idx).or_insert_with(|| (0, t.clone())).0 += 1;
    }
    let norm = K1 * (1.0 - B + B * dl / avgdl.max(1.0));
    let mut v: Vec<(u32, f32)> = tf
        .into_iter()
        .map(|(idx, (count, _))| {
            let f = count as f32;
            (idx, (K1 + 1.0) * f / (f + norm))
        })
        .collect();
    v.sort_unstable_by_key(|(i, _)| *i);
    v
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Incremental-indexing correctness for every flavor: upsert → hit,
    /// delete → gone, re-add → hit again. Runs against the testsupport
    /// qdrant (spawned binary or `RAGNAROK_TEST_QDRANT_*` external).
    #[tokio::test]
    async fn upsert_delete_readd_consistency() {
        let q = ragnarok_testsupport::qdrant().await;
        let col = q.reserve("spike");
        for flavor in [SpikeFlavor::App, SpikeFlavor::Qdrant, SpikeFlavor::FullText] {
            let spike = SpikeLexical::open(col.grpc_url(), col.name(), flavor)
                .await
                .expect("spike open");
            let id = ChunkId::new();
            spike
                .upsert(&[(id, "doc1", "die katze schläft auf der matte")])
                .await
                .unwrap();
            let hits = spike.search("katze", 5, None).await.unwrap();
            assert_eq!(hits.len(), 1, "{flavor:?}: expected 1 hit, got {hits:?}");
            assert_eq!(hits[0].id, id);

            spike.remove_many(&[id]).await.unwrap();
            assert!(
                spike.search("katze", 5, None).await.unwrap().is_empty(),
                "{flavor:?}: hit survived delete"
            );

            // re-add the same deterministic point id — must be searchable
            spike
                .upsert(&[(id, "doc1", "die katze schläft auf der matte")])
                .await
                .unwrap();
            assert_eq!(
                spike.search("katze", 5, None).await.unwrap().len(),
                1,
                "{flavor:?}: re-add not searchable"
            );
        }
        // spike companions are `<name>-lexspike`; the guard only drops
        // the base collection — clean up explicitly (best effort).
        let http = reqwest::Client::new();
        for flavor_suffix in ["", "-lexspike"] {
            let _ = http
                .delete(format!(
                    "{}/collections/{}{}",
                    col.rest_url(),
                    col.name(),
                    flavor_suffix
                ))
                .send()
                .await;
        }
    }
}
