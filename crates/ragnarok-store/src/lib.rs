//! ragnarok-store — storage layer.
//!
//! [`VectorEngine`] talks to a **Qdrant server** over gRPC
//! (`qdrant-client`, S5) with a dense-only collection layout:
//!
//! * `dense` — `{model dim}`-dim cosine, HNSW m=16/ef=128, int8 scalar
//!   quantization pinned in RAM; payload `doc_id` keyword-indexed for
//!   scope filtering
//!
//! The ColBERT multivector returns in epic R2; the lexical sparse vector
//! is retired (R1.5). [`MetadataDb`] (postgres, the only backend since
//! S9) tracks files, chunks, offsets and IMAP sync state.
//! [`SearchEngine`] fuses dense + BM25 candidates via Reciprocal Rank
//! Fusion (ColBERT MaxSim rescoring returns in R2).

pub mod bm25;
pub mod engine;
pub mod metadata;
pub mod pg;
pub mod pgbackup;
pub mod pgmeta;
pub mod pgmigrate;
pub mod scope;
pub mod spike;
pub mod staleness;
pub mod vector;

pub use engine::{
    Bm25RefreshOutcome, Bm25RefreshState, EngineStats, SearchEngine, BM25_REFRESH_KEY,
};
pub use metadata::DocumentListFilter;
pub use pg::{Pg, PgPoolStats};
pub use pgbackup::RestoreReport;
/// Historical handle name — postgres is the only metadata backend
/// since S9 (the sqlite `MetadataStore` enum is gone).
pub use pgmeta::MetadataDb as MetadataStore;
pub use pgmeta::{MetadataDb, PgMultivecDocType, PgMultivecStats, PgStorageStats, TableSize};
pub use scope::{resolve_permitted, user_permitted};
pub use spike::{SpikeFlavor, SpikeLexical};
pub use staleness::{
    DedupProbe, StaleDimension, StaleDoc, StalenessProbe, StalenessReport, DEDUP_SCHEME_META_KEY,
    MV_FP_META_KEY,
};
pub use vector::{
    maxsim, reciprocal_rank_fusion, reciprocal_rank_fusion_weighted, CollectionStats, ScoredPoint,
    VectorEngine,
};
