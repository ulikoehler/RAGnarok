//! `ragnarok storage-report` (R0.1) — per-mechanism storage accounting.
//!
//! Answers "for this data directory, how many bytes live where, per
//! chunk, per mechanism?" Postgres sizes are measured
//! (`pg_total_relation_size`); qdrant exposes no per-vector byte
//! accounting over its API, so vector bytes are a **derived estimate**
//! with the formula documented in [`estimate_vector_bytes`] — treat it
//! as a model, not a measurement (gap sources: HNSW graph edges, WAL,
//! per-segment overhead are folded into the constants).
//!
//! `schema` is pinned at 1: field names/order are the diff contract for
//! R0.4's frozen baselines — add fields, never rename or reorder.

use serde::Serialize;

/// Serialized form is stable: struct field order is declaration order.
#[derive(Debug, Clone, Serialize)]
pub struct StorageReport {
    /// Schema version — bump only on breaking shape changes.
    pub schema: u32,
    /// RFC 3339 timestamp of report generation (excluded from diffs).
    pub generated_at: String,
    pub postgres: PostgresSection,
    pub vector: VectorSection,
    pub corpus: CorpusSection,
    pub derived: DerivedSection,
    /// R2.6: multivec (ColBERT) row distribution — what the adaptive
    /// budget policy actually stored. All zeros when multivec is off.
    pub multivec: MultivecSection,
}

/// Rows-per-chunk distribution of the `colbert` multivector, measured
/// from `chunks.colbert_rows` (written at index time).
#[derive(Debug, Clone, Serialize)]
pub struct MultivecSection {
    /// Chunks carrying ≥1 stored ColBERT row.
    pub chunks_with_rows: i64,
    /// Chunks with no multivec rows (disabled type, multivec off, or
    /// indexed before R2.6).
    pub chunks_without_rows: i64,
    /// Total stored token rows across the corpus.
    pub total_rows: i64,
    /// Mean rows over row-bearing chunks.
    pub avg_rows: f64,
    /// p95 rows over row-bearing chunks (`None` when there are none).
    pub p95_rows: Option<f64>,
    /// Distribution split by document type.
    pub by_doc_type: Vec<MultivecDocType>,
}

#[derive(Debug, Clone, Serialize)]
pub struct MultivecDocType {
    pub doc_type: String,
    pub chunks_with_rows: i64,
    pub avg_rows: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct PostgresSection {
    /// `pg_database_size(current_database())`.
    pub database_bytes: i64,
    /// Per-table `pg_total_relation_size` (heap + TOAST + indexes),
    /// sorted by table name.
    pub tables: Vec<PostgresTable>,
}

#[derive(Debug, Clone, Serialize)]
pub struct PostgresTable {
    pub table: String,
    pub total_bytes: i64,
    pub heap_bytes: i64,
    pub index_bytes: i64,
}

#[derive(Debug, Clone, Serialize)]
pub struct VectorSection {
    pub collection: String,
    /// `false` = collection does not exist yet (fresh install).
    pub present: bool,
    pub points_count: u64,
    pub segments_count: u64,
    pub indexed_vectors_count: u64,
    pub vector_dim: Option<u64>,
    pub quantized: bool,
    /// Derived estimate — see [`estimate_vector_bytes`] plus the
    /// ColBERT multivector estimate ([`COLBERT_ROW_BYTES`] × stored
    /// rows) when `[multivec]` rows exist.
    pub estimated_bytes: i64,
    /// The multivec share of `estimated_bytes` (0 when no rows are
    /// stored) — lets operators see what the row policy costs.
    #[serde(default, skip_serializing_if = "is_zero_i64")]
    pub colbert_estimated_bytes: i64,
    /// Human-readable formula summary, duplicated into JSON so the
    /// artifact is self-describing.
    pub methodology: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct CorpusSection {
    pub documents: i64,
    pub chunks: i64,
    pub avg_chunk_tokens: f64,
    /// `sum(documents.size)` — original source bytes.
    pub source_bytes: i64,
    /// `sum(octet_length(chunks.text))` — chunked text bytes.
    pub text_bytes: i64,
}

#[derive(Debug, Clone, Serialize)]
pub struct DerivedSection {
    /// Postgres bytes + estimated vector bytes.
    pub total_bytes: i64,
    /// Share of total per mechanism, percent (0.0 when total is 0).
    pub postgres_share_pct: f64,
    pub vector_share_pct: f64,
    /// Bytes per chunk, per mechanism.
    pub postgres_bytes_per_chunk: f64,
    pub vector_bytes_per_chunk: f64,
    /// Amplification = (metadata + vector index) / raw chunked text.
    /// `None` when there is no text to divide by.
    pub amplification_vs_text: Option<f64>,
    /// Same ratio against original source bytes.
    pub amplification_vs_source: Option<f64>,
}

/// Effective on-disk bytes per stored ColBERT token row at the legacy
/// synthetic 128d width (R2.6): turbo4 128d × 4 bit = 64 B payload +
/// ~8 B per-row bookkeeping. Calibrated at ~72 B/row against the R2.4
/// bench (~4.5 KiB/chunk steady-state at the old fixed 64-row budget).
pub const COLBERT_ROW_BYTES: i64 = 72;

fn is_zero_i64(v: &i64) -> bool {
    *v == 0
}

/// Per-row bytes for a token row of `dim` dimensions (#60): turbo4
/// stores 4 bits per component (`dim / 2` bytes) + ~8 B per-row
/// bookkeeping. 128d → 72 B, 1024d → 520 B.
pub fn colbert_row_bytes_for_dim(dim: u64) -> i64 {
    (dim as i64 / 2) + 8
}

/// Estimated on-disk bytes for `total_colbert_rows` stored token rows
/// at the legacy 128d width (kept for callers without collection dim).
pub fn estimate_colbert_bytes(total_colbert_rows: i64) -> i64 {
    total_colbert_rows.max(0) * COLBERT_ROW_BYTES
}

/// Dimension-aware token-row estimate (#60): uses the collection's
/// actual `colbert` width when known (native hidden width for ONNX,
/// 128 for synthetic hashing), falling back to 128.
pub fn estimate_colbert_bytes_for_dim(total_colbert_rows: i64, colbert_dim: Option<u64>) -> i64 {
    let dim = colbert_dim.unwrap_or(128);
    total_colbert_rows.max(0) * colbert_row_bytes_for_dim(dim)
}

/// Estimated on-disk bytes for the vector store given the collection
/// shape `VectorEngine` creates (named `dense` vector, HNSW m=16,
/// int8 scalar quant, `doc_id` keyword payload).
///
/// Model per point, calibrated against `du` of a 3000-point fixture
/// collection on qdrant v1.21.0 (see PR for the measurement):
/// - vector storage: qdrant always keeps the fp32 `matrix.dat`
///   (`dim * 4`); with scalar quantization it *additionally* writes
///   int8 `quantized.data` (`dim * 1`) — quantization cuts RAM/search
///   cost, not disk. Unquantized → `dim * 4` only.
/// - HNSW graph: ~`2*m` neighbor slots × 8 B (u64 id + f32 distance),
///   m = 16 → 256 B/point
/// - payload + id_tracker + per-segment file slack ≈ 320 B/point
/// - optimizer merge slack: × 1.1 (old+new segments briefly coexist)
///
/// Excluded: the WAL (`wal_capacity_mb`, default 32 MiB, transient
/// write buffer) and `temp_segments`. Recalibrate when the layout
/// changes (R2 multivec will add a second vector storage).
pub fn estimate_vector_bytes(points: u64, vector_dim: Option<u64>, quantized: bool) -> i64 {
    const HNSW_GRAPH_BYTES_PER_POINT: i64 = 256; // 2*m slots * 8 B, m=16
    const PAYLOAD_TRACKER_BYTES_PER_POINT: i64 = 320;
    const SEGMENT_OVERHEAD_FACTOR: f64 = 1.1;

    let dim = vector_dim.unwrap_or(0) as i64;
    // fp32 matrix is always on disk; int8 quantized copy is extra.
    let vector_bytes = dim * if quantized { 5 } else { 4 };
    let per_point =
        (vector_bytes + HNSW_GRAPH_BYTES_PER_POINT + PAYLOAD_TRACKER_BYTES_PER_POINT) as f64;
    (points as f64 * per_point * SEGMENT_OVERHEAD_FACTOR) as i64
}

pub const VECTOR_METHODOLOGY: &str = "estimate: points * (dim*4B fp32 [+dim*1B int8 if quantized] + 256B HNSW + 320B payload/tracker) * 1.1 merge slack; WAL/temp_segments excluded — calibrated vs du on qdrant v1.21.0";

/// Derived ratios — pure so the fixture-consistency test can check
/// shares/averages without any I/O.
pub fn compute_derived(
    postgres_bytes: i64,
    vector_bytes: i64,
    chunks: i64,
    text_bytes: i64,
    source_bytes: i64,
) -> DerivedSection {
    let total = postgres_bytes + vector_bytes;
    let chunks_f = chunks.max(1) as f64;
    DerivedSection {
        total_bytes: total,
        postgres_share_pct: share(postgres_bytes, total),
        vector_share_pct: share(vector_bytes, total),
        postgres_bytes_per_chunk: postgres_bytes as f64 / chunks_f,
        vector_bytes_per_chunk: vector_bytes as f64 / chunks_f,
        amplification_vs_text: ratio(total, text_bytes),
        amplification_vs_source: ratio(total, source_bytes),
    }
}

fn share(part: i64, total: i64) -> f64 {
    if total <= 0 {
        0.0
    } else {
        part as f64 / total as f64 * 100.0
    }
}

fn ratio(total: i64, base: i64) -> Option<f64> {
    (base > 0).then_some(total as f64 / base as f64)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn estimate_scales_with_points_and_dim() {
        let a = estimate_vector_bytes(1000, Some(1024), true);
        let b = estimate_vector_bytes(2000, Some(1024), true);
        assert_eq!(b, a * 2);
        // int8 quantization adds a second on-disk copy → slightly more
        // bytes, not fewer (fp32 matrix.dat is always kept)
        let q = estimate_vector_bytes(1000, Some(1024), true);
        let f = estimate_vector_bytes(1000, Some(1024), false);
        assert!(q > f);
        // empty collection estimates zero, not NaN
        assert_eq!(estimate_vector_bytes(0, Some(1024), true), 0);
    }

    #[test]
    fn derived_shares_sum_to_100_and_averages_consistent() {
        let d = compute_derived(300, 700, 10, 1000, 500);
        assert_eq!(d.total_bytes, 1000);
        assert!((d.postgres_share_pct + d.vector_share_pct - 100.0).abs() < 1e-9);
        assert_eq!(d.postgres_bytes_per_chunk, 30.0);
        assert_eq!(d.vector_bytes_per_chunk, 70.0);
        assert_eq!(d.amplification_vs_text, Some(1.0));
        assert_eq!(d.amplification_vs_source, Some(2.0));
    }

    #[test]
    fn derived_empty_is_zeros_not_errors() {
        let d = compute_derived(0, 0, 0, 0, 0);
        assert_eq!(d.total_bytes, 0);
        assert_eq!(d.postgres_share_pct, 0.0);
        assert_eq!(d.amplification_vs_text, None);
        assert_eq!(d.amplification_vs_source, None);
        // chunks=0 must not divide-by-zero
        let d = compute_derived(100, 0, 0, 0, 0);
        assert_eq!(d.postgres_bytes_per_chunk, 100.0);
    }

    #[test]
    fn json_is_stable_and_roundtrips() {
        let report = StorageReport {
            schema: 1,
            generated_at: "2026-01-01T00:00:00Z".into(),
            postgres: PostgresSection {
                database_bytes: 8192,
                tables: vec![PostgresTable {
                    table: "chunks".into(),
                    total_bytes: 4096,
                    heap_bytes: 2048,
                    index_bytes: 2048,
                }],
            },
            vector: VectorSection {
                collection: "chunks".into(),
                present: true,
                points_count: 10,
                segments_count: 1,
                indexed_vectors_count: 10,
                vector_dim: Some(1024),
                quantized: true,
                estimated_bytes: 16800,
                colbert_estimated_bytes: 0,
                methodology: VECTOR_METHODOLOGY.into(),
            },
            corpus: CorpusSection {
                documents: 2,
                chunks: 10,
                avg_chunk_tokens: 42.0,
                source_bytes: 5000,
                text_bytes: 9000,
            },
            derived: compute_derived(8192, 16800, 10, 9000, 5000),
            multivec: MultivecSection {
                chunks_with_rows: 0,
                chunks_without_rows: 10,
                total_rows: 0,
                avg_rows: 0.0,
                p95_rows: None,
                by_doc_type: vec![],
            },
        };
        let json = serde_json::to_string_pretty(&report).unwrap();
        // schema marker + stable key order (declaration order)
        assert!(json.contains("\"schema\": 1"));
        assert!(json.find("\"postgres\"").unwrap() < json.find("\"vector\"").unwrap());
        let back: serde_json::Value = serde_json::from_str(&json).unwrap();
        assert_eq!(back["schema"], 1);
        assert_eq!(back["vector"]["collection"], "chunks");
    }

    #[test]
    fn colbert_estimate_scales_with_native_token_dim() {
        assert_eq!(colbert_row_bytes_for_dim(128), 72);
        assert_eq!(colbert_row_bytes_for_dim(1024), 520);
        assert_eq!(estimate_colbert_bytes(10), 720);
        assert_eq!(estimate_colbert_bytes_for_dim(10, Some(1024)), 5200);
        assert_eq!(estimate_colbert_bytes_for_dim(10, Some(128)), 720);
        assert_eq!(estimate_colbert_bytes_for_dim(10, None), 720);
    }
}
