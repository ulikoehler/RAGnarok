//! PostgreSQL implementation of the metadata store — the v3 system of
//! record (epics S3+S4). Async `tokio-postgres` over the [`Pg`] pool;
//! concurrency is postgres's job — no mutex anywhere.
//!
//! Ported 1:1 from the retired sqlite `SqliteMetadataDb`: same method
//! names and semantics, `async` added, `?`→`$n` params. The sqlite
//! FTS5/tsvector lexical path was retired in R1.5 — BM25 lives in
//! qdrant (`bm25` sparse vector or `text` fulltext index, see
//! `crate::bm25` + `docs/redesign/`). Backups are the S8
//! application-side portable dump ([`crate::pgbackup`]).

use crate::bm25::{self, Bm25Stats};
use crate::metadata::{
    ApiKeyRow, ChatMessageRow, ChatSettingsRow, ChatThreadInfo, ChatThreadRow, ChatToolCallInsert,
    ChatToolCallRow, DocumentListFilter, FilterRow, SavedSearchRow, UserRow,
};
use crate::pg::Pg;
use crate::staleness::{self, StaleDoc, StalenessProbe, StalenessReport};
use chrono::{DateTime, TimeZone, Utc};
use deadpool_postgres::Object;
use ragnarok_core::scope::{email_folder_of, DocScopeFields};
use ragnarok_core::{
    Chunk, ChunkId, DocType, DocumentId, DocumentRecord, Error, Result, Source, SourceConfig,
    SourceId,
};
use std::collections::{HashMap, HashSet};
use tokio_postgres::Row;

pub struct MetadataDb {
    pg: Pg,
}

/// Registry writes for one document's email dedup plan (R3.3),
/// committed inside `replace_chunks_inner`'s transaction so claims
/// and refs can never diverge from the chunk rows they describe.
#[derive(Debug, Default)]
pub struct DedupWrite {
    /// para_hash values this document embeds — re-asserted via
    /// `INSERT ... ON CONFLICT DO NOTHING` at chunk commit (the
    /// authoritative claim already happened in `claim_dedup` before
    /// embedding; this is an idempotent refresh alongside refs).
    pub claims: Vec<String>,
    /// para_hash values this document skipped — recorded in
    /// `dedup_refs` for owner-deletion healing (R3.4).
    pub refs: Vec<String>,
    /// Hash-scheme tag stored on claimed rows (e.g. `dedup_v1`).
    pub scheme: String,
}

/// Read-only dedup-registry consistency snapshot (R3.4 audit).
#[derive(Debug, Clone, serde::Serialize)]
pub struct DedupAudit {
    /// Total `dedup_paragraphs` rows.
    pub registered: i64,
    /// Rows whose owner document still exists.
    pub owners_live: i64,
    /// Rows whose owner document is gone (healing candidates).
    pub owners_missing: i64,
    /// Total `dedup_refs` carrier rows.
    pub refs: i64,
    /// `dedup_refs` rows whose `para_hash` has no `dedup_paragraphs`
    /// row — live documents still quote a paragraph nobody embeds
    /// (#64; owner-modification windows or pre-fix dangling state).
    pub dangling_refs: i64,
    /// Pending `dedup_reindex_queue` entries.
    pub queued: i64,
    /// Rows still lacking the chunk-commit confirmation stamp
    /// (`owner_doc_hash IS NULL`, #71) — nonzero only inside the
    /// in-flight grace window or when an ingest died post-claim.
    pub unconfirmed: i64,
}

/// Outcome of one maintenance heal pass (R3.4/#64).
#[derive(Debug, Clone, Copy, Default, serde::Serialize)]
pub struct DedupHealOutcome {
    /// Carrier documents newly enqueued for re-ingest.
    pub enqueued: u64,
    /// Orphaned registry rows dropped (owner missing, no live carrier).
    pub dropped_orphan_rows: u64,
    /// Queue rows dropped (carrier document gone).
    pub dropped_queue_rows: u64,
    /// `dedup_refs` rows dropped (carrier document gone).
    pub dropped_dangling_refs: u64,
    /// Unconfirmed claim rows dropped (#71 — dead pre-commit claims
    /// whose owner document exists; inference failure / crash window).
    pub dropped_unconfirmed_claims: u64,
}

/// Grace period before a missing-owner registry row may be stolen or
/// healed (R3.4): a fresh claim may belong to an ingest still in
/// flight (claim precedes `upsert_document`), so only rows older than
/// this are provably dead. `delete_document` backdates confirmed-dead
/// rows to 0, so the primary heal path never waits out the grace.
const DEAD_OWNER_GRACE_SECS: i64 = 300;

fn pg_err(e: tokio_postgres::Error) -> Error {
    if let Some(db) = e.as_db_error() {
        return Error::Metadata(format!(
            "postgres: {} {}: {}",
            db.code().code(),
            db.severity(),
            db.message()
        ));
    }
    Error::Metadata(format!("postgres: {e}"))
}

fn negate(df: HashMap<String, i64>) -> HashMap<String, i64> {
    df.into_iter().map(|(t, c)| (t, -c)).collect()
}

/// Apply signed BM25 stat deltas inside an open transaction: per-term
/// df via atomic `INSERT .. ON CONFLICT .. df + delta` (concurrent
/// ingestion writers can't lose increments) plus the corpus singleton.
/// The `df >= 0` / `chunk_count >= 0` CHECK constraints turn any
/// inconsistency into a transaction abort rather than silent drift.
async fn bm25_apply_delta(
    tx: &tokio_postgres::Transaction<'_>,
    delta: &HashMap<String, i64>,
    d_chunks: i64,
    d_tokens: i64,
) -> Result<()> {
    // Sorted iteration = deterministic row-lock order across concurrent
    // writers — unsorted HashMap order deadlocks two transactions whose
    // delta sets overlap.
    let mut terms: Vec<(&String, &i64)> = delta.iter().collect();
    terms.sort_by(|a, b| a.0.cmp(b.0));
    for (term, d) in terms {
        // GREATEST on the INSERT arm: a negative delta on an absent term
        // would otherwise violate `df >= 0` before ON CONFLICT can
        // arbitrate (the proposed tuple is CHECKed up front). The UPDATE
        // arm uses the raw parameter so real decrements still apply.
        tx.execute(
            "INSERT INTO bm25_terms(term, df) VALUES($1, GREATEST($2::bigint, 0)) \
             ON CONFLICT (term) DO UPDATE SET df = bm25_terms.df + $2::bigint",
            &[term, d],
        )
        .await
        .map_err(pg_err)?;
    }
    tx.execute(
        "UPDATE bm25_corpus SET chunk_count = chunk_count + $1, \
         total_len = total_len + $2 WHERE id = 1",
        &[&d_chunks, &d_tokens],
    )
    .await
    .map_err(pg_err)?;
    Ok(())
}

/// Typed column read: `try_get` + error mapping in one call. Pass `&r`
/// whether `r` is a `Row` or a `&Row`.
fn col<T, R>(r: &R, i: usize) -> Result<T>
where
    T: for<'a> tokio_postgres::types::FromSql<'a>,
    R: std::borrow::Borrow<Row> + ?Sized,
{
    r.borrow().try_get::<usize, T>(i).map_err(pg_err)
}

fn dt_to_unix(dt: &DateTime<Utc>) -> i64 {
    dt.timestamp()
}

fn unix_to_dt(ts: i64) -> DateTime<Utc> {
    Utc.timestamp_opt(ts, 0).single().unwrap_or_else(Utc::now)
}

fn doc_type_str(d: DocType) -> &'static str {
    match d {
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

fn doc_type_parse(s: &str) -> DocType {
    serde_json::from_str(&format!("\"{s}\"")).unwrap_or(DocType::Unknown)
}

/// `documents.metadata` is JSONB — `HashMap<String,String>` round-trips
/// through `serde_json::Value` at the boundary.
fn meta_to_jsonb(meta: &HashMap<String, String>) -> serde_json::Value {
    serde_json::to_value(meta).unwrap_or_else(|_| serde_json::json!({}))
}

fn meta_from_jsonb(v: &serde_json::Value) -> HashMap<String, String> {
    match v {
        serde_json::Value::Object(map) => map
            .iter()
            .map(|(k, v)| {
                (
                    k.clone(),
                    v.as_str()
                        .map(str::to_owned)
                        .unwrap_or_else(|| v.to_string()),
                )
            })
            .collect(),
        _ => HashMap::new(),
    }
}

// Column order shared by every documents SELECT (keep in sync!).
const DOC_COLS: &str =
    "id, source_id, path, hash, doc_type, size, modified, indexed_at, chunk_count, metadata";

/// Column count of [`DOC_COLS`] — `staleness_scan` appends one bool.
const DOC_COLS_LEN: usize = 10;

fn row_to_record(r: &Row) -> Result<DocumentRecord> {
    let meta: serde_json::Value = r.get(9usize);
    Ok(DocumentRecord {
        id: col::<String, _>(&r, 0)?.parse().unwrap_or_default(),
        source_id: SourceId::from(col::<String, _>(&r, 1)?),
        path: col(&r, 2)?,
        hash: col(&r, 3)?,
        doc_type: doc_type_parse(&col::<String, _>(&r, 4)?),
        size: col::<i64, _>(&r, 5)? as u64,
        modified: col::<Option<i64>, _>(&r, 6)?.map(unix_to_dt),
        indexed_at: unix_to_dt(col::<i64, _>(&r, 7)?),
        chunk_count: col::<i32, _>(&r, 8)? as u32,
        metadata: meta_from_jsonb(&meta),
    })
}

// Chunk SELECT column order for row_to_chunk.
const CHUNK_COLS: &str =
    "id, document_id, chunk_index, x0, y0, x1, y1, line_start, line_end, text, page, token_count";

fn row_to_chunk(r: &Row) -> Result<Chunk> {
    let (x0, y0, x1, y1): (Option<f64>, Option<f64>, Option<f64>, Option<f64>) =
        (col(&r, 3)?, col(&r, 4)?, col(&r, 5)?, col(&r, 6)?);
    let (ls, le): (Option<i32>, Option<i32>) = (col(&r, 7)?, col(&r, 8)?);
    Ok(Chunk {
        id: col::<String, _>(&r, 0)?.parse().unwrap_or_default(),
        document_id: col::<String, _>(&r, 1)?.parse().unwrap_or_default(),
        chunk_index: col::<i32, _>(&r, 2)? as u32,
        page: col::<i32, _>(&r, 10)? as u32,
        bbox: match (x0, y0, x1, y1) {
            (Some(x0), Some(y0), Some(x1), Some(y1)) => Some(ragnarok_core::BoundingBox {
                x0: x0 as f32,
                y0: y0 as f32,
                x1: x1 as f32,
                y1: y1 as f32,
            }),
            _ => None,
        },
        line_range: match (ls, le) {
            (Some(a), Some(b)) => Some((a as u32, b as u32)),
            _ => None,
        },
        text: col(&r, 9)?,
        token_count: col::<i32, _>(&r, 11)? as usize,
        embed_text: None,
    })
}

fn user_row(r: &Row) -> Result<UserRow> {
    Ok(UserRow {
        id: col(&r, 0)?,
        username: col(&r, 1)?,
        role: col(&r, 2)?,
        disabled: col::<bool, _>(&r, 3)?,
        created_at: col::<i64, _>(&r, 4)?,
    })
}

fn filter_row(r: &Row) -> Result<FilterRow> {
    Ok(FilterRow {
        id: col(&r, 0)?,
        name: col(&r, 1)?,
        owner_id: col(&r, 2)?,
        expr: col(&r, 3)?,
        created_at: col(&r, 4)?,
        updated_at: col(&r, 5)?,
    })
}

fn chat_msg_row(r: &Row) -> Result<ChatMessageRow> {
    Ok((
        col::<String, _>(&r, 0)?,
        col::<i32, _>(&r, 1)? as i64,
        col::<String, _>(&r, 2)?,
        col::<String, _>(&r, 3)?,
        col::<String, _>(&r, 4)?,
        col::<String, _>(&r, 5)?,
        col::<String, _>(&r, 6)?,
        col::<i64, _>(&r, 7)?,
    ))
}

impl MetadataDb {
    /// Connect to postgres, apply pending migrations, wrap the pool.
    /// Convenience for boot + tests; [`Pg`] can also be built separately
    /// and passed to [`Self::from_pg`].
    pub async fn connect(url: &str, pool_size: usize) -> Result<Self> {
        let pg = Pg::connect(url, pool_size).await?;
        pg.migrate().await?;
        Ok(Self::from_pg(pg))
    }

    /// Wrap an already-connected (and migrated) pool.
    pub fn from_pg(pg: Pg) -> Self {
        Self { pg }
    }

    /// Borrow the pool for store-adjacent code (e.g. raw maintenance).
    pub fn pg(&self) -> &Pg {
        &self.pg
    }

    async fn conn(&self) -> Result<Object> {
        self.pg.conn().await
    }

    // ---------------------------------------------------------------- sources

    pub async fn upsert_source(&self, src: &Source) -> Result<()> {
        let cfg = serde_json::to_string(&src.config).map_err(|e| Error::Metadata(e.to_string()))?;
        self.conn()
            .await?
            .execute(
                "INSERT INTO sources(id, name, config_json) VALUES($1,$2,$3)
                 ON CONFLICT(id) DO UPDATE SET name=EXCLUDED.name, config_json=EXCLUDED.config_json",
                &[&src.id.as_str(), &src.name, &cfg],
            )
            .await
            .map_err(pg_err)?;
        Ok(())
    }

    pub async fn delete_source(&self, id: &SourceId) -> Result<()> {
        self.conn()
            .await?
            .execute("DELETE FROM sources WHERE id=$1", &[&id.as_str()])
            .await
            .map_err(pg_err)?;
        Ok(())
    }

    pub async fn list_sources(&self) -> Result<Vec<Source>> {
        let rows = self
            .conn()
            .await?
            .query(
                "SELECT id, name, config_json FROM sources ORDER BY name",
                &[],
            )
            .await
            .map_err(pg_err)?;
        let mut out = Vec::with_capacity(rows.len());
        for r in &rows {
            let id: String = r.get(0usize);
            let name: String = r.get(1usize);
            let cfg: String = r.get(2usize);
            let config: SourceConfig = serde_json::from_str(&cfg)
                .map_err(|e| Error::Metadata(format!("source {id} config: {e}")))?;
            out.push(Source {
                id: SourceId::from(id),
                name,
                config,
            });
        }
        Ok(out)
    }

    // -------------------------------------------------------------- documents

    pub async fn upsert_document(&self, doc: &DocumentRecord) -> Result<()> {
        let meta = meta_to_jsonb(&doc.metadata);
        self.conn()
            .await?
            .execute(
                "INSERT INTO documents(id, source_id, path, hash, doc_type, size, modified,
                    indexed_at, chunk_count, metadata)
                 VALUES($1,$2,$3,$4,$5,$6,$7,$8,$9,$10)
                 ON CONFLICT(id) DO UPDATE SET hash=EXCLUDED.hash, size=EXCLUDED.size,
                    modified=EXCLUDED.modified, indexed_at=EXCLUDED.indexed_at,
                    chunk_count=EXCLUDED.chunk_count, metadata=EXCLUDED.metadata",
                &[
                    &doc.id.to_string(),
                    &doc.source_id.as_str(),
                    &doc.path,
                    &doc.hash,
                    &doc_type_str(doc.doc_type),
                    &(doc.size as i64),
                    &doc.modified.map(|d| dt_to_unix(&d)),
                    &dt_to_unix(&doc.indexed_at),
                    &(doc.chunk_count as i32),
                    &meta,
                ],
            )
            .await
            .map_err(pg_err)?;
        Ok(())
    }

    pub async fn get_document(&self, id: DocumentId) -> Result<Option<DocumentRecord>> {
        let row = self
            .conn()
            .await?
            .query_opt(
                &format!("SELECT {DOC_COLS} FROM documents WHERE id=$1"),
                &[&id.to_string()],
            )
            .await
            .map_err(pg_err)?;
        row.map(|r| row_to_record(&r)).transpose()
    }

    pub async fn get_document_by_path(
        &self,
        source_id: &SourceId,
        path: &str,
    ) -> Result<Option<DocumentRecord>> {
        let row = self
            .conn()
            .await?
            .query_opt(
                &format!("SELECT {DOC_COLS} FROM documents WHERE source_id=$1 AND path=$2"),
                &[&source_id.as_str(), &path],
            )
            .await
            .map_err(pg_err)?;
        row.map(|r| row_to_record(&r)).transpose()
    }

    /// Find a document with the same content hash in a source (dedup/move detection).
    pub async fn find_by_hash(
        &self,
        source_id: &SourceId,
        hash: &str,
    ) -> Result<Option<DocumentRecord>> {
        let row = self
            .conn()
            .await?
            .query_opt(
                &format!("SELECT {DOC_COLS} FROM documents WHERE source_id=$1 AND hash=$2 LIMIT 1"),
                &[&source_id.as_str(), &hash],
            )
            .await
            .map_err(pg_err)?;
        row.map(|r| row_to_record(&r)).transpose()
    }

    pub async fn list_documents(
        &self,
        source_id: Option<&SourceId>,
    ) -> Result<Vec<DocumentRecord>> {
        let client = self.conn().await?;
        let rows = match source_id {
            Some(s) => {
                client
                    .query(
                        &format!(
                            "SELECT {DOC_COLS} FROM documents WHERE source_id=$1 ORDER BY path"
                        ),
                        &[&s.as_str()],
                    )
                    .await
            }
            None => {
                client
                    .query(
                        &format!("SELECT {DOC_COLS} FROM documents ORDER BY path"),
                        &[],
                    )
                    .await
            }
        }
        .map_err(pg_err)?;
        rows.iter().map(row_to_record).collect()
    }

    /// Filtered listing for the `/documents` API. Scope filtering is NOT
    /// done here (it is a per-document id decision) — the route applies
    /// `Permitted::allows` and slices the page afterwards.
    pub async fn list_documents_filtered(
        &self,
        filter: &DocumentListFilter<'_>,
    ) -> Result<Vec<DocumentRecord>> {
        // params are built as owned Strings so the param slice borrows
        // live data for the duration of the query; $n placeholders are
        // numbered from the clause list so ordering is always correct
        let mut clauses: Vec<String> = Vec::new();
        let mut owned: Vec<String> = Vec::new();
        if let Some(s) = filter.source_id {
            owned.push(s.as_str().to_owned());
            clauses.push(format!("source_id=${}", owned.len()));
        }
        if let Some(t) = filter.doc_type {
            owned.push(t.to_owned());
            clauses.push(format!("doc_type=${}", owned.len()));
        }
        if let Some(q) = filter.query {
            owned.push(q.to_owned());
            clauses.push(format!(
                "strpos(lower(path), lower(${N})) > 0",
                N = owned.len()
            ));
        }
        let where_sql = if clauses.is_empty() {
            String::new()
        } else {
            format!(" WHERE {}", clauses.join(" AND "))
        };
        // allowlist — sort column is never interpolated from user input
        let col = match filter.sort {
            "indexed_at" | "modified" | "size" | "doc_type" => filter.sort,
            _ => "path",
        };
        let sql = format!(
            "SELECT {DOC_COLS} FROM documents{where_sql} ORDER BY {col} {}",
            if filter.desc { "DESC" } else { "ASC" }
        );
        let params: Vec<&(dyn tokio_postgres::types::ToSql + Sync)> = owned
            .iter()
            .map(|s| s as &(dyn tokio_postgres::types::ToSql + Sync))
            .collect();
        let rows = self
            .conn()
            .await?
            .query(&sql, &params)
            .await
            .map_err(pg_err)?;
        rows.iter().map(row_to_record).collect()
    }

    /// Full-corpus scan for the R4.1 staleness framework: every document
    /// plus whether any of its chunks carries `colbert_rows` (the
    /// legacy multivec signal for documents written before the `mv_fp`
    /// metadata stamp existed).
    pub async fn staleness_scan(&self) -> Result<Vec<(DocumentRecord, bool)>> {
        let client = self.conn().await?;
        let rows = client
            .query(
                &format!(
                    "SELECT {DOC_COLS}, \
                     EXISTS(SELECT 1 FROM chunks c \
                            WHERE c.document_id = d.id AND c.colbert_rows IS NOT NULL) \
                     FROM documents d ORDER BY d.path"
                ),
                &[],
            )
            .await
            .map_err(pg_err)?;
        rows.iter()
            .map(|r| {
                let has_mv = r.try_get::<_, bool>(DOC_COLS_LEN).unwrap_or(false);
                row_to_record(r).map(|d| (d, has_mv))
            })
            .collect()
    }

    /// R4.1: classify every document against the live [`StalenessProbe`]
    /// and tally per-dimension counts. One implementation shared by the
    /// admin staleness endpoint, `only_stale` reindex and boot warnings.
    pub async fn staleness_report(&self, probe: &StalenessProbe) -> Result<StalenessReport> {
        let mut report = StalenessReport::default();
        for (doc, has_mv_rows) in self.staleness_scan().await? {
            report.total += 1;
            let dims = staleness::classify(&doc, has_mv_rows, probe);
            if dims.is_empty() {
                continue;
            }
            report.stale_docs += 1;
            for d in &dims {
                match d {
                    staleness::StaleDimension::Embedder => report.stale_by_embedder += 1,
                    staleness::StaleDimension::Bm25 => report.stale_by_bm25 += 1,
                    staleness::StaleDimension::Multivec => report.stale_by_multivec += 1,
                    staleness::StaleDimension::Dedup => report.stale_by_dedup += 1,
                }
            }
            report.docs.push(StaleDoc {
                id: doc.id,
                path: doc.path,
                doc_type: doc.doc_type,
                dimensions: dims,
            });
        }
        Ok(report)
    }

    /// Delete a document and its chunk offsets. Returns deleted chunk ids so
    /// the vector engine can drop the points too. `blobs` rows cascade
    /// via the documents FK.
    pub async fn delete_document(&self, id: DocumentId) -> Result<Vec<ChunkId>> {
        let mut client = self.conn().await?;
        let tx = client.transaction().await.map_err(pg_err)?;
        let id_s = id.to_string();
        let id_rows = tx
            .query(
                "SELECT id, COALESCE(lex_text, text) FROM chunks WHERE document_id=$1",
                &[&id_s],
            )
            .await
            .map_err(pg_err)?;
        let ids: Vec<ChunkId> = id_rows
            .iter()
            .filter_map(|r| r.get::<usize, String>(0usize).parse().ok())
            .collect();
        // BM25 stats: every deleted chunk contributes its unique terms
        // and token count back out of the corpus totals — inside the
        // same transaction so stats can never diverge from chunk rows.
        let old_texts: Vec<String> = id_rows
            .iter()
            .map(|r| r.get::<usize, String>(1usize))
            .collect();
        let (df, tokens) = bm25::corpus_contrib(old_texts.iter().map(String::as_str));
        // one transaction — a crash between the DELETEs would leave a
        // document row whose chunks are already gone
        tx.execute("DELETE FROM chunks WHERE document_id=$1", &[&id_s])
            .await
            .map_err(pg_err)?;
        tx.execute("DELETE FROM documents WHERE id=$1", &[&id_s])
            .await
            .map_err(pg_err)?;
        // R3.3/R3.4 dedup registry: this doc's skip-records die with
        // it. For hashes it OWNED, propagation runs in the same
        // transaction (issue #31): each orphaned hash enqueues its
        // single best live carrier (lowest doc id among dedup_refs
        // docs that still exist) for re-ingest; hashes with no live
        // carrier are genuinely gone and their registry rows drop.
        // Refs other docs hold survive either way — they are the
        // carrier map healing walks.
        tx.execute("DELETE FROM dedup_refs WHERE doc_id=$1", &[&id_s])
            .await
            .map_err(pg_err)?;
        // a deleted doc can never be healed — drop any pending
        // reingest queue row pointing at it
        tx.execute("DELETE FROM dedup_reindex_queue WHERE doc_id=$1", &[&id_s])
            .await
            .map_err(pg_err)?;
        tx.execute(
            "WITH owned AS (
                 SELECT hash FROM dedup_paragraphs WHERE owner_doc_id=$1
             ),
             carriers AS (
                 SELECT DISTINCT ON (r.para_hash) r.para_hash AS hash, r.doc_id
                 FROM dedup_refs r
                 JOIN documents d ON d.id = r.doc_id
                 WHERE r.doc_id <> $1
                   AND r.para_hash IN (SELECT hash FROM owned)
                 ORDER BY r.para_hash, r.doc_id
             ),
             kept AS (
                 UPDATE dedup_paragraphs p
                 SET first_seen_at = 0
                 WHERE p.owner_doc_id=$1
                   AND p.hash IN (SELECT hash FROM carriers)
             ),
             enq AS (
                 INSERT INTO dedup_reindex_queue(doc_id, enqueued_at)
                 SELECT doc_id, (extract(epoch from now()))::bigint
                 FROM carriers
                 ON CONFLICT (doc_id) DO NOTHING
             )
             DELETE FROM dedup_paragraphs p
             WHERE p.owner_doc_id=$1
               AND NOT EXISTS (SELECT 1 FROM carriers c WHERE c.hash = p.hash)",
            &[&id_s],
        )
        .await
        .map_err(pg_err)?;
        bm25_apply_delta(&tx, &negate(df), -(ids.len() as i64), -tokens).await?;
        tx.commit().await.map_err(pg_err)?;
        Ok(ids)
    }

    // ----------------------------------------------------------------- chunks

    /// Replace all chunk rows of a document atomically. BM25 corpus
    /// statistics move in the same transaction: old chunk texts are
    /// re-tokenized for the df decrement (df counts chunks, so each
    /// deleted chunk removes one count per unique term it held) and the
    /// new chunks contribute theirs — an unchanged re-index is net-zero.
    pub async fn replace_chunks(&self, document_id: DocumentId, chunks: &[Chunk]) -> Result<()> {
        self.replace_chunks_inner(document_id, chunks, &[], None, None)
            .await
    }

    /// [`replace_chunks`] plus per-chunk multivec row counts (R2.6):
    /// `colbert_rows[i]` is `Some(n)` when chunk `i` carries `n` stored
    /// ColBERT token rows, `None`/missing when it has none — persisted
    /// to `chunks.colbert_rows` for the storage-report distribution.
    pub async fn replace_chunks_colbert(
        &self,
        record: &DocumentRecord,
        chunks: &[Chunk],
        colbert_rows: &[Option<u32>],
    ) -> Result<()> {
        self.replace_chunks_inner(record.id, chunks, colbert_rows, None, Some(record))
            .await
    }

    /// [`replace_chunks_colbert`] plus the R3.3 dedup registry writes —
    /// claims/refs commit in the same transaction as the chunk rows.
    pub async fn replace_chunks_dedup(
        &self,
        record: &DocumentRecord,
        chunks: &[Chunk],
        colbert_rows: &[Option<u32>],
        dedup: &DedupWrite,
    ) -> Result<()> {
        self.replace_chunks_inner(record.id, chunks, colbert_rows, Some(dedup), Some(record))
            .await
    }

    async fn replace_chunks_inner(
        &self,
        document_id: DocumentId,
        chunks: &[Chunk],
        colbert_rows: &[Option<u32>],
        dedup: Option<&DedupWrite>,
        record: Option<&DocumentRecord>,
    ) -> Result<()> {
        let mut client = self.conn().await?;
        let tx = client.transaction().await.map_err(pg_err)?;
        let doc_s = document_id.to_string();
        // #75: when the caller passes the document record, the upsert
        // commits INSIDE this transaction — document row, chunk rows,
        // BM25 stats and the dedup plan are one atomic unit. A crash
        // mid-ingest can no longer leave `documents.hash` pointing at
        // content the chunks table never received (the hash-skip would
        // then suppress re-ingest permanently). The upsert precedes the
        // chunk inserts so the `chunks.document_id` FK is satisfied for
        // first-time documents, and precedes the dedup confirmation
        // stamp below, which reads `documents.hash` from this row.
        if let Some(doc) = record {
            let meta = meta_to_jsonb(&doc.metadata);
            tx.execute(
                "INSERT INTO documents(id, source_id, path, hash, doc_type, size, modified,
                    indexed_at, chunk_count, metadata)
                 VALUES($1,$2,$3,$4,$5,$6,$7,$8,$9,$10)
                 ON CONFLICT(id) DO UPDATE SET hash=EXCLUDED.hash, size=EXCLUDED.size,
                    modified=EXCLUDED.modified, indexed_at=EXCLUDED.indexed_at,
                    chunk_count=EXCLUDED.chunk_count, metadata=EXCLUDED.metadata",
                &[
                    &doc.id.to_string(),
                    &doc.source_id.as_str(),
                    &doc.path,
                    &doc.hash,
                    &doc_type_str(doc.doc_type),
                    &(doc.size as i64),
                    &doc.modified.map(|d| dt_to_unix(&d)),
                    &dt_to_unix(&doc.indexed_at),
                    &(doc.chunk_count as i32),
                    &meta,
                ],
            )
            .await
            .map_err(pg_err)?;
        }
        let old_texts: Vec<String> = tx
            .query(
                "SELECT COALESCE(lex_text, text) FROM chunks WHERE document_id=$1",
                &[&doc_s],
            )
            .await
            .map_err(pg_err)?
            .iter()
            .map(|r| r.get::<usize, String>(0usize))
            .collect();
        let (old_df, old_tokens) = bm25::corpus_contrib(old_texts.iter().map(String::as_str));
        // #62: BM25 corpus stats describe the LEXICAL input — the masked
        // embed source, never the display text (deduped quotes must not
        // count toward df/avgdl). Fully-deduped chunks contribute "".
        let new_lex: Vec<&str> = chunks
            .iter()
            .map(|c| c.embed_source().unwrap_or(""))
            .collect();
        let (new_df, new_tokens) = bm25::corpus_contrib(new_lex.iter().copied());
        let mut delta: HashMap<String, i64> = HashMap::new();
        for (t, c) in old_df {
            *delta.entry(t).or_default() -= c;
        }
        for (t, c) in new_df {
            *delta.entry(t).or_default() += c;
        }
        delta.retain(|_, d| *d != 0);
        let d_chunks = chunks.len() as i64 - old_texts.len() as i64;
        let d_tokens = new_tokens - old_tokens;
        tx.execute("DELETE FROM chunks WHERE document_id=$1", &[&doc_s])
            .await
            .map_err(pg_err)?;
        for (i, c) in chunks.iter().enumerate() {
            let (x0, y0, x1, y1) = c
                .bbox
                .map(|b| {
                    (
                        Some(b.x0 as f64),
                        Some(b.y0 as f64),
                        Some(b.x1 as f64),
                        Some(b.y1 as f64),
                    )
                })
                .unwrap_or((None, None, None, None));
            let rows = colbert_rows.get(i).copied().flatten().map(|n| n as i32);
            // #72: persist lex_text only when the lexical input differs
            // from display text — dedup-masked embed input; empty string
            // marks a fully-deduped chunk. Ordinary chunks store NULL
            // (reads COALESCE to text) instead of duplicating every
            // chunk's text in postgres.
            let lex_src = c.embed_source().unwrap_or("");
            let lex: Option<&str> = if lex_src == c.text {
                None
            } else {
                Some(lex_src)
            };
            tx.execute(
                "INSERT INTO chunks(id, document_id, chunk_index, page, x0,y0,x1,y1,
                    line_start, line_end, text, token_count, colbert_rows, lex_text)
                 VALUES($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12,$13,$14)",
                &[
                    &c.id.to_string(),
                    &doc_s,
                    &(c.chunk_index as i32),
                    &(c.page as i32),
                    &x0,
                    &y0,
                    &x1,
                    &y1,
                    &c.line_range.map(|r| r.0 as i32),
                    &c.line_range.map(|r| r.1 as i32),
                    &c.text,
                    &(c.token_count as i32),
                    &rows,
                    &lex,
                ],
            )
            .await
            .map_err(pg_err)?;
        }
        bm25_apply_delta(&tx, &delta, d_chunks, d_tokens).await?;
        if let Some(d) = dedup {
            // refresh this doc's registry state: drop refs it no
            // longer holds and ownership rows for hashes it no longer
            // embeds, then write the new plan. Claims use ON CONFLICT
            // DO NOTHING — a hash another doc won stays theirs.
            tx.execute("DELETE FROM dedup_refs WHERE doc_id=$1", &[&doc_s])
                .await
                .map_err(pg_err)?;
            // R3.4/#64: ownership release propagates like owner deletion.
            // Hashes this doc owned but no longer claims get ONE live
            // carrier enqueued (lowest doc id) before the row is dropped
            // — the carrier's re-ingest re-claims the orphaned hash and
            // re-embeds it. Without this, dangling `dedup_refs` could
            // stay unembedded forever and the orphan-only heal scan
            // could never find them.
            tx.execute(
                "WITH dropped AS (
                     SELECT p.hash FROM dedup_paragraphs p
                     WHERE p.owner_doc_id=$1
                       AND NOT (p.hash = ANY($2::text[]))
                 ),
                 carriers AS (
                     SELECT DISTINCT ON (r.para_hash) r.para_hash AS hash, r.doc_id
                     FROM dedup_refs r
                     JOIN documents d ON d.id = r.doc_id
                     WHERE r.doc_id <> $1
                       AND r.para_hash IN (SELECT hash FROM dropped)
                     ORDER BY r.para_hash, r.doc_id
                 )
                 INSERT INTO dedup_reindex_queue(doc_id, enqueued_at)
                 SELECT doc_id, (extract(epoch from now()))::bigint
                 FROM carriers
                 ON CONFLICT (doc_id) DO NOTHING",
                &[&doc_s, &d.claims],
            )
            .await
            .map_err(pg_err)?;
            // no live carrier for a dropped hash → its remaining refs
            // point at dead docs / this doc: clean them instead of
            // accumulating dangling rows
            tx.execute(
                "WITH dropped AS (
                     SELECT p.hash FROM dedup_paragraphs p
                     WHERE p.owner_doc_id=$1
                       AND NOT (p.hash = ANY($2::text[]))
                 )
                 DELETE FROM dedup_refs r
                 WHERE r.para_hash IN (SELECT hash FROM dropped)
                   AND NOT EXISTS (
                       SELECT 1 FROM dedup_refs r2
                       JOIN documents d ON d.id = r2.doc_id
                       WHERE r2.para_hash = r.para_hash
                   )",
                &[&doc_s, &d.claims],
            )
            .await
            .map_err(pg_err)?;
            tx.execute(
                "DELETE FROM dedup_paragraphs
                 WHERE owner_doc_id=$1 AND NOT (hash = ANY($2::text[]))",
                &[&doc_s, &d.claims],
            )
            .await
            .map_err(pg_err)?;
            // #71 confirmation stamp: rows this doc owns (won at
            // `claim_dedup` time) get `owner_doc_hash` = the content
            // hash committing in this transaction — read from the
            // documents row the same transaction upserted just above
            // (#75). Rows another doc won are untouched (the
            // WHERE clause makes the conflict a no-op); rows losing a
            // mid-flight steal stay with the thief. Claims never
            // reaching this point keep NULL and are provably dead past
            // the grace window.
            tx.execute(
                "INSERT INTO dedup_paragraphs(hash, scheme, owner_doc_id,
                    first_seen_at, owner_doc_hash)
                 SELECT u.h, $2, $1, (extract(epoch from now()))::bigint,
                        (SELECT hash FROM documents WHERE id = $1)
                 FROM unnest($3::text[]) AS u(h)
                 ON CONFLICT (hash) DO UPDATE SET owner_doc_hash = EXCLUDED.owner_doc_hash
                 WHERE dedup_paragraphs.owner_doc_id = EXCLUDED.owner_doc_id",
                &[&doc_s, &d.scheme, &d.claims],
            )
            .await
            .map_err(pg_err)?;
            for h in &d.refs {
                tx.execute(
                    "INSERT INTO dedup_refs(doc_id, para_hash) VALUES($1,$2)
                     ON CONFLICT DO NOTHING",
                    &[&doc_s, h],
                )
                .await
                .map_err(pg_err)?;
            }
        }
        tx.commit().await.map_err(pg_err)
    }

    /// R3.3 atomic first-writer-wins claim (issue #30 race semantics):
    /// inserts `hashes` under `doc_id` ownership in one transaction and
    /// returns the subset owned by OTHER documents — the caller must
    /// mask those paragraphs out of the embedding input. The claim
    /// commits BEFORE embedding so a concurrent loser dedups instead of
    /// double-embedding; `owner == doc_id` (own earlier claim, e.g.
    /// crash-retry) is never returned — own content always re-embeds.
    pub async fn claim_dedup(
        &self,
        doc_id: &str,
        hashes: &[String],
        scheme: &str,
    ) -> Result<HashSet<String>> {
        let mut skipped = HashSet::new();
        if hashes.is_empty() {
            return Ok(skipped);
        }
        let mut client = self.conn().await?;
        let tx = client.transaction().await.map_err(pg_err)?;
        let hvec = hashes.to_vec();
        // R3.4 orphan rule at claim time: a hash whose owner document
        // no longer exists is treated as unregistered — steal the row
        // so this doc becomes owner and embeds the content. Without
        // this, a carrier re-ingesting after owner deletion would see
        // "owned by other" and keep skipping — the content would stay
        // unembedded forever.
        // #71: the steal also fires for provably dead UNCONFIRMED
        // claims — rows still lacking the chunk-commit confirmation
        // stamp (`owner_doc_hash IS NULL`) past the grace window whose
        // owner document exists: an inference failure or crash after
        // `claim_dedup` must not suppress the content for every other
        // carrier. The steal itself is unconfirmed until the new
        // owner's chunk commit stamps it.
        tx.execute(
            "UPDATE dedup_paragraphs p
             SET owner_doc_id=$1,
                 first_seen_at=(extract(epoch from now()))::bigint,
                 owner_doc_hash=NULL
             WHERE p.hash = ANY($2::text[])
               AND p.owner_doc_id <> $1
               AND p.first_seen_at < (extract(epoch from now()))::bigint - $3
               AND (NOT EXISTS (SELECT 1 FROM documents d WHERE d.id = p.owner_doc_id)
                    OR p.owner_doc_hash IS NULL)",
            &[&doc_id, &hvec, &DEAD_OWNER_GRACE_SECS],
        )
        .await
        .map_err(pg_err)?;
        tx.execute(
            "INSERT INTO dedup_paragraphs(hash, scheme, owner_doc_id, first_seen_at)
             SELECT u.h, $2, $1, (extract(epoch from now()))::bigint
             FROM unnest($3::text[]) AS u(h)
             ON CONFLICT (hash) DO NOTHING",
            &[&doc_id, &scheme, &hvec],
        )
        .await
        .map_err(pg_err)?;
        let rows = tx
            .query(
                "SELECT hash, owner_doc_id FROM dedup_paragraphs
                 WHERE hash = ANY($1::text[])",
                &[&hvec],
            )
            .await
            .map_err(pg_err)?;
        for r in &rows {
            let owner: String = r.get(1);
            if owner != doc_id {
                skipped.insert(r.get::<_, String>(0));
            }
        }
        tx.commit().await.map_err(pg_err)?;
        Ok(skipped)
    }

    /// R3.3 dedup registry lookup: which of `hashes` are already
    /// registered, and who owns them. Returns `hash -> owner_doc_id`.
    pub async fn dedup_lookup(&self, hashes: &[String]) -> Result<HashMap<String, String>> {
        if hashes.is_empty() {
            return Ok(HashMap::new());
        }
        let client = self.conn().await?;
        let hvec = hashes.to_vec();
        let rows = client
            .query(
                "SELECT hash, owner_doc_id FROM dedup_paragraphs
                 WHERE hash = ANY($1::text[])",
                &[&hvec],
            )
            .await
            .map_err(pg_err)?;
        Ok(rows
            .iter()
            .map(|r| {
                (
                    r.get::<usize, String>(0usize),
                    r.get::<usize, String>(1usize),
                )
            })
            .collect())
    }

    /// R3.3: hashes `doc_id` skipped (dedup_refs rows) — the healing
    /// map R3.4 walks when a registry owner is deleted.
    pub async fn dedup_refs_for(&self, doc_id: &str) -> Result<Vec<String>> {
        let client = self.conn().await?;
        let rows = client
            .query(
                "SELECT para_hash FROM dedup_refs WHERE doc_id=$1 ORDER BY para_hash",
                &[&doc_id],
            )
            .await
            .map_err(pg_err)?;
        Ok(rows
            .iter()
            .map(|r| r.get::<usize, String>(0usize))
            .collect())
    }

    /// R3.4: pending owner-deletion healing — carrier document ids
    /// awaiting re-ingest, oldest first.
    pub async fn dedup_queue_pending(&self, limit: i64) -> Result<Vec<String>> {
        let client = self.conn().await?;
        let rows = client
            .query(
                "SELECT doc_id FROM dedup_reindex_queue ORDER BY enqueued_at LIMIT $1",
                &[&limit],
            )
            .await
            .map_err(pg_err)?;
        Ok(rows
            .iter()
            .map(|r| r.get::<usize, String>(0usize))
            .collect())
    }

    /// R3.4: ack a healed carrier — call ONLY after its re-ingest
    /// committed, so a crash mid-drain resumes instead of losing work.
    pub async fn dedup_queue_ack(&self, doc_id: &str) -> Result<()> {
        let client = self.conn().await?;
        client
            .execute(
                "DELETE FROM dedup_reindex_queue WHERE doc_id=$1",
                &[&doc_id],
            )
            .await
            .map_err(pg_err)?;
        Ok(())
    }

    /// R3.4/#64 maintenance pass (`POST /admin/dedup/heal`): scans for
    /// inconsistent registry state and repairs what it can, all in one
    /// transaction —
    /// * orphaned owners (owner doc missing) WITH live carriers and no
    ///   pending queue row → enqueue the best carrier per hash;
    /// * dangling refs (hash has NO registry row, e.g. after an owner
    ///   modification dropped ownership) WITH live carriers → enqueue
    ///   the best carrier per hash;
    /// * orphaned owners with NO live carrier → drop the registry row
    ///   (content genuinely gone);
    /// * queue rows pointing at deleted carriers → drop them (the
    ///   orphan/dangling scans above re-enqueue a live alternate where
    ///   one exists);
    /// * `dedup_refs` rows whose carrier document is gone → drop them.
    pub async fn dedup_heal_outcome(&self) -> Result<DedupHealOutcome> {
        let mut client = self.conn().await?;
        let tx = client.transaction().await.map_err(pg_err)?;
        // #71: drop provably dead UNCONFIRMED claims first — rows whose
        // owner document EXISTS (so the orphan scan below can never see
        // them) but whose claim never reached a chunk commit
        // (`owner_doc_hash` still NULL past the grace window): inference
        // failure or crash after `claim_dedup`, e.g. a modified owner's
        // re-ingest dying after claiming new hashes. Dropping makes the
        // hash dangling, so the dangling scan below re-enqueues a live
        // carrier in the same transaction; with no refs at all the
        // paragraph simply becomes unregistered and the next honest
        // ingest embeds it. Rows within the grace window may belong to
        // in-flight ingests and are left alone — a rare late drop is
        // still safe (the owner's commit re-inserts confirmed or loses
        // to a thief, never double-embeds).
        let dropped_unconfirmed = tx
            .execute(
                "DELETE FROM dedup_paragraphs p
                 WHERE p.owner_doc_hash IS NULL
                   AND p.first_seen_at < (extract(epoch from now()))::bigint - $1
                   AND EXISTS (SELECT 1 FROM documents d WHERE d.id = p.owner_doc_id)",
                &[&DEAD_OWNER_GRACE_SECS],
            )
            .await
            .map_err(pg_err)?;
        let enq_orphans = tx
            .execute(
                "WITH orphaned AS (
                     SELECT p.hash FROM dedup_paragraphs p
                     WHERE p.first_seen_at < (extract(epoch from now()))::bigint - $1
                       AND NOT EXISTS (
                         SELECT 1 FROM documents d WHERE d.id = p.owner_doc_id
                     )
                 ),
                 carriers AS (
                     SELECT DISTINCT ON (r.para_hash) r.para_hash AS hash, r.doc_id
                     FROM dedup_refs r
                     JOIN documents d ON d.id = r.doc_id
                     WHERE r.para_hash IN (SELECT hash FROM orphaned)
                     ORDER BY r.para_hash, r.doc_id
                 )
                 INSERT INTO dedup_reindex_queue(doc_id, enqueued_at)
                 SELECT doc_id, (extract(epoch from now()))::bigint
                 FROM carriers
                 ON CONFLICT (doc_id) DO NOTHING",
                &[&DEAD_OWNER_GRACE_SECS],
            )
            .await
            .map_err(pg_err)?;
        let enq_dangling = tx
            .execute(
                "WITH dangling AS (
                     SELECT DISTINCT r.para_hash AS hash
                     FROM dedup_refs r
                     WHERE NOT EXISTS (
                         SELECT 1 FROM dedup_paragraphs p WHERE p.hash = r.para_hash
                     )
                 ),
                 carriers AS (
                     SELECT DISTINCT ON (r.para_hash) r.para_hash AS hash, r.doc_id
                     FROM dedup_refs r
                     JOIN documents d ON d.id = r.doc_id
                     WHERE r.para_hash IN (SELECT hash FROM dangling)
                     ORDER BY r.para_hash, r.doc_id
                 )
                 INSERT INTO dedup_reindex_queue(doc_id, enqueued_at)
                 SELECT doc_id, (extract(epoch from now()))::bigint
                 FROM carriers
                 ON CONFLICT (doc_id) DO NOTHING",
                &[],
            )
            .await
            .map_err(pg_err)?;
        let dropped_orphans = tx
            .execute(
                "WITH orphaned AS (
                     SELECT p.hash FROM dedup_paragraphs p
                     WHERE NOT EXISTS (
                         SELECT 1 FROM documents d WHERE d.id = p.owner_doc_id
                     )
                 )
                 DELETE FROM dedup_paragraphs p
                 WHERE p.hash IN (SELECT hash FROM orphaned)
                   AND NOT EXISTS (
                       SELECT 1 FROM dedup_refs r
                       JOIN documents d ON d.id = r.doc_id
                       WHERE r.para_hash = p.hash
                   )",
                &[],
            )
            .await
            .map_err(pg_err)?;
        let dropped_queue = tx
            .execute(
                "DELETE FROM dedup_reindex_queue q
                 WHERE NOT EXISTS (SELECT 1 FROM documents d WHERE d.id = q.doc_id)",
                &[],
            )
            .await
            .map_err(pg_err)?;
        let dropped_refs = tx
            .execute(
                "DELETE FROM dedup_refs r
                 WHERE NOT EXISTS (SELECT 1 FROM documents d WHERE d.id = r.doc_id)",
                &[],
            )
            .await
            .map_err(pg_err)?;
        tx.commit().await.map_err(pg_err)?;
        Ok(DedupHealOutcome {
            enqueued: enq_orphans + enq_dangling,
            dropped_orphan_rows: dropped_orphans,
            dropped_queue_rows: dropped_queue,
            dropped_dangling_refs: dropped_refs,
            dropped_unconfirmed_claims: dropped_unconfirmed,
        })
    }

    /// Tuple-compatible wrapper over [`Self::dedup_heal_outcome`].
    pub async fn dedup_heal(&self) -> Result<(u64, u64, u64)> {
        let o = self.dedup_heal_outcome().await?;
        Ok((o.enqueued, o.dropped_orphan_rows, o.dropped_queue_rows))
    }

    /// R3.4/#64 read-only consistency audit (`GET /admin/dedup/audit`):
    /// registry/queue/documents cross-counts for operator health
    /// checks — no mutation, safe to run anytime.
    pub async fn dedup_audit(&self) -> Result<DedupAudit> {
        let client = self.conn().await?;
        let row = client
            .query_one(
                "SELECT
                     (SELECT count(*) FROM dedup_paragraphs),
                     (SELECT count(*) FROM dedup_paragraphs p
                      WHERE EXISTS (SELECT 1 FROM documents d WHERE d.id = p.owner_doc_id)),
                     (SELECT count(*) FROM dedup_paragraphs p
                      WHERE NOT EXISTS (SELECT 1 FROM documents d WHERE d.id = p.owner_doc_id)),
                     (SELECT count(*) FROM dedup_refs),
                     (SELECT count(*) FROM dedup_refs r
                      WHERE NOT EXISTS (SELECT 1 FROM dedup_paragraphs p WHERE p.hash = r.para_hash)),
                     (SELECT count(*) FROM dedup_reindex_queue),
                     (SELECT count(*) FROM dedup_paragraphs p WHERE p.owner_doc_hash IS NULL)",
                &[],
            )
            .await
            .map_err(pg_err)?;
        Ok(DedupAudit {
            registered: row.get(0),
            owners_live: row.get(1),
            owners_missing: row.get(2),
            refs: row.get(3),
            dangling_refs: row.get(4),
            queued: row.get(5),
            unconfirmed: row.get(6),
        })
    }

    /// BM25 corpus-statistics snapshot for a set of terms: the
    /// `bm25_corpus` singleton (chunk count + total token length →
    /// avgdl) plus `df` for each requested term. Terms absent from
    /// `bm25_terms` report df=0 — [`Bm25Stats::idf`] handles that as
    /// the maximum-weight unseen term.
    pub async fn bm25_stats(&self, terms: &[String]) -> Result<Bm25Stats> {
        let client = self.conn().await?;
        let row = client
            .query_one(
                "SELECT chunk_count, total_len FROM bm25_corpus WHERE id = 1",
                &[],
            )
            .await
            .map_err(pg_err)?;
        let mut stats = Bm25Stats {
            chunk_count: row.get::<_, i64>(0usize).max(0) as u64,
            total_len: row.get::<_, i64>(1usize).max(0) as u64,
            df: HashMap::new(),
        };
        if !terms.is_empty() {
            let tvec = terms.to_vec();
            let rows = client
                .query(
                    "SELECT term, df FROM bm25_terms WHERE term = ANY($1::text[])",
                    &[&tvec],
                )
                .await
                .map_err(pg_err)?;
            for r in &rows {
                stats
                    .df
                    .insert(r.get::<_, String>(0usize), r.get::<_, i64>(1usize) as u64);
            }
        }
        Ok(stats)
    }

    /// Full BM25 corpus-statistics snapshot: the `bm25_corpus` singleton
    /// plus *every* `bm25_terms` row. Used by the BM25 vector refresh
    /// (R1.7) which needs df for all terms at once, not a query subset.
    pub async fn bm25_stats_snapshot(&self) -> Result<Bm25Stats> {
        let client = self.conn().await?;
        let row = client
            .query_one(
                "SELECT chunk_count, total_len FROM bm25_corpus WHERE id = 1",
                &[],
            )
            .await
            .map_err(pg_err)?;
        let mut stats = Bm25Stats {
            chunk_count: row.get::<_, i64>(0usize).max(0) as u64,
            total_len: row.get::<_, i64>(1usize).max(0) as u64,
            df: HashMap::new(),
        };
        let rows = client
            .query("SELECT term, df FROM bm25_terms", &[])
            .await
            .map_err(pg_err)?;
        for r in &rows {
            stats
                .df
                .insert(r.get::<_, String>(0usize), r.get::<_, i64>(1usize) as u64);
        }
        Ok(stats)
    }

    /// Keyset-paginated chunk scan for the BM25 vector refresh (R1.7):
    /// returns `(chunk_id, lexical_text)` for chunks with `id > after`,
    /// ordered by id, at most `limit` rows. `after` is the empty string
    /// for the first page. Chunk ids are uuid strings, so ordering is
    /// stable. #62: reads `lex_text` (dedup-masked input; empty string
    /// for fully-deduped chunks) — never the display text.
    pub async fn bm25_chunks_page(
        &self,
        after: &str,
        limit: i64,
    ) -> Result<Vec<(ChunkId, String)>> {
        let rows = self
            .conn()
            .await?
            .query(
                "SELECT id, COALESCE(lex_text, text) FROM chunks
                 WHERE id > $1 ORDER BY id LIMIT $2",
                &[&after, &limit],
            )
            .await
            .map_err(pg_err)?;
        rows.iter()
            .map(|r| {
                let id: String = r.get(0usize);
                let text: String = r.get(1usize);
                let cid = id.parse::<ChunkId>().unwrap_or_default();
                Ok((cid, text))
            })
            .collect()
    }

    /// Backstop rebuild of BM25 corpus statistics. Compares the tracked
    /// `bm25_corpus.chunk_count` against the real chunks table and, on
    /// mismatch — a pre-R1.2 database freshly migrated to schema v2, or
    /// any drift — recomputes df/N/total_len from chunk text in a
    /// single transaction. Idempotent: a consistent database returns
    /// immediately. Called once at engine open.
    pub async fn bm25_ensure_stats(&self) -> Result<()> {
        let client = self.conn().await?;
        let row = client
            .query_one(
                "SELECT (SELECT chunk_count FROM bm25_corpus WHERE id = 1), \
                        (SELECT COUNT(*) FROM chunks)",
                &[],
            )
            .await
            .map_err(pg_err)?;
        if row.get::<_, i64>(0usize) == row.get::<_, i64>(1usize) {
            return Ok(());
        }
        let mut client = self.conn().await?;
        let tx = client.transaction().await.map_err(pg_err)?;
        tx.execute("DELETE FROM bm25_terms", &[])
            .await
            .map_err(pg_err)?;
        // keyset pagination over chunk id — never OFFSET at scale
        let mut df: HashMap<String, i64> = HashMap::new();
        let mut total_len = 0i64;
        let mut chunk_count = 0i64;
        let mut last_id = String::new();
        loop {
            let rows = tx
                .query(
                    "SELECT id, COALESCE(lex_text, text) FROM chunks
                     WHERE id > $1 ORDER BY id LIMIT 5000",
                    &[&last_id],
                )
                .await
                .map_err(pg_err)?;
            if rows.is_empty() {
                break;
            }
            for r in &rows {
                last_id = r.get::<_, String>(0usize);
                let toks = bm25::tokenize(&r.get::<_, String>(1usize));
                total_len += toks.len() as i64;
                chunk_count += 1;
                let mut seen = std::collections::HashSet::new();
                for t in toks {
                    if seen.insert(t.clone()) {
                        *df.entry(t).or_insert(0) += 1;
                    }
                }
            }
            if rows.len() < 5000 {
                break;
            }
        }
        if !df.is_empty() {
            let terms: Vec<String> = df.keys().cloned().collect();
            let counts: Vec<i64> = df.values().copied().collect();
            tx.execute(
                "INSERT INTO bm25_terms(term, df) \
                 SELECT * FROM UNNEST($1::text[], $2::bigint[])",
                &[&terms, &counts],
            )
            .await
            .map_err(pg_err)?;
        }
        tx.execute(
            "UPDATE bm25_corpus SET chunk_count = $1, total_len = $2 WHERE id = 1",
            &[&chunk_count, &total_len],
        )
        .await
        .map_err(pg_err)?;
        tx.commit().await.map_err(pg_err)
    }

    pub async fn chunks_for_document(&self, document_id: DocumentId) -> Result<Vec<Chunk>> {
        let rows = self
            .conn()
            .await?
            .query(
                &format!(
                    "SELECT {CHUNK_COLS} FROM chunks WHERE document_id=$1 ORDER BY chunk_index"
                ),
                &[&document_id.to_string()],
            )
            .await
            .map_err(pg_err)?;
        rows.iter().map(row_to_chunk).collect()
    }

    /// Chunk plus its parent document path/type — used to enrich search hits.
    pub async fn get_chunk_with_doc(
        &self,
        chunk_id: ChunkId,
    ) -> Result<Option<(Chunk, DocumentRecord)>> {
        let doc_cols_prefixed = DOC_COLS
            .split(", ")
            .map(|c| format!("d.{c}"))
            .collect::<Vec<_>>()
            .join(", ");
        let chunk_cols_prefixed = CHUNK_COLS
            .split(", ")
            .map(|c| format!("c.{c}"))
            .collect::<Vec<_>>()
            .join(", ");
        let sql = format!(
            "SELECT {chunk_cols_prefixed}, {doc_cols_prefixed}
             FROM chunks c JOIN documents d ON d.id = c.document_id
             WHERE c.id=$1"
        );
        let row = self
            .conn()
            .await?
            .query_opt(&sql, &[&chunk_id.to_string()])
            .await
            .map_err(pg_err)?;
        row.map(|r| {
            // chunk cols 0..12, doc cols start at 12
            let chunk = row_to_chunk(&r)?;
            let doc = row_to_record_offset(&r, 12)?;
            Ok((chunk, doc))
        })
        .transpose()
    }

    // ---------------------------------------------------------------- counts

    pub async fn doc_count(&self) -> Result<u64> {
        let n: i64 = self
            .conn()
            .await?
            .query_one("SELECT COUNT(*) FROM documents", &[])
            .await
            .map_err(pg_err)?
            .get(0usize);
        Ok(n as u64)
    }

    pub async fn chunk_count(&self) -> Result<u64> {
        let n: i64 = self
            .conn()
            .await?
            .query_one("SELECT COUNT(*) FROM chunks", &[])
            .await
            .map_err(pg_err)?
            .get(0usize);
        Ok(n as u64)
    }

    // ------------------------------------------------------------ imap state

    /// `(uidvalidity, last_uid)` for a source's mailbox, if synced before.
    /// The sync cursor is keyed `source_id:mailbox` — two IMAP sources on
    /// different servers may share the mailbox name "INBOX" but must not
    /// share a UID cursor.
    pub async fn imap_get(
        &self,
        source_id: &SourceId,
        mailbox: &str,
    ) -> Result<Option<(u32, u32)>> {
        let key = format!("{source_id}:{mailbox}");
        let row = self
            .conn()
            .await?
            .query_opt(
                "SELECT uidvalidity, last_uid FROM imap_state WHERE mailbox=$1",
                &[&key],
            )
            .await
            .map_err(pg_err)?;
        row.map(|r| Ok((col::<i64, _>(&r, 0)? as u32, col::<i64, _>(&r, 1)? as u32)))
            .transpose()
    }

    pub async fn imap_update(
        &self,
        source_id: &SourceId,
        mailbox: &str,
        uidvalidity: u32,
        last_uid: u32,
    ) -> Result<()> {
        let key = format!("{source_id}:{mailbox}");
        self.conn()
            .await?
            .execute(
                "INSERT INTO imap_state(mailbox, uidvalidity, last_uid, last_sync)
                 VALUES($1,$2,$3,$4)
                 ON CONFLICT(mailbox) DO UPDATE SET uidvalidity=EXCLUDED.uidvalidity,
                    last_uid=EXCLUDED.last_uid, last_sync=EXCLUDED.last_sync",
                &[
                    &key,
                    &(uidvalidity as i64),
                    &(last_uid as i64),
                    &dt_to_unix(&Utc::now()),
                ],
            )
            .await
            .map_err(pg_err)?;
        Ok(())
    }

    // ------------------------------------------------------------------ blobs

    /// Persist raw bytes for virtual documents (IMAP messages) that have no
    /// backing file on disk — required by `/documents/{id}/stream`.
    pub async fn put_blob(&self, document_id: DocumentId, bytes: &[u8]) -> Result<()> {
        self.conn()
            .await?
            .execute(
                "INSERT INTO blobs(document_id, bytes) VALUES($1,$2)
                 ON CONFLICT(document_id) DO UPDATE SET bytes=EXCLUDED.bytes",
                &[&document_id.to_string(), &bytes],
            )
            .await
            .map_err(pg_err)?;
        Ok(())
    }

    pub async fn get_blob(&self, document_id: DocumentId) -> Result<Option<Vec<u8>>> {
        let row = self
            .conn()
            .await?
            .query_opt(
                "SELECT bytes FROM blobs WHERE document_id=$1",
                &[&document_id.to_string()],
            )
            .await
            .map_err(pg_err)?;
        row.map(|r| col::<Vec<u8>, _>(&r, 0)).transpose()
    }

    // ---------------------------------------------------------------- chat

    /// One persisted chat thread (row shape consumed by the REST layer).
    /// `user_id` may be empty for legacy/CLI-created threads.
    pub async fn chat_create_thread(&self, id: &str, title: &str, user_id: &str) -> Result<()> {
        let now = chrono::Utc::now().timestamp();
        self.conn()
            .await?
            .execute(
                "INSERT INTO chat_threads (id, title, user_id, created_at, updated_at)
                 VALUES ($1, $2, NULLIF($3, ''), $4, $4)",
                &[&id, &title, &user_id, &now],
            )
            .await
            .map_err(pg_err)?;
        Ok(())
    }

    /// Thread list rows: `(id, title, created_at, updated_at, running,
    /// awaiting, message_count, last_message)`. `user_id = None` lists all
    /// threads (admin); `Some(uid)` only that user's.
    pub async fn chat_threads(&self, q: &str, user_id: Option<&str>) -> Result<Vec<ChatThreadRow>> {
        // escape LIKE metachars — a literal `%`/`_` in the query must not
        // become a wildcard (postgres's default LIKE escape is backslash)
        let escaped = q
            .replace('\\', "\\\\")
            .replace('%', "\\%")
            .replace('_', "\\_");
        let like = format!("%{escaped}%");
        let rows = self
            .conn()
            .await?
            .query(
                "SELECT t.id, t.title, t.created_at, t.updated_at, t.running,
                        (t.pending_state IS NOT NULL AND NOT t.running),
                        (SELECT COUNT(*) FROM chat_messages m WHERE m.thread_id = t.id),
                        (SELECT m.content FROM chat_messages m
                          WHERE m.thread_id = t.id ORDER BY m.seq DESC LIMIT 1)
                 FROM chat_threads t
                 WHERE ($1 = '%%' OR t.title LIKE $1)
                   AND ($2::text IS NULL OR t.user_id = $2 OR t.user_id IS NULL)
                 ORDER BY t.updated_at DESC",
                &[&like, &user_id],
            )
            .await
            .map_err(pg_err)?;
        let mut out = Vec::with_capacity(rows.len());
        for r in &rows {
            out.push((
                col::<String, _>(&r, 0)?,
                col::<String, _>(&r, 1)?,
                col::<i64, _>(&r, 2)?,
                col::<i64, _>(&r, 3)?,
                col::<bool, _>(&r, 4)?,
                col::<bool, _>(&r, 5)?,
                col::<i64, _>(&r, 6)?,
                col::<Option<String>, _>(&r, 7)?,
            ));
        }
        Ok(out)
    }

    pub async fn chat_thread_exists(&self, id: &str) -> Result<bool> {
        let n: i64 = self
            .conn()
            .await?
            .query_one("SELECT COUNT(*) FROM chat_threads WHERE id=$1", &[&id])
            .await
            .map_err(pg_err)?
            .get(0usize);
        Ok(n > 0)
    }

    /// Owning user of a thread (`""` = legacy thread without owner).
    pub async fn chat_thread_user(&self, id: &str) -> Result<Option<String>> {
        let row = self
            .conn()
            .await?
            .query_opt(
                "SELECT COALESCE(user_id, '') FROM chat_threads WHERE id=$1",
                &[&id],
            )
            .await
            .map_err(pg_err)?;
        row.map(|r| col::<String, _>(&r, 0)).transpose()
    }

    /// One thread row: `(title, running, awaiting, model, reasoning_effort,
    /// live_state, todos)`.
    pub async fn chat_thread_row(&self, id: &str) -> Result<Option<ChatThreadInfo>> {
        let row = self
            .conn()
            .await?
            .query_opt(
                "SELECT title, running,
                        (pending_state IS NOT NULL AND NOT running),
                        model, reasoning_effort, live_state, todos
                 FROM chat_threads WHERE id=$1",
                &[&id],
            )
            .await
            .map_err(pg_err)?;
        row.map(|r| {
            Ok((
                col::<String, _>(&r, 0)?,
                col::<bool, _>(&r, 1)?,
                col::<bool, _>(&r, 2)?,
                col::<Option<String>, _>(&r, 3)?,
                col::<Option<String>, _>(&r, 4)?,
                col::<Option<String>, _>(&r, 5)?,
                col::<Option<String>, _>(&r, 6)?,
            ))
        })
        .transpose()
    }

    /// Per-thread model/effort overrides (`NULL` clears → global settings).
    pub async fn chat_update_thread_model(
        &self,
        id: &str,
        model: Option<&str>,
        effort: Option<&str>,
    ) -> Result<()> {
        let now = chrono::Utc::now().timestamp();
        self.conn()
            .await?
            .execute(
                "UPDATE chat_threads SET model=$2, reasoning_effort=$3, updated_at=$4 WHERE id=$1",
                &[&id, &model, &effort, &now],
            )
            .await
            .map_err(pg_err)?;
        Ok(())
    }

    /// PATCH semantics for the thread overrides: `None` = field absent →
    /// keep the stored value; `Some(None)` = explicit `null` → clear to
    /// the global default; `Some(Some(v))` = set.
    pub async fn chat_patch_thread_model(
        &self,
        id: &str,
        model: Option<Option<&str>>,
        effort: Option<Option<&str>>,
    ) -> Result<()> {
        let client = self.conn().await?;
        let row = client
            .query_opt(
                "SELECT model, reasoning_effort FROM chat_threads WHERE id=$1",
                &[&id],
            )
            .await
            .map_err(pg_err)?;
        let (cur_m, cur_e): (Option<String>, Option<String>) = row
            .map(|r| Ok::<_, Error>((col(&r, 0)?, col(&r, 1)?)))
            .transpose()?
            .unwrap_or((None, None));
        let new_m: Option<String> = match model {
            None => cur_m,
            Some(v) => v.map(str::to_owned),
        };
        let new_e: Option<String> = match effort {
            None => cur_e,
            Some(v) => v.map(str::to_owned),
        };
        let now = chrono::Utc::now().timestamp();
        client
            .execute(
                "UPDATE chat_threads SET model=$2, reasoning_effort=$3, updated_at=$4 WHERE id=$1",
                &[&id, &new_m, &new_e, &now],
            )
            .await
            .map_err(pg_err)?;
        Ok(())
    }

    /// `(running, has_pending)` flag pair for error discrimination.
    pub async fn chat_thread_flags(&self, id: &str) -> Result<(bool, bool)> {
        let row = self
            .conn()
            .await?
            .query_opt(
                "SELECT running, (pending_state IS NOT NULL) FROM chat_threads WHERE id=$1",
                &[&id],
            )
            .await
            .map_err(pg_err)?;
        row.map(|r| Ok((col::<bool, _>(&r, 0)?, col::<bool, _>(&r, 1)?)))
            .transpose()
            .map(|o| o.unwrap_or((false, false)))
    }

    pub async fn chat_delete_thread(&self, id: &str) -> Result<()> {
        self.conn()
            .await?
            .execute("DELETE FROM chat_threads WHERE id=$1", &[&id])
            .await
            .map_err(pg_err)?;
        Ok(())
    }

    /// Claim the run slot for a NEW user message: marks running, bumps the
    /// heartbeat, drops any paused context and resets stop/steer flags.
    /// Returns false while a live run holds the claim — mirrors
    /// RiskMaster's claim-then-run with the steal window.
    pub async fn chat_claim_run(&self, id: &str, title: &str, stale_secs: i64) -> Result<bool> {
        let now = chrono::Utc::now().timestamp();
        let n = self
            .conn()
            .await?
            .execute(
                "UPDATE chat_threads SET running=TRUE, last_beat=$2,
                    pending_state=NULL, live_state=NULL,
                    cancel_requested=FALSE, steer_queue='[]',
                    title = CASE WHEN title='' THEN $3 ELSE title END,
                    updated_at=$2
                 WHERE id=$1 AND (NOT running OR last_beat < $2::bigint - $4::bigint)",
                &[&id, &now, &title, &stale_secs],
            )
            .await
            .map_err(pg_err)?;
        Ok(n > 0)
    }

    /// Claim the run slot for a /continue: requires a parked context and
    /// deliberately does NOT clear `cancel_requested` — a stop issued
    /// while the old run still held the claim must reach the resumed
    /// run's first poll. Returns the pending_state when claimed.
    pub async fn chat_claim_continue(&self, id: &str, stale_secs: i64) -> Result<Option<String>> {
        let now = chrono::Utc::now().timestamp();
        let row = self
            .conn()
            .await?
            .query_opt(
                "UPDATE chat_threads SET running=TRUE, last_beat=$2, updated_at=$2
                 WHERE id=$1 AND pending_state IS NOT NULL
                   AND (NOT running OR last_beat < $2::bigint - $3::bigint)
                 RETURNING pending_state",
                &[&id, &now, &stale_secs],
            )
            .await
            .map_err(pg_err)?;
        row.map(|r| col::<String, _>(&r, 0)).transpose()
    }

    /// Heartbeat — keeps a live run's claim fresh against the steal window.
    pub async fn chat_heartbeat(&self, id: &str) {
        let now = chrono::Utc::now().timestamp();
        if let Ok(c) = self.conn().await {
            let _ = c
                .execute(
                    "UPDATE chat_threads SET last_beat=$2 WHERE id=$1",
                    &[&id, &now],
                )
                .await;
        }
    }

    /// Ask the in-flight run to halt (idempotent — ok when idle).
    pub async fn chat_set_cancel(&self, id: &str) -> Result<bool> {
        let n = self
            .conn()
            .await?
            .execute(
                "UPDATE chat_threads SET cancel_requested=TRUE WHERE id=$1 AND running",
                &[&id],
            )
            .await
            .map_err(pg_err)?;
        Ok(n > 0)
    }

    /// Append a steering message to the run's queue — only while running.
    /// The `||` jsonb concat + row lock make the append atomic against
    /// concurrent pollers, matching the sqlite json_insert semantics.
    pub async fn chat_append_steer(&self, id: &str, content: &str) -> Result<bool> {
        let n = self
            .conn()
            .await?
            .execute(
                "UPDATE chat_threads
                 SET steer_queue = (steer_queue::jsonb || to_jsonb($2::text))::text
                 WHERE id=$1 AND running",
                &[&id, &content],
            )
            .await
            .map_err(pg_err)?;
        Ok(n > 0)
    }

    /// Read `cancel_requested` and drain `steer_queue` atomically — the
    /// `FOR UPDATE` row lock blocks concurrent `chat_append_steer`s until
    /// the drain commits, so no steer is lost between polls.
    pub async fn chat_poll_control(&self, id: &str) -> (bool, Vec<String>) {
        let mut client = match self.conn().await {
            Ok(c) => c,
            Err(_) => return (false, Vec::new()),
        };
        let tx = match client.transaction().await {
            Ok(t) => t,
            Err(_) => return (false, Vec::new()),
        };
        let row = tx
            .query_opt(
                "SELECT cancel_requested, steer_queue FROM chat_threads WHERE id=$1 FOR UPDATE",
                &[&id],
            )
            .await;
        let Ok(Some(row)) = row else {
            let _ = tx.commit().await;
            return (false, Vec::new());
        };
        let cancel: bool = row.get(0usize);
        let queue_json: String = row.get(1usize);
        let _ = tx
            .execute(
                "UPDATE chat_threads SET steer_queue='[]' WHERE id=$1",
                &[&id],
            )
            .await;
        let _ = tx.commit().await;
        let queue: Vec<String> = serde_json::from_str(&queue_json).unwrap_or_default();
        (cancel, queue)
    }

    /// Cheap cancel-only probe used mid-stream and between tool calls.
    pub async fn chat_is_cancel(&self, id: &str) -> bool {
        let Ok(c) = self.conn().await else {
            return false;
        };
        c.query_opt(
            "SELECT cancel_requested FROM chat_threads WHERE id=$1",
            &[&id],
        )
        .await
        .ok()
        .flatten()
        .and_then(|r| col::<bool, _>(&r, 0).ok())
        .unwrap_or(false)
    }

    /// Step-boundary checkpoint: resumable context + display snapshot.
    /// The claim stays held — only a crash/park releases it.
    pub async fn chat_checkpoint(&self, id: &str, pending: &str, live: &str) {
        if let Ok(c) = self.conn().await {
            let _ = c
                .execute(
                    "UPDATE chat_threads SET pending_state=$2, live_state=$3 WHERE id=$1",
                    &[&id, &pending, &live],
                )
                .await;
        }
    }

    /// Persist only the display snapshot (cheap, per streamed chunk batch).
    pub async fn chat_save_live(&self, id: &str, live: &str) {
        if let Ok(c) = self.conn().await {
            let _ = c
                .execute(
                    "UPDATE chat_threads SET live_state=$2 WHERE id=$1",
                    &[&id, &live],
                )
                .await;
        }
    }

    /// Park a resumable run: keep pending_state, release the claim, clear
    /// the consumed cancel flag — the client shows "Fortsetzen".
    pub async fn chat_park_run(&self, id: &str, pending: &str, live: &str) {
        let now = chrono::Utc::now().timestamp();
        if let Ok(c) = self.conn().await {
            let _ = c
                .execute(
                    "UPDATE chat_threads SET pending_state=$2, live_state=$3, running=FALSE,
                        cancel_requested=FALSE, last_beat=$4, updated_at=$4 WHERE id=$1",
                    &[&id, &pending, &live, &now],
                )
                .await;
        }
    }

    /// Release the claim after a run ERROR — unlike `chat_finish_run`
    /// this preserves `pending_state`/`live_state` so `/continue` can
    /// resume from the last checkpoint.
    pub async fn chat_fail_run(&self, id: &str) -> Result<()> {
        let now = chrono::Utc::now().timestamp();
        self.conn()
            .await?
            .execute(
                "UPDATE chat_threads SET running=FALSE, cancel_requested=FALSE,
                    last_beat=$2, updated_at=$2 WHERE id=$1",
                &[&id, &now],
            )
            .await
            .map_err(pg_err)?;
        Ok(())
    }

    /// Terminal release: clears context+snapshot, stores final todos,
    /// releases the claim (used after a finished run AND on error).
    pub async fn chat_finish_run(&self, id: &str, todos: &str) -> Result<()> {
        let now = chrono::Utc::now().timestamp();
        self.conn()
            .await?
            .execute(
                "UPDATE chat_threads SET pending_state=NULL, live_state=NULL,
                    todos=$2, running=FALSE, last_beat=$3, updated_at=$3 WHERE id=$1",
                &[&id, &todos, &now],
            )
            .await
            .map_err(pg_err)?;
        Ok(())
    }

    /// Startup cleanup: spawned runs die with the process — every claim is
    /// dead, so release them all (parked threads stay /continue-able).
    pub async fn chat_release_dead_claims(&self) -> Result<usize> {
        let n = self
            .conn()
            .await?
            .execute(
                "UPDATE chat_threads SET running=FALSE, cancel_requested=FALSE WHERE running",
                &[],
            )
            .await
            .map_err(pg_err)?;
        Ok(n as usize)
    }

    /// Persist a message; seq is assigned inside the INSERT via MAX+1 so
    /// concurrent writers can't read the same next value. (The chat run
    /// claim serializes writers per thread; a (thread_id, seq) unique
    /// violation would surface as an error, same as sqlite.)
    #[allow(clippy::too_many_arguments)]
    pub async fn chat_add_message(
        &self,
        thread_id: &str,
        id: &str,
        role: &str,
        content: &str,
        citations: &str,
        reasoning: &str,
        model: &str,
    ) -> Result<i64> {
        let now = chrono::Utc::now().timestamp();
        let row = self
            .conn()
            .await?
            .query_one(
                "INSERT INTO chat_messages (id, thread_id, seq, role, content, citations, reasoning, model, created_at)
                 SELECT $1, $2, COALESCE(MAX(seq), 0) + 1, $3, $4, $5, $6, $7, $8
                 FROM chat_messages WHERE thread_id = $2
                 RETURNING seq",
                &[&id, &thread_id, &role, &content, &citations, &reasoning, &model, &now],
            )
            .await
            .map_err(pg_err)?;
        Ok(row.get::<usize, i32>(0usize) as i64)
    }

    /// Message rows: `(id, seq, role, content, citations, reasoning,
    /// model, created_at)` ordered by seq.
    pub async fn chat_messages(&self, thread_id: &str) -> Result<Vec<ChatMessageRow>> {
        let rows = self
            .conn()
            .await?
            .query(
                "SELECT id, seq, role, content, citations, reasoning, model, created_at
                 FROM chat_messages WHERE thread_id=$1 ORDER BY seq",
                &[&thread_id],
            )
            .await
            .map_err(pg_err)?;
        rows.iter().map(chat_msg_row).collect()
    }

    /// Last `limit` messages in ASC order — the model context prefix.
    pub async fn chat_history(&self, thread_id: &str, limit: i64) -> Result<Vec<ChatMessageRow>> {
        let rows = self
            .conn()
            .await?
            .query(
                "SELECT id, seq, role, content, citations, reasoning, model, created_at
                 FROM (SELECT * FROM chat_messages WHERE thread_id=$1 ORDER BY seq DESC LIMIT $2)
                 ORDER BY seq",
                &[&thread_id, &limit],
            )
            .await
            .map_err(pg_err)?;
        rows.iter().map(chat_msg_row).collect()
    }

    /// Persist one tool-call row against its assistant message.
    pub async fn chat_add_tool_call(&self, call: &ChatToolCallInsert<'_>) -> Result<()> {
        self.conn()
            .await?
            .execute(
                "INSERT INTO chat_tool_calls
                 (message_id, seq, name, arguments, result, status, duration_ms, pos, ref)
                 VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9)",
                &[
                    &call.message_id,
                    &(call.seq as i32),
                    &call.name,
                    &call.arguments,
                    &call.result,
                    &call.status,
                    &call.duration_ms.map(|v| v as i32),
                    &call.pos.map(|v| v as i32),
                    &call.ref_json,
                ],
            )
            .await
            .map_err(pg_err)?;
        Ok(())
    }

    /// All tool-call rows of a thread (joined via the message).
    pub async fn chat_tool_calls(&self, thread_id: &str) -> Result<Vec<ChatToolCallRow>> {
        let rows = self
            .conn()
            .await?
            .query(
                "SELECT c.seq, c.name, c.arguments, c.status, c.duration_ms,
                        c.message_id, c.pos, c.ref
                 FROM chat_tool_calls c JOIN chat_messages m ON m.id = c.message_id
                 WHERE m.thread_id=$1 ORDER BY c.message_id, c.seq",
                &[&thread_id],
            )
            .await
            .map_err(pg_err)?;
        let mut out = Vec::with_capacity(rows.len());
        for r in &rows {
            out.push((
                col::<i32, _>(&r, 0)? as i64,
                col::<String, _>(&r, 1)?,
                col::<Option<String>, _>(&r, 2)?,
                col::<String, _>(&r, 3)?,
                col::<Option<i32>, _>(&r, 4)?.map(|v| v as i64),
                col::<String, _>(&r, 5)?,
                col::<Option<i32>, _>(&r, 6)?.map(|v| v as i64),
                col::<Option<String>, _>(&r, 7)?,
            ));
        }
        Ok(out)
    }

    /// Generic runtime-settings kv (JSON blobs under namespaced keys).
    pub async fn get_setting(&self, key: &str) -> Result<Option<String>> {
        let row = self
            .conn()
            .await?
            .query_opt("SELECT value FROM runtime_settings WHERE key=$1", &[&key])
            .await
            .map_err(pg_err)?;
        row.map(|r| col::<String, _>(&r, 0)).transpose()
    }

    pub async fn set_setting(&self, key: &str, value: &str) -> Result<()> {
        self.conn()
            .await?
            .execute(
                "INSERT INTO runtime_settings(key,value) VALUES($1,$2)
                 ON CONFLICT(key) DO UPDATE SET value=EXCLUDED.value",
                &[&key, &value],
            )
            .await
            .map_err(pg_err)?;
        Ok(())
    }

    /// Delete a runtime setting (no-op when absent) — used by the
    /// `reset-index-locks` recovery path (#65) to clear boot-fatal
    /// index locks.
    pub async fn delete_setting(&self, key: &str) -> Result<()> {
        self.conn()
            .await?
            .execute("DELETE FROM runtime_settings WHERE key=$1", &[&key])
            .await
            .map_err(pg_err)?;
        Ok(())
    }

    /// Single-row LLM settings (provider endpoint + budgets).
    pub async fn chat_settings(&self) -> Result<ChatSettingsRow> {
        let row = self
            .conn()
            .await?
            .query_opt(
                "SELECT base_url, api_key, model, reasoning_effort, max_steps,
                        context_tokens, chat_max_tokens, provider_max_tokens
                 FROM chat_settings WHERE id=1",
                &[],
            )
            .await
            .map_err(pg_err)?;
        let mut s = row
            .map(|r| {
                Ok::<_, Error>(ChatSettingsRow {
                    base_url: col(&r, 0)?,
                    api_key: col(&r, 1)?,
                    model: col(&r, 2)?,
                    reasoning_effort: col(&r, 3)?,
                    max_steps: col::<i32, _>(&r, 4)? as i64,
                    context_tokens: col::<i32, _>(&r, 5)? as i64,
                    chat_max_tokens: col::<i32, _>(&r, 6)? as i64,
                    provider_max_tokens: col::<i32, _>(&r, 7)? as i64,
                })
            })
            .transpose()?
            .unwrap_or_default();
        // An unconfigured row must not shrink the run budget to
        // zero — normalize to the agent defaults.
        if s.max_steps <= 0 {
            s.max_steps = 12;
        }
        if s.context_tokens <= 0 {
            s.context_tokens = 128_000;
        }
        Ok(s)
    }

    pub async fn chat_put_settings(&self, s: &ChatSettingsRow) -> Result<()> {
        self.conn()
            .await?
            .execute(
                "INSERT INTO chat_settings (id, base_url, api_key, model, reasoning_effort,
                        max_steps, context_tokens, chat_max_tokens, provider_max_tokens)
                 VALUES (1, $1, $2, $3, $4, $5, $6, $7, $8)
                 ON CONFLICT(id) DO UPDATE SET
                    base_url=EXCLUDED.base_url, api_key=EXCLUDED.api_key,
                    model=EXCLUDED.model, reasoning_effort=EXCLUDED.reasoning_effort,
                    max_steps=EXCLUDED.max_steps, context_tokens=EXCLUDED.context_tokens,
                    chat_max_tokens=EXCLUDED.chat_max_tokens,
                    provider_max_tokens=EXCLUDED.provider_max_tokens",
                &[
                    &s.base_url,
                    &s.api_key,
                    &s.model,
                    &s.reasoning_effort,
                    &(s.max_steps as i32),
                    &(s.context_tokens as i32),
                    &(s.chat_max_tokens as i32),
                    &(s.provider_max_tokens as i32),
                ],
            )
            .await
            .map_err(pg_err)?;
        Ok(())
    }

    // ------------------------------------------------------------------
    // users / sessions / filters / grants / scope resolution rows
    // ------------------------------------------------------------------

    pub async fn user_count(&self) -> Result<i64> {
        let n: i64 = self
            .conn()
            .await?
            .query_one("SELECT COUNT(*) FROM users", &[])
            .await
            .map_err(pg_err)?
            .get(0usize);
        Ok(n)
    }

    pub async fn create_user(
        &self,
        id: &str,
        username: &str,
        pass_hash: &str,
        role: &str,
    ) -> Result<()> {
        self.conn()
            .await?
            .execute(
                "INSERT INTO users(id, username, pass_hash, role, created_at)
                 VALUES($1,$2,$3,$4,$5)",
                &[
                    &id,
                    &username,
                    &pass_hash,
                    &role,
                    &chrono::Utc::now().timestamp(),
                ],
            )
            .await
            .map_err(pg_err)?;
        Ok(())
    }

    /// `(UserRow, pass_hash)` — the hash never leaves the store layer.
    pub async fn user_by_username(&self, username: &str) -> Result<Option<(UserRow, String)>> {
        let row = self
            .conn()
            .await?
            .query_opt(
                "SELECT id, username, pass_hash, role, disabled, created_at
                 FROM users WHERE username=$1",
                &[&username],
            )
            .await
            .map_err(pg_err)?;
        row.map(|r| {
            Ok((
                UserRow {
                    id: col(&r, 0)?,
                    username: col(&r, 1)?,
                    role: col(&r, 3)?,
                    disabled: col::<bool, _>(&r, 4)?,
                    created_at: col::<i64, _>(&r, 5)?,
                },
                col::<String, _>(&r, 2)?,
            ))
        })
        .transpose()
    }

    pub async fn user_by_id(&self, id: &str) -> Result<Option<UserRow>> {
        let row = self
            .conn()
            .await?
            .query_opt(
                "SELECT id, username, role, disabled, created_at FROM users WHERE id=$1",
                &[&id],
            )
            .await
            .map_err(pg_err)?;
        row.map(|r| user_row(&r)).transpose()
    }

    pub async fn list_users(&self) -> Result<Vec<UserRow>> {
        let rows = self
            .conn()
            .await?
            .query(
                "SELECT id, username, role, disabled, created_at FROM users ORDER BY username",
                &[],
            )
            .await
            .map_err(pg_err)?;
        // user_row expects (id, username, role, disabled, created_at)
        let mut out = Vec::with_capacity(rows.len());
        for r in &rows {
            out.push(user_row(r)?);
        }
        Ok(out)
    }

    pub async fn update_user(
        &self,
        id: &str,
        role: Option<&str>,
        disabled: Option<bool>,
        pass_hash: Option<&str>,
    ) -> Result<()> {
        let client = self.conn().await?;
        if let Some(r) = role {
            client
                .execute("UPDATE users SET role=$2 WHERE id=$1", &[&id, &r])
                .await
                .map_err(pg_err)?;
        }
        if let Some(d) = disabled {
            client
                .execute("UPDATE users SET disabled=$2 WHERE id=$1", &[&id, &d])
                .await
                .map_err(pg_err)?;
        }
        if let Some(h) = pass_hash {
            client
                .execute("UPDATE users SET pass_hash=$2 WHERE id=$1", &[&id, &h])
                .await
                .map_err(pg_err)?;
        }
        Ok(())
    }

    pub async fn delete_user(&self, id: &str) -> Result<()> {
        self.conn()
            .await?
            .execute("DELETE FROM users WHERE id=$1", &[&id])
            .await
            .map_err(pg_err)?;
        Ok(())
    }

    // --- sessions ------------------------------------------------------

    pub async fn create_session(&self, token: &str, user_id: &str, ttl_secs: i64) -> Result<()> {
        let now = chrono::Utc::now().timestamp();
        self.conn()
            .await?
            .execute(
                "INSERT INTO sessions(token, user_id, created_at, expires_at)
                 VALUES($1,$2,$3,$4)",
                &[&token, &user_id, &now, &(now + ttl_secs)],
            )
            .await
            .map_err(pg_err)?;
        Ok(())
    }

    /// Token → user (live session, enabled account). Sliding expiry: a
    /// session older than 24 h gets pushed 30 days forward.
    pub async fn session_user(&self, token: &str) -> Result<Option<UserRow>> {
        let now = chrono::Utc::now().timestamp();
        let client = self.conn().await?;
        let row = client
            .query_opt(
                "SELECT u.id, u.username, u.role, u.disabled, u.created_at, s.expires_at
                 FROM sessions s JOIN users u ON u.id = s.user_id
                 WHERE s.token=$1 AND s.expires_at > $2 AND NOT u.disabled",
                &[&token, &now],
            )
            .await
            .map_err(pg_err)?;
        let Some(row) = row else { return Ok(None) };
        let user = user_row(&row)?;
        let exp: i64 = row.get(5usize);
        if exp - now < 24 * 3600 {
            let _ = client
                .execute(
                    "UPDATE sessions SET expires_at=$2 WHERE token=$1",
                    &[&token, &(now + 30 * 24 * 3600)],
                )
                .await;
        }
        Ok(Some(user))
    }

    // --- api keys ------------------------------------------------------

    /// Persist a service key. Only `key_hash` (SHA-256 of the presented
    /// secret) is stored — the raw `ragk_…` token is shown once at
    /// creation and never recoverable.
    pub async fn create_api_key(
        &self,
        id: &str,
        name: &str,
        key_hash: &str,
        prefix: &str,
        user_id: &str,
        scope_json: Option<&str>,
    ) -> Result<()> {
        let now = chrono::Utc::now().timestamp();
        self.conn()
            .await?
            .execute(
                "INSERT INTO api_keys(id, name, key_hash, prefix, user_id, scope_json, created_at)
                 VALUES($1,$2,$3,$4,$5,$6,$7)",
                &[&id, &name, &key_hash, &prefix, &user_id, &scope_json, &now],
            )
            .await
            .map_err(pg_err)?;
        Ok(())
    }

    /// Key hash → (bound user, optional scope JSON). Dead users/keys
    /// resolve to `None` exactly like expired sessions. `last_used_at`
    /// updates at most once per minute to keep reads read-mostly.
    pub async fn api_key_user(&self, key_hash: &str) -> Result<Option<(UserRow, Option<String>)>> {
        let now = chrono::Utc::now().timestamp();
        let client = self.conn().await?;
        let row = client
            .query_opt(
                "SELECT u.id, u.username, u.role, u.disabled, u.created_at, k.scope_json, k.last_used_at, k.id
                 FROM api_keys k JOIN users u ON u.id = k.user_id
                 WHERE k.key_hash=$1 AND NOT u.disabled",
                &[&key_hash],
            )
            .await
            .map_err(pg_err)?;
        let Some(row) = row else { return Ok(None) };
        let user = user_row(&row)?;
        let scope: Option<String> = row.get(5usize);
        let last: Option<i64> = row.get(6usize);
        let kid: String = row.get(7usize);
        if last.is_none_or(|t| now - t > 60) {
            let _ = client
                .execute(
                    "UPDATE api_keys SET last_used_at=$2 WHERE id=$1",
                    &[&kid, &now],
                )
                .await;
        }
        Ok(Some((user, scope)))
    }

    /// Everything the admin UI shows — never the hash.
    pub async fn list_api_keys(&self) -> Result<Vec<ApiKeyRow>> {
        let rows = self
            .conn()
            .await?
            .query(
                "SELECT k.id, k.name, k.prefix, u.username, k.scope_json, k.created_at, k.last_used_at
                 FROM api_keys k JOIN users u ON u.id = k.user_id ORDER BY k.created_at DESC",
                &[],
            )
            .await
            .map_err(pg_err)?;
        let mut out = Vec::with_capacity(rows.len());
        for r in &rows {
            out.push(ApiKeyRow {
                id: col(&r, 0)?,
                name: col(&r, 1)?,
                prefix: col(&r, 2)?,
                username: col(&r, 3)?,
                scope_json: col(&r, 4)?,
                created_at: col::<i64, _>(&r, 5)?,
                last_used_at: col::<Option<i64>, _>(&r, 6)?,
            });
        }
        Ok(out)
    }

    /// Hard-delete (revoke) a key; returns whether it existed.
    pub async fn delete_api_key(&self, id: &str) -> Result<bool> {
        let n = self
            .conn()
            .await?
            .execute("DELETE FROM api_keys WHERE id=$1", &[&id])
            .await
            .map_err(pg_err)?;
        Ok(n > 0)
    }

    /// Invalidate every session of a user (e.g. after a password reset).
    pub async fn delete_user_sessions(&self, user_id: &str) -> Result<usize> {
        let n = self
            .conn()
            .await?
            .execute("DELETE FROM sessions WHERE user_id=$1", &[&user_id])
            .await
            .map_err(pg_err)?;
        Ok(n as usize)
    }

    pub async fn delete_session(&self, token: &str) -> Result<()> {
        self.conn()
            .await?
            .execute("DELETE FROM sessions WHERE token=$1", &[&token])
            .await
            .map_err(pg_err)?;
        Ok(())
    }

    pub async fn purge_expired_sessions(&self) -> Result<usize> {
        let n = self
            .conn()
            .await?
            .execute(
                "DELETE FROM sessions WHERE expires_at < $1",
                &[&chrono::Utc::now().timestamp()],
            )
            .await
            .map_err(pg_err)?;
        Ok(n as usize)
    }

    // --- filters --------------------------------------------------------

    pub async fn create_filter(
        &self,
        id: &str,
        name: &str,
        owner_id: Option<&str>,
        expr: &str,
    ) -> Result<()> {
        let now = chrono::Utc::now().timestamp();
        self.conn()
            .await?
            .execute(
                "INSERT INTO filters(id, name, owner_id, expr, created_at, updated_at)
                 VALUES($1,$2,$3,$4,$5,$5)",
                &[&id, &name, &owner_id, &expr, &now],
            )
            .await
            .map_err(pg_err)?;
        Ok(())
    }

    pub async fn update_filter(&self, id: &str, name: &str, expr: &str) -> Result<()> {
        self.conn()
            .await?
            .execute(
                "UPDATE filters SET name=$2, expr=$3, updated_at=$4 WHERE id=$1",
                &[&id, &name, &expr, &chrono::Utc::now().timestamp()],
            )
            .await
            .map_err(pg_err)?;
        Ok(())
    }

    pub async fn delete_filter(&self, id: &str) -> Result<()> {
        self.conn()
            .await?
            .execute("DELETE FROM filters WHERE id=$1", &[&id])
            .await
            .map_err(pg_err)?;
        Ok(())
    }

    // --------------------------------------------------------------
    // saved searches — full SearchRequest JSON per user
    // --------------------------------------------------------------

    /// Insert or replace (owner,name) — upsert keeps `created_at` of the
    /// first save so the list order stays stable.
    pub async fn save_search(
        &self,
        id: &str,
        owner_id: &str,
        name: &str,
        request: &serde_json::Value,
    ) -> Result<()> {
        let now = chrono::Utc::now().timestamp();
        let req = request.to_string();
        self.conn()
            .await?
            .execute(
                "INSERT INTO saved_searches(id, owner_id, name, request_json, created_at)
                 VALUES($1,$2,$3,$4,$5)
                 ON CONFLICT(owner_id, name)
                 DO UPDATE SET request_json=EXCLUDED.request_json",
                &[&id, &owner_id, &name, &req, &now],
            )
            .await
            .map_err(pg_err)?;
        Ok(())
    }

    /// All searches of one user, newest first.
    pub async fn list_saved_searches(&self, owner_id: &str) -> Result<Vec<SavedSearchRow>> {
        let rows = self
            .conn()
            .await?
            .query(
                "SELECT id, owner_id, name, request_json, created_at
                 FROM saved_searches WHERE owner_id=$1 ORDER BY created_at DESC",
                &[&owner_id],
            )
            .await
            .map_err(pg_err)?;
        let mut out = Vec::with_capacity(rows.len());
        for r in &rows {
            out.push(SavedSearchRow {
                id: col(&r, 0)?,
                owner_id: col(&r, 1)?,
                name: col(&r, 2)?,
                request_json: col(&r, 3)?,
                created_at: col::<i64, _>(&r, 4)?,
            });
        }
        Ok(out)
    }

    /// One row — owner-scoped so a user can never read another's search.
    pub async fn get_saved_search(
        &self,
        id: &str,
        owner_id: &str,
    ) -> Result<Option<SavedSearchRow>> {
        let row = self
            .conn()
            .await?
            .query_opt(
                "SELECT id, owner_id, name, request_json, created_at
                 FROM saved_searches WHERE id=$1 AND owner_id=$2",
                &[&id, &owner_id],
            )
            .await
            .map_err(pg_err)?;
        row.map(|r| {
            Ok(SavedSearchRow {
                id: col(&r, 0)?,
                owner_id: col(&r, 1)?,
                name: col(&r, 2)?,
                request_json: col(&r, 3)?,
                created_at: col::<i64, _>(&r, 4)?,
            })
        })
        .transpose()
    }

    /// Delete one row — returns whether anything was removed (owner-scoped).
    pub async fn delete_saved_search(&self, id: &str, owner_id: &str) -> Result<bool> {
        let n = self
            .conn()
            .await?
            .execute(
                "DELETE FROM saved_searches WHERE id=$1 AND owner_id=$2",
                &[&id, &owner_id],
            )
            .await
            .map_err(pg_err)?;
        Ok(n > 0)
    }

    pub async fn get_filter(&self, id: &str) -> Result<Option<FilterRow>> {
        let row = self
            .conn()
            .await?
            .query_opt(
                "SELECT id, name, owner_id, expr, created_at, updated_at FROM filters WHERE id=$1",
                &[&id],
            )
            .await
            .map_err(pg_err)?;
        row.map(|r| filter_row(&r)).transpose()
    }

    /// Filters visible to a user: own ones plus any with a grant.
    /// `uid = None` lists all (admin).
    pub async fn filters_for_user(&self, uid: Option<&str>) -> Result<Vec<FilterRow>> {
        let rows = self
            .conn()
            .await?
            .query(
                "SELECT DISTINCT f.id, f.name, f.owner_id, f.expr, f.created_at, f.updated_at
                 FROM filters f
                 LEFT JOIN grants g ON g.filter_id = f.id
                 WHERE $1::text IS NULL OR f.owner_id IS NULL
                    OR f.owner_id = $1 OR g.user_id = $1
                 ORDER BY f.name",
                &[&uid],
            )
            .await
            .map_err(pg_err)?;
        rows.iter().map(filter_row).collect()
    }

    pub async fn filters_by_ids(&self, ids: &[String]) -> Result<Vec<FilterRow>> {
        if ids.is_empty() {
            return Ok(Vec::new());
        }
        let marks = (1..=ids.len())
            .map(|i| format!("${i}"))
            .collect::<Vec<_>>()
            .join(",");
        let sql = format!(
            "SELECT id, name, owner_id, expr, created_at, updated_at FROM filters WHERE id IN ({marks})"
        );
        let params: Vec<&(dyn tokio_postgres::types::ToSql + Sync)> = ids
            .iter()
            .map(|s| s as &(dyn tokio_postgres::types::ToSql + Sync))
            .collect();
        let rows = self
            .conn()
            .await?
            .query(&sql, &params)
            .await
            .map_err(pg_err)?;
        rows.iter().map(filter_row).collect()
    }

    // --- audit log --------------------------------------------------------

    /// Append an audit row. `kind` distinguishes session vs. `ragk_` key
    /// callers; `detail` carries redacted context (never secrets).
    pub async fn audit(
        &self,
        actor: &str,
        kind: &str,
        action: &str,
        target: Option<&str>,
        detail: Option<&str>,
    ) {
        let now = chrono::Utc::now().timestamp();
        let mut client = match self.conn().await {
            Ok(c) => c,
            Err(_) => return,
        };
        let tx = match client.transaction().await {
            Ok(t) => t,
            Err(_) => return,
        };
        let _ = tx
            .execute(
                "INSERT INTO audit_log(ts, actor, actor_kind, action, target, detail)
                 VALUES($1,$2,$3,$4,$5,$6)",
                &[&now, &actor, &kind, &action, &target, &detail],
            )
            .await;
        // row-cap retention: keep the newest 10k entries
        let _ = tx
            .execute(
                "DELETE FROM audit_log WHERE id NOT IN
                 (SELECT id FROM audit_log ORDER BY id DESC LIMIT 10000)",
                &[],
            )
            .await;
        let _ = tx.commit().await;
    }

    /// Newest-first audit rows, optionally filtered.
    pub async fn audit_list(
        &self,
        action: Option<&str>,
        actor: Option<&str>,
        limit: usize,
        offset: usize,
    ) -> Result<(Vec<serde_json::Value>, usize)> {
        let mut sql = String::from(
            "SELECT id, ts, actor, actor_kind, action, target, detail FROM audit_log WHERE TRUE",
        );
        let mut owned: Vec<String> = Vec::new();
        if let Some(a) = action {
            owned.push(a.to_owned());
        }
        if let Some(u) = actor {
            owned.push(u.to_owned());
        }
        let nfilters = owned.len();
        if action.is_some() {
            sql.push_str(" AND action=$1");
        }
        if actor.is_some() {
            sql.push_str(&format!(" AND actor=${}", nfilters));
        }
        let client = self.conn().await?;
        let params: Vec<&(dyn tokio_postgres::types::ToSql + Sync)> = owned
            .iter()
            .map(|s| s as &(dyn tokio_postgres::types::ToSql + Sync))
            .collect();
        let count_sql = format!("SELECT COUNT(*) FROM ({sql}) AS t");
        let total: i64 = client
            .query_one(&count_sql, &params)
            .await
            .map_err(pg_err)?
            .get(0usize);
        let lim = limit as i64;
        let off = offset as i64;
        sql.push_str(&format!(
            " ORDER BY id DESC LIMIT ${} OFFSET ${}",
            nfilters + 1,
            nfilters + 2
        ));
        let mut params2: Vec<&(dyn tokio_postgres::types::ToSql + Sync)> = params;
        params2.push(&lim);
        params2.push(&off);
        let rows = client.query(&sql, &params2).await.map_err(pg_err)?;
        let mut out = Vec::with_capacity(rows.len());
        for r in &rows {
            out.push(serde_json::json!({
                "id": col::<i64, _>(&r, 0)?, "ts": col::<i64, _>(&r, 1)?,
                "actor": col::<String, _>(&r, 2)?,
                "actorKind": col::<String, _>(&r, 3)?,
                "action": col::<String, _>(&r, 4)?,
                "target": col::<Option<String>, _>(&r, 5)?,
                "detail": col::<Option<String>, _>(&r, 6)?,
            }));
        }
        Ok((out, total as usize))
    }

    // --- grants ---------------------------------------------------------

    /// `(filter_id, mode)` rows granted to a user.
    pub async fn grants_for_user(&self, user_id: &str) -> Result<Vec<(String, String)>> {
        let rows = self
            .conn()
            .await?
            .query(
                "SELECT filter_id, mode FROM grants WHERE user_id=$1",
                &[&user_id],
            )
            .await
            .map_err(pg_err)?;
        let mut out = Vec::with_capacity(rows.len());
        for r in &rows {
            out.push((col::<String, _>(&r, 0)?, col::<String, _>(&r, 1)?));
        }
        Ok(out)
    }

    /// Replace a user's grants atomically (`[(filter_id, allow|deny)]`).
    pub async fn set_grants(&self, user_id: &str, grants: &[(String, String)]) -> Result<()> {
        let mut client = self.conn().await?;
        let tx = client.transaction().await.map_err(pg_err)?;
        tx.execute("DELETE FROM grants WHERE user_id=$1", &[&user_id])
            .await
            .map_err(pg_err)?;
        for (fid, mode) in grants {
            tx.execute(
                "INSERT INTO grants(user_id, filter_id, mode) VALUES($1,$2,$3)
                 ON CONFLICT(user_id, filter_id) DO UPDATE SET mode=EXCLUDED.mode",
                &[&user_id, fid, mode],
            )
            .await
            .map_err(pg_err)?;
        }
        tx.commit().await.map_err(pg_err)
    }

    // --- scope resolution rows ------------------------------------------

    /// Every document with the fields the scope evaluator needs —
    /// resolved against its source (name + fs path/mailbox).
    pub async fn doc_scope_rows(&self) -> Result<Vec<DocScopeFields>> {
        let rows = self
            .conn()
            .await?
            .query(
                "SELECT d.id, d.source_id, d.path, d.doc_type, d.metadata,
                        s.name, s.config_json
                 FROM documents d LEFT JOIN sources s ON s.id = d.source_id",
                &[],
            )
            .await
            .map_err(pg_err)?;
        let mut out = Vec::with_capacity(rows.len());
        for r in &rows {
            let id: String = r.get(0usize);
            let sid: String = r.get(1usize);
            let path: String = r.get(2usize);
            let dt: String = r.get(3usize);
            let meta_json: serde_json::Value = r.get(4usize);
            let sname: Option<String> = r.get(5usize);
            let scfg: Option<String> = r.get(6usize);
            let meta: HashMap<String, String> = meta_from_jsonb(&meta_json);
            let source_path = scfg
                .as_deref()
                .and_then(|c| serde_json::from_str::<serde_json::Value>(c).ok())
                .map(|cfg| {
                    if cfg["type"].as_str() == Some("imap") {
                        format!("imap://{}", cfg["mailbox"].as_str().unwrap_or_default())
                    } else {
                        cfg["path"]
                            .as_str()
                            .or_else(|| cfg["url"].as_str())
                            .unwrap_or_default()
                            .to_owned()
                    }
                })
                .unwrap_or_default();
            out.push(DocScopeFields {
                doc_id: id,
                source_id: sid,
                source_name: sname.unwrap_or_default(),
                source_path,
                // only real email documents get email predicates — a file
                // whose metadata happens to carry from/to/subject keys
                // (e.g. a Paperless correspondent) must never match an
                // `emailFrom`/`emailSubject` scope; empty strings never
                // match a non-empty glob
                email_folder: if dt == "email" {
                    email_folder_of(
                        &path,
                        meta.get("folder").map(String::as_str).unwrap_or_default(),
                    )
                } else {
                    String::new()
                },
                email_from: if dt == "email" {
                    meta.get("from").cloned().unwrap_or_default()
                } else {
                    String::new()
                },
                email_to: if dt == "email" {
                    meta.get("to").cloned().unwrap_or_default()
                } else {
                    String::new()
                },
                email_subject: if dt == "email" {
                    meta.get("subject").cloned().unwrap_or_default()
                } else {
                    String::new()
                },
                meta: meta.into_iter().collect(),
                path,
                doc_type: dt,
            });
        }
        Ok(out)
    }

    /// chunk id → owning document id, for candidate-level filtering.
    pub async fn doc_ids_for_chunks(
        &self,
        ids: &[ragnarok_core::ChunkId],
    ) -> Result<HashMap<ragnarok_core::ChunkId, String>> {
        if ids.is_empty() {
            return Ok(Default::default());
        }
        let marks = (1..=ids.len())
            .map(|i| format!("${i}"))
            .collect::<Vec<_>>()
            .join(",");
        let sql = format!("SELECT id, document_id FROM chunks WHERE id IN ({marks})");
        let owned: Vec<String> = ids.iter().map(|c| c.to_string()).collect();
        let params: Vec<&(dyn tokio_postgres::types::ToSql + Sync)> = owned
            .iter()
            .map(|s| s as &(dyn tokio_postgres::types::ToSql + Sync))
            .collect();
        let rows = self
            .conn()
            .await?
            .query(&sql, &params)
            .await
            .map_err(pg_err)?;
        let mut out = HashMap::new();
        for r in &rows {
            let cid: String = r.get(0usize);
            let did: String = r.get(1usize);
            if let Ok(u) = uuid::Uuid::parse_str(&cid) {
                out.insert(ragnarok_core::ChunkId::from_uuid(u), did);
            }
        }
        Ok(out)
    }

    // ------------------------------------------------------------ backup surface

    /// Portable application-side dump (S8): gzip JSONL snapshot of every
    /// user table inside one repeatable-read transaction. See
    /// [`crate::pgbackup`] for the format.
    pub async fn backup_to(&self, dest: &std::path::Path) -> Result<()> {
        crate::pgbackup::dump(self.pg(), dest).await
    }

    /// Restore a `.pgdump.gz` produced by [`Self::backup_to`]. Wipes all
    /// user tables first — callers must have operator confirmation.
    pub async fn restore_from(
        &self,
        src: &std::path::Path,
    ) -> Result<crate::pgbackup::RestoreReport> {
        crate::pgbackup::restore(self.pg(), src).await
    }

    /// deadpool occupancy for `/metrics`.
    pub fn pg_pool_stats(&self) -> crate::pg::PgPoolStats {
        self.pg.pool_stats()
    }

    /// Everything `storage-report` needs from postgres in one pass:
    /// database + per-table relation sizes, corpus counts, and the
    /// raw-text/source byte totals the amplification ratio divides by.
    pub async fn storage_stats(&self) -> Result<PgStorageStats> {
        let client = self.conn().await?;

        let db_bytes: i64 = client
            .query_one("SELECT pg_database_size(current_database())::bigint", &[])
            .await
            .map_err(pg_err)?
            .get(0);

        let rows = client
            .query(
                "SELECT c.relname,
                        pg_total_relation_size(c.oid)::bigint,
                        pg_relation_size(c.oid)::bigint,
                        pg_indexes_size(c.oid)::bigint
                 FROM pg_class c
                 JOIN pg_namespace n ON n.oid = c.relnamespace
                 WHERE n.nspname = 'public' AND c.relkind = 'r'
                 ORDER BY c.relname",
                &[],
            )
            .await
            .map_err(pg_err)?;
        let tables = rows
            .iter()
            .map(|r| TableSize {
                table: r.get(0),
                total_bytes: r.get(1),
                heap_bytes: r.get(2),
                index_bytes: r.get(3),
            })
            .collect();

        let row = client
            .query_one(
                "SELECT (SELECT count(*) FROM documents),
                        (SELECT count(*) FROM chunks),
                        COALESCE((SELECT sum(size) FROM documents), 0)::bigint,
                        COALESCE((SELECT sum(octet_length(text)) FROM chunks), 0)::bigint,
                        COALESCE((SELECT avg(token_count) FROM chunks), 0)::float8",
                &[],
            )
            .await
            .map_err(pg_err)?;

        Ok(PgStorageStats {
            database_bytes: db_bytes,
            tables,
            documents: row.get(0),
            chunks: row.get(1),
            source_bytes: row.get(2),
            text_bytes: row.get(3),
            avg_chunk_tokens: row.get(4),
        })
    }

    /// Multivec row-count distribution over `chunks.colbert_rows`
    /// (R2.6): how many chunks carry ColBERT rows, the row total, and
    /// avg/p95 — the "what does the adaptive policy cost" numbers for
    /// `storage-report`. NULL (no rows) is excluded from the
    /// distribution but reported via `chunks_without_rows`.
    pub async fn multivec_row_stats(&self) -> Result<PgMultivecStats> {
        let client = self.conn().await?;
        let row = client
            .query_one(
                "SELECT count(*) FILTER (WHERE colbert_rows IS NOT NULL),
                        count(*) FILTER (WHERE colbert_rows IS NULL),
                        COALESCE(sum(colbert_rows), 0)::bigint,
                        COALESCE(avg(colbert_rows), 0)::float8,
                        percentile_cont(0.95) WITHIN GROUP (ORDER BY colbert_rows)::float8
                 FROM chunks",
                &[],
            )
            .await
            .map_err(pg_err)?;
        let type_rows = client
            .query(
                "SELECT d.doc_type, count(*)::bigint, avg(c.colbert_rows)::float8
                 FROM chunks c JOIN documents d ON d.id = c.document_id
                 WHERE c.colbert_rows IS NOT NULL
                 GROUP BY d.doc_type ORDER BY d.doc_type",
                &[],
            )
            .await
            .map_err(pg_err)?;
        Ok(PgMultivecStats {
            chunks_with_rows: row.get(0),
            chunks_without_rows: row.get(1),
            total_rows: row.get(2),
            avg_rows: row.get(3),
            p95_rows: row.get(4),
            by_doc_type: type_rows
                .iter()
                .map(|r| PgMultivecDocType {
                    doc_type: r.get(0),
                    chunks_with_rows: r.get(1),
                    avg_rows: r.get(2),
                })
                .collect(),
        })
    }

    /// Assemble the full R0.1 [`StorageReport`]: postgres sizes +
    /// qdrant collection stats + corpus counts + derived ratios,
    /// including the R2.6 ColBERT row estimate. Shared by the
    /// `ragnarok storage-report` CLI and the eval harness so both
    /// measure identically. Read-only (migrations already ran at
    /// connect).
    pub async fn storage_report(
        &self,
        qdrant_url: &str,
        collection: &str,
    ) -> Result<ragnarok_core::storage_report::StorageReport> {
        use ragnarok_core::storage_report as sr;

        let pg = self.storage_stats().await?;
        let mv = self.multivec_row_stats().await?;
        let engine = crate::vector::VectorEngine::inspect(qdrant_url, collection).await?;
        let vstats = engine.collection_stats().await?;

        let (present, points, segments, indexed, dim, colbert_dim, quantized) = match &vstats {
            Some(s) => (
                true,
                s.points_count,
                s.segments_count,
                s.indexed_vectors_count,
                s.vector_dim,
                s.colbert_dim,
                s.quantized,
            ),
            None => (false, 0, 0, 0, None, None, false),
        };
        let vec_est = sr::estimate_vector_bytes(points, dim, quantized);
        // R2.6/#60: the `colbert` multivector is a second on-disk vector
        // storage the dense-only model doesn't see — estimate from the
        // collection's actual token-row width (native hidden dim for
        // ONNX, 128 for synthetic hashing).
        let colbert_est = sr::estimate_colbert_bytes_for_dim(mv.total_rows, colbert_dim);

        Ok(sr::StorageReport {
            schema: 1,
            generated_at: chrono::Utc::now().to_rfc3339(),
            postgres: sr::PostgresSection {
                database_bytes: pg.database_bytes,
                tables: pg
                    .tables
                    .iter()
                    .map(|t| sr::PostgresTable {
                        table: t.table.clone(),
                        total_bytes: t.total_bytes,
                        heap_bytes: t.heap_bytes,
                        index_bytes: t.index_bytes,
                    })
                    .collect(),
            },
            vector: sr::VectorSection {
                collection: collection.to_string(),
                present,
                points_count: points,
                segments_count: segments,
                indexed_vectors_count: indexed,
                vector_dim: dim,
                quantized,
                estimated_bytes: vec_est + colbert_est,
                colbert_estimated_bytes: colbert_est,
                methodology: sr::VECTOR_METHODOLOGY.into(),
            },
            corpus: sr::CorpusSection {
                documents: pg.documents,
                chunks: pg.chunks,
                avg_chunk_tokens: pg.avg_chunk_tokens,
                source_bytes: pg.source_bytes,
                text_bytes: pg.text_bytes,
            },
            derived: sr::compute_derived(
                pg.database_bytes,
                vec_est + colbert_est,
                pg.chunks,
                pg.text_bytes,
                pg.source_bytes,
            ),
            multivec: sr::MultivecSection {
                chunks_with_rows: mv.chunks_with_rows,
                chunks_without_rows: mv.chunks_without_rows,
                total_rows: mv.total_rows,
                avg_rows: mv.avg_rows,
                p95_rows: mv.p95_rows,
                by_doc_type: mv
                    .by_doc_type
                    .iter()
                    .map(|t| sr::MultivecDocType {
                        doc_type: t.doc_type.clone(),
                        chunks_with_rows: t.chunks_with_rows,
                        avg_rows: t.avg_rows,
                    })
                    .collect(),
            },
        })
    }
}

/// Multivec row-count distribution from `chunks.colbert_rows` (R2.6).
#[derive(Debug, Clone, serde::Serialize)]
pub struct PgMultivecStats {
    pub chunks_with_rows: i64,
    pub chunks_without_rows: i64,
    pub total_rows: i64,
    /// Mean rows over row-bearing chunks only.
    pub avg_rows: f64,
    /// p95 rows over row-bearing chunks (`None` when there are none).
    pub p95_rows: Option<f64>,
    pub by_doc_type: Vec<PgMultivecDocType>,
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct PgMultivecDocType {
    pub doc_type: String,
    pub chunks_with_rows: i64,
    pub avg_rows: f64,
}

/// Per-table on-disk accounting from `pg_total_relation_size` —
/// heap + TOAST + indexes, exactly what `pg_dump`-level backups and
/// `VACUUM` reports see.
#[derive(Debug, Clone, serde::Serialize)]
pub struct TableSize {
    pub table: String,
    pub total_bytes: i64,
    pub heap_bytes: i64,
    pub index_bytes: i64,
}

/// Postgres half of the R0.1 storage report.
#[derive(Debug, Clone, serde::Serialize)]
pub struct PgStorageStats {
    /// `pg_database_size` — the whole database, all schemas' share of
    /// the data directory included.
    pub database_bytes: i64,
    pub tables: Vec<TableSize>,
    pub documents: i64,
    pub chunks: i64,
    /// `sum(documents.size)` — bytes of original source material.
    pub source_bytes: i64,
    /// `sum(octet_length(chunks.text))` — the chunked text actually
    /// embedded/searched; the amplification denominator.
    pub text_bytes: i64,
    pub avg_chunk_tokens: f64,
}

/// `row_to_record` variant for JOINed result sets where document columns
/// start at `off` (get_chunk_with_doc).
fn row_to_record_offset(r: &Row, off: usize) -> Result<DocumentRecord> {
    let meta: serde_json::Value = r.get(off + 9);
    Ok(DocumentRecord {
        id: col::<String, _>(r, off)?.parse().unwrap_or_default(),
        source_id: SourceId::from(col::<String, _>(r, off + 1)?),
        path: col(r, off + 2)?,
        hash: col(r, off + 3)?,
        doc_type: doc_type_parse(&col::<String, _>(r, off + 4)?),
        size: col::<i64, _>(r, off + 5)? as u64,
        modified: col::<Option<i64>, _>(r, off + 6)?.map(unix_to_dt),
        indexed_at: unix_to_dt(col::<i64, _>(r, off + 7)?),
        chunk_count: col::<i32, _>(r, off + 8)? as u32,
        metadata: meta_from_jsonb(&meta),
    })
}
