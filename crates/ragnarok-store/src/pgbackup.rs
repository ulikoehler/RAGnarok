//! Application-side portable PostgreSQL dump/restore (epic S8).
//!
//! Format: a single gzip-compressed JSONL file (`*.pgdump.gz`):
//!
//! ```text
//! {"_meta":{"format":1,"backend":"postgres","created_at":...,"schema_version":N,"tables":{...}}}
//! {"_table":"documents","columns":["id",...]}
//! {"id":"...","source_id":"...",...}        <- one to_jsonb(row) per line
//! {"_table":"chunks","columns":[...]}
//! {...}
//! ```
//!
//! Rows are produced by `to_jsonb(t)::text`, so every column type
//! (BYTEA → `"\x…"` hex string, JSONB → nested JSON, DOUBLE PRECISION,
//! BOOLEAN, BIGINT, TEXT) round-trips natively. Restore feeds batches of
//! row objects to `jsonb_populate_recordset(NULL::t, $1::jsonb)` inside
//! `INSERT INTO t [OVERRIDING SYSTEM VALUE] SELECT …`, letting Postgres
//! itself perform every type conversion — no per-type Rust codec exists
//! to drift from the schema.
//!
//! Consistency: the whole dump runs inside ONE
//! `REPEATABLE READ, READ ONLY` transaction, so every table reflects the
//! same instant even under continuous writes (long dumps can bloat WAL —
//! prefer low-traffic windows). Restore runs in ONE transaction:
//! `TRUNCATE … RESTART IDENTITY` over every user table, then FK-ordered
//! inserts, then identity-sequence resets. `_schema_migrations` is
//! excluded both ways — migration state belongs to the migration runner.
//!
//! Vectors are intentionally not part of this dump: the qdrant
//! collection is derived state, rebuilt by reindex.

use crate::pg::Pg;
use crate::pgmigrate::NEWEST_VERSION;
use deadpool_postgres::Object;
use ragnarok_core::{Error, Result};
use std::collections::{HashMap, HashSet};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};

/// Backup format version — bump on incompatible layout changes.
pub const FORMAT_VERSION: u32 = 1;

/// Rows per `jsonb_populate_recordset` INSERT during restore.
const RESTORE_BATCH: usize = 500;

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

fn io_err(ctx: &str) -> impl Fn(std::io::Error) -> Error + '_ {
    move |e| Error::Metadata(format!("backup {ctx}: {e}"))
}

/// Quote a SQL identifier (table/column names come from the catalog but
/// are quoted defensively anyway).
fn qi(ident: &str) -> String {
    format!("\"{}\"", ident.replace('"', "\"\""))
}

/// User tables in `public`, alphabetical, minus migration bookkeeping.
async fn user_tables(client: &Object) -> Result<Vec<String>> {
    let rows = client
        .query(
            "SELECT tablename FROM pg_tables \
             WHERE schemaname = 'public' AND tablename <> '_schema_migrations' \
             ORDER BY tablename",
            &[],
        )
        .await
        .map_err(pg_err)?;
    Ok(rows.iter().map(|r| r.get::<usize, String>(0)).collect())
}

/// Column names of `table` in ordinal order (for the dump header).
async fn table_columns(client: &Object, table: &str) -> Result<Vec<String>> {
    let rows = client
        .query(
            "SELECT column_name FROM information_schema.columns \
             WHERE table_schema = 'public' AND table_name = $1 \
             ORDER BY ordinal_position",
            &[&table],
        )
        .await
        .map_err(pg_err)?;
    Ok(rows.iter().map(|r| r.get::<usize, String>(0)).collect())
}

/// `(table, column)` pairs declared `GENERATED … AS IDENTITY`.
async fn identity_columns(client: &Object) -> Result<Vec<(String, String)>> {
    let rows = client
        .query(
            "SELECT table_name, column_name FROM information_schema.columns \
             WHERE table_schema = 'public' AND is_identity = 'YES' \
             ORDER BY table_name, ordinal_position",
            &[],
        )
        .await
        .map_err(pg_err)?;
    Ok(rows
        .iter()
        .map(|r| (r.get::<usize, String>(0), r.get::<usize, String>(1)))
        .collect())
}

/// FK edges `child -> parent` from `pg_constraint`, normalized to bare
/// table names. Drives the parents-first insert order on restore.
async fn fk_edges(client: &Object) -> Result<Vec<(String, String)>> {
    let rows = client
        .query(
            "SELECT conrelid::regclass::text, confrelid::regclass::text \
             FROM pg_constraint \
             WHERE contype = 'f' AND connamespace = 'public'::regnamespace",
            &[],
        )
        .await
        .map_err(pg_err)?;
    let norm = |s: &str| s.strip_prefix("public.").unwrap_or(s).to_string();
    Ok(rows
        .iter()
        .map(|r| {
            (
                norm(&r.get::<usize, String>(0)),
                norm(&r.get::<usize, String>(1)),
            )
        })
        .collect())
}

/// Parents-first topological order over `tables` (Kahn's algorithm).
/// Tables without FK relations keep alphabetical order; cycles (none in
/// our schema) fall back to alphabetical tail order rather than erroring.
fn topo_order(tables: &[String], edges: &[(String, String)]) -> Vec<String> {
    let set: HashSet<&str> = tables.iter().map(String::as_str).collect();
    // parent -> children adjacency; child -> remaining parent count
    let mut children: HashMap<&str, Vec<&str>> = HashMap::new();
    let mut indegree: HashMap<&str, usize> = HashMap::new();
    for t in tables {
        indegree.insert(t.as_str(), 0);
    }
    for (child, parent) in edges {
        if !set.contains(child.as_str()) || !set.contains(parent.as_str()) {
            continue;
        }
        children
            .entry(parent.as_str())
            .or_default()
            .push(child.as_str());
        *indegree.entry(child.as_str()).or_insert(0) += 1;
    }
    // seed with zero-indegree tables in alphabetical order for determinism
    let mut ready: Vec<&str> = indegree
        .iter()
        .filter(|(_, &d)| d == 0)
        .map(|(&t, _)| t)
        .collect();
    ready.sort_unstable();
    let mut out = Vec::with_capacity(tables.len());
    while let Some(t) = ready.first().copied() {
        ready.remove(0);
        out.push(t.to_string());
        if let Some(kids) = children.get(t) {
            for &k in kids {
                let d = indegree.get_mut(k).unwrap();
                *d -= 1;
                if *d == 0 {
                    // insert keeping `ready` sorted
                    let pos = ready.partition_point(|&x| x < k);
                    ready.insert(pos, k);
                }
            }
        }
    }
    // cycle fallback: append anything not emitted, alphabetically
    for t in tables {
        if !out.iter().any(|o| o == t) {
            out.push(t.clone());
        }
    }
    out
}

/// Highest applied migration version (0 when `_schema_migrations` is
/// absent/empty).
async fn schema_version(client: &Object) -> Result<i32> {
    let exists: bool = client
        .query_one("SELECT to_regclass('_schema_migrations') IS NOT NULL", &[])
        .await
        .map_err(pg_err)?
        .get(0);
    if !exists {
        return Ok(0);
    }
    let v: Option<i32> = client
        .query_one("SELECT MAX(version) FROM _schema_migrations", &[])
        .await
        .map_err(pg_err)?
        .get(0);
    Ok(v.unwrap_or(0))
}

/// Dump the whole metadata database to `dest` (gzip JSONL, see module
/// docs). Runs inside one repeatable-read transaction; `dest` is
/// written via `<name>.part` + atomic rename so a failed dump never
/// leaves a half-file under the final name.
pub async fn dump(pg: &Pg, dest: &Path) -> Result<()> {
    if let Some(p) = dest.parent() {
        std::fs::create_dir_all(p).map_err(io_err("create backups dir"))?;
    }
    let tmp: PathBuf = dest.with_extension("part");
    let result = dump_inner(pg, &tmp).await;
    match result {
        Ok(()) => {
            std::fs::rename(&tmp, dest).map_err(io_err("rename backup into place"))?;
            Ok(())
        }
        Err(e) => {
            let _ = std::fs::remove_file(&tmp);
            Err(e)
        }
    }
}

async fn dump_inner(pg: &Pg, tmp: &Path) -> Result<()> {
    let mut client = pg.conn().await?;
    client
        .batch_execute("START TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY")
        .await
        .map_err(pg_err)?;
    let res = dump_tx(&mut client, tmp).await;
    match res {
        Ok(()) => {
            client.batch_execute("COMMIT").await.map_err(pg_err)?;
            Ok(())
        }
        Err(e) => {
            let _ = client.batch_execute("ROLLBACK").await;
            Err(e)
        }
    }
}

async fn dump_tx(client: &mut Object, tmp: &Path) -> Result<()> {
    let tables = user_tables(client).await?;
    let order = topo_order(&tables, &fk_edges(client).await?);
    let version = schema_version(client).await?;

    // per-table row counts up front so the manifest (first line) is complete
    let mut counts: HashMap<String, u64> = HashMap::new();
    for t in &tables {
        let n: i64 = client
            .query_one(&format!("SELECT count(*) FROM {}", qi(t)), &[])
            .await
            .map_err(pg_err)?
            .get(0);
        counts.insert(t.clone(), n as u64);
    }

    let file = std::fs::File::create(tmp).map_err(io_err("create backup file"))?;
    let mut w = std::io::BufWriter::new(flate2::write::GzEncoder::new(
        file,
        flate2::Compression::default(),
    ));
    let meta = serde_json::json!({
        "_meta": {
            "format": FORMAT_VERSION,
            "backend": "postgres",
            "created_at": chrono::Utc::now().to_rfc3339(),
            "app_version": env!("CARGO_PKG_VERSION"),
            "schema_version": version,
            "tables": counts,
        }
    });
    writeln!(w, "{meta}").map_err(io_err("write backup header"))?;

    for t in &order {
        let cols = table_columns(client, t).await?;
        let header = serde_json::json!({"_table": t, "columns": cols});
        writeln!(w, "{header}").map_err(io_err("write table header"))?;

        // stream rows through a cursor — never materialize a whole table
        client
            .batch_execute(&format!(
                "DECLARE dump_cur NO SCROLL CURSOR FOR \
                 SELECT to_jsonb(t)::text AS j FROM {} t",
                qi(t)
            ))
            .await
            .map_err(pg_err)?;
        loop {
            let rows = client
                .query("FETCH FORWARD 500 FROM dump_cur", &[])
                .await
                .map_err(pg_err)?;
            if rows.is_empty() {
                break;
            }
            for r in &rows {
                let j: String = r.get(0usize);
                writeln!(w, "{j}").map_err(io_err("write backup row"))?;
            }
        }
        client
            .batch_execute("CLOSE dump_cur")
            .await
            .map_err(pg_err)?;
    }
    w.flush().map_err(io_err("flush backup"))?;
    // finish the gzip stream, then unwrap the encoders
    let enc = w
        .into_inner()
        .map_err(|e| e.into_error())
        .map_err(io_err("gzip finish"))?;
    let mut enc = enc.finish().map_err(io_err("gzip finish"))?;
    enc.flush().map_err(io_err("flush backup"))?;
    Ok(())
}

/// What a completed restore reports back to the caller/CLI.
#[derive(Debug)]
pub struct RestoreReport {
    /// `(table, rows)` actually inserted, in insert order.
    pub tables: Vec<(String, u64)>,
    /// Live tables the backup did not contain — left empty after the wipe.
    pub missing_tables: Vec<String>,
    /// Backup's recorded schema version.
    pub schema_version: i32,
}

/// First line of a `.pgdump.gz` must be our `_meta` object.
struct Manifest {
    schema_version: i32,
    /// table -> recorded row count (verification target)
    counts: HashMap<String, u64>,
}

/// Read and validate the manifest line; returns it plus the decoder
/// positioned at line 2.
fn read_manifest(path: &Path) -> Result<(Manifest, impl BufRead)> {
    let file = std::fs::File::open(path).map_err(io_err("open backup file"))?;
    let dec = flate2::read::GzDecoder::new(BufReader::new(file));
    let mut reader = BufReader::new(dec);
    let mut first = String::new();
    reader
        .read_line(&mut first)
        .map_err(io_err("read backup header"))?;
    if first.is_empty() {
        return Err(Error::InvalidInput("empty backup file".into()));
    }
    let v: serde_json::Value = serde_json::from_str(first.trim())
        .map_err(|e| Error::InvalidInput(format!("bad backup header: {e}")))?;
    let meta = v.get("_meta").ok_or_else(|| {
        Error::InvalidInput("not a ragnarok postgres backup (no _meta line)".into())
    })?;
    if meta.get("format").and_then(|f| f.as_u64()) != Some(FORMAT_VERSION as u64) {
        return Err(Error::InvalidInput(format!(
            "unsupported backup format version {:?}",
            meta.get("format")
        )));
    }
    if meta.get("backend").and_then(|b| b.as_str()) != Some("postgres") {
        return Err(Error::InvalidInput("backup backend is not postgres".into()));
    }
    let schema_version = meta
        .get("schema_version")
        .and_then(|v| v.as_i64())
        .unwrap_or(0) as i32;
    if schema_version > NEWEST_VERSION {
        return Err(Error::InvalidInput(format!(
            "backup was written by a newer schema (version {schema_version}) \
             than this binary supports ({NEWEST_VERSION}) — upgrade first"
        )));
    }
    let mut counts = HashMap::new();
    if let Some(t) = meta.get("tables").and_then(|t| t.as_object()) {
        for (k, v) in t {
            counts.insert(k.clone(), v.as_u64().unwrap_or(0));
        }
    }
    Ok((
        Manifest {
            schema_version,
            counts,
        },
        reader,
    ))
}

/// Restore a `.pgdump.gz` produced by [`dump`] into the database behind
/// `pg`. Destructive: every user table is wiped first. Callers must
/// confirm with the operator (CLI `--yes` / prompt) before invoking.
pub async fn restore(pg: &Pg, src: &Path) -> Result<RestoreReport> {
    let (manifest, mut lines) = read_manifest(src)?;

    let mut client = pg.conn().await?;
    client.batch_execute("BEGIN").await.map_err(pg_err)?;
    let res = restore_tx(&mut client, &manifest, &mut lines).await;
    match res {
        Ok(rep) => {
            client.batch_execute("COMMIT").await.map_err(pg_err)?;
            Ok(rep)
        }
        Err(e) => {
            let _ = client.batch_execute("ROLLBACK").await;
            Err(e)
        }
    }
}

async fn restore_tx(
    client: &mut Object,
    manifest: &Manifest,
    lines: &mut impl BufRead,
) -> Result<RestoreReport> {
    let live_tables = user_tables(client).await?;
    let live_set: HashSet<&str> = live_tables.iter().map(String::as_str).collect();

    // stream the file once: table headers switch the insert target,
    // row objects accumulate into batches. Rows are flushed at every
    // `_table` boundary and at EOF.
    let mut current: Option<String> = None;
    let mut rows: Vec<serde_json::Value> = Vec::new();
    let mut inserted: HashMap<String, u64> = HashMap::new();
    let mut seen_tables: HashSet<String> = HashSet::new();
    let identity: HashSet<(String, String)> = identity_columns(client).await?.into_iter().collect();

    // wipe first — inside the same transaction, so a failed restore
    // leaves the old data untouched
    if !live_tables.is_empty() {
        let truncate_list = live_tables
            .iter()
            .map(|t| qi(t))
            .collect::<Vec<_>>()
            .join(", ");
        client
            .batch_execute(&format!("TRUNCATE {truncate_list} RESTART IDENTITY"))
            .await
            .map_err(pg_err)?;
    }

    let mut line = String::new();
    loop {
        line.clear();
        let n = lines
            .read_line(&mut line)
            .map_err(io_err("read backup row"))?;
        if n == 0 {
            break;
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let v: serde_json::Value = serde_json::from_str(trimmed)
            .map_err(|e| Error::InvalidInput(format!("corrupt backup line: {e}")))?;
        if let Some(t) = v.get("_table").and_then(|t| t.as_str()) {
            // flush pending rows of the previous table
            if let Some(prev) = current.take() {
                if !rows.is_empty() {
                    let cnt = rows.len() as u64;
                    insert_batch(client, &prev, &identity, &mut rows).await?;
                    *inserted.entry(prev).or_insert(0) += cnt;
                }
            }
            let t = t.to_string();
            if !live_set.contains(t.as_str()) {
                return Err(Error::InvalidInput(format!(
                    "backup contains unknown table {t:?} — schema mismatch?"
                )));
            }
            current = Some(t.clone());
            seen_tables.insert(t);
            continue;
        }
        if v.get("_meta").is_some() {
            continue; // stray header (only first line carries it)
        }
        let Some(_) = &current else {
            return Err(Error::InvalidInput(
                "backup row before any _table header".into(),
            ));
        };
        rows.push(v);
        if rows.len() >= RESTORE_BATCH {
            let t = current.clone().unwrap();
            let cnt = rows.len() as u64;
            insert_batch(client, &t, &identity, &mut rows).await?;
            *inserted.entry(t).or_insert(0) += cnt;
        }
    }
    if let Some(prev) = current.take() {
        if !rows.is_empty() {
            let cnt = rows.len() as u64;
            insert_batch(client, &prev, &identity, &mut rows).await?;
            *inserted.entry(prev).or_insert(0) += cnt;
        }
    }

    // identity sequences: TRUNCATE RESTART IDENTITY reset them to 1 —
    // explicit ids were inserted, so push each sequence past MAX(id)
    for (t, c) in &identity {
        if !seen_tables.contains(t) {
            continue;
        }
        client
            .execute(
                &format!(
                    "SELECT setval(pg_get_serial_sequence($1, $2)::regclass, \
                     COALESCE(m.v, 1), m.v IS NOT NULL) \
                     FROM (SELECT MAX({}) AS v FROM {}) m",
                    qi(c),
                    qi(t)
                ),
                &[&format!("public.{t}"), &c],
            )
            .await
            .map_err(pg_err)?;
    }

    // verify restored counts against the manifest
    let mut report = RestoreReport {
        tables: Vec::new(),
        missing_tables: Vec::new(),
        schema_version: manifest.schema_version,
    };
    for (t, expected) in &manifest.counts {
        let actual: i64 = client
            .query_one(&format!("SELECT count(*) FROM {}", qi(t)), &[])
            .await
            .map_err(pg_err)?
            .get(0);
        if actual as u64 != *expected {
            return Err(Error::Internal(format!(
                "restore verification failed for {t}: manifest {expected} rows, \
                 restored {actual}"
            )));
        }
        report.tables.push((t.clone(), actual as u64));
    }
    for t in &live_tables {
        if !seen_tables.contains(t) {
            report.missing_tables.push(t.clone());
        }
    }
    // tables present in file but not in manifest counts (defensive)
    for (t, n) in &inserted {
        if !manifest.counts.contains_key(t) {
            report.tables.push((t.clone(), *n));
        }
    }
    Ok(report)
}

/// Insert one batch of row objects for `table` via
/// `jsonb_populate_recordset` — Postgres performs every type conversion.
/// Empties `rows`.
async fn insert_batch(
    client: &mut Object,
    table: &str,
    identity: &HashSet<(String, String)>,
    rows: &mut Vec<serde_json::Value>,
) -> Result<()> {
    if rows.is_empty() {
        return Ok(());
    }
    let has_identity = identity.iter().any(|(t, _)| t == table);
    let arr = serde_json::Value::Array(std::mem::take(rows));
    let sql = format!(
        "INSERT INTO {} {}SELECT * FROM jsonb_populate_recordset(NULL::{}, $1::jsonb)",
        qi(table),
        if has_identity {
            "OVERRIDING SYSTEM VALUE "
        } else {
            ""
        },
        qi(table)
    );
    client.execute(&sql, &[&arr]).await.map_err(pg_err)?;
    Ok(())
}
