//! Versioned PostgreSQL schema migrations.
//!
//! Migrations are ordered SQL files embedded at compile time from
//! `migrations/NNNN_name.sql`. Each pending migration runs in its own
//! transaction together with its `_schema_migrations` row, so a crash
//! mid-migration leaves the database at the last fully-applied version.
//!
//! Boot safety: a database stamped with a version newer than this
//! binary's newest migration refuses to start — the schema may contain
//! changes this binary doesn't understand.

use ragnarok_core::{Error, Result};
use tokio_postgres::Client;

/// Postgres advisory-lock key serializing concurrent migration runs.
/// Arbitrary but fixed: `0x5241474E41524F4B` = "RAGNAROK" as ASCII.
/// Any daemon holding this lock is the only one allowed to migrate.
const MIGRATION_LOCK_KEY: i64 = 0x5241_474E_4152_4F4B;

/// `(version, sql)` pairs in apply order — the file list is the source
/// of truth; adding a migration means adding a file and a row here.
const MIGRATIONS: &[(i32, &str)] = &[
    (1, include_str!("../migrations/0001_initial.sql")),
    (2, include_str!("../migrations/0002_bm25_stats.sql")),
];

/// Newest migration this binary knows — bump together with MIGRATIONS.
/// Public so the S8 backup manifest can refuse newer-than-binary dumps.
pub const NEWEST_VERSION: i32 = 2;

fn pg_err(e: tokio_postgres::Error) -> Error {
    Error::Metadata(format!("postgres: {e}"))
}

/// Ensure `_schema_migrations` exists and return the highest applied
/// version (0 when the table is absent or empty).
async fn applied_version(client: &Client) -> Result<i32> {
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

/// Apply all pending migrations under a session-level advisory lock.
/// A second daemon blocks on `pg_advisory_lock` until the first
/// finishes, then sees the new version and no-ops. The lock is always
/// released before returning (success or failure) so the pooled
/// connection stays usable.
pub async fn migrate(client: &mut Client) -> Result<()> {
    client
        .execute("SELECT pg_advisory_lock($1)", &[&MIGRATION_LOCK_KEY])
        .await
        .map_err(pg_err)?;
    let result = match apply_pending(client).await {
        Ok(()) => reconcile_bm25_stats(client).await,
        Err(e) => Err(e),
    };
    // Unlock best-effort even on failure; a dropped connection would
    // release the lock anyway, but this connection returns to the pool.
    let _ = client
        .execute("SELECT pg_advisory_unlock($1)", &[&MIGRATION_LOCK_KEY])
        .await;
    result
}

async fn apply_pending(client: &mut Client) -> Result<()> {
    let applied = applied_version(client).await?;
    if applied > NEWEST_VERSION {
        return Err(Error::Config(format!(
            "database schema v{applied} is newer than this binary supports \
             (v{NEWEST_VERSION}) — upgrade ragnarok"
        )));
    }
    for (version, sql) in MIGRATIONS.iter().filter(|(v, _)| *v > applied) {
        let tx = client.build_transaction().start().await.map_err(pg_err)?;
        tx.batch_execute(sql).await.map_err(pg_err)?;
        tx.execute(
            "INSERT INTO _schema_migrations(version) VALUES ($1)",
            &[version],
        )
        .await
        .map_err(pg_err)?;
        tx.commit().await.map_err(pg_err)?;
        tracing::info!(version, "postgres migration applied");
    }
    Ok(())
}

/// Keep `bm25_terms`/`bm25_corpus` consistent with `chunks`.
///
/// Chunk mutations maintain the stats transactionally, so this is a
/// no-op on every boot after the first — EXCEPT a database that had
/// chunks before migration 0002 (stats seeded empty): the recorded
/// chunk count won't match `chunks`, and a full rebuild from the live
/// texts is required, since df cannot be reconstructed in SQL (the
/// tokenizer lives in [`crate::bm25`]). Also self-heals any drift.
async fn reconcile_bm25_stats(client: &mut Client) -> Result<()> {
    let recorded: i64 = client
        .query_one("SELECT chunks FROM bm25_corpus WHERE singleton", &[])
        .await
        .map_err(pg_err)?
        .get(0);
    let actual: i64 = client
        .query_one("SELECT count(*) FROM chunks", &[])
        .await
        .map_err(pg_err)?
        .get(0);
    if recorded == actual {
        return Ok(());
    }
    tracing::warn!(
        recorded,
        actual,
        "bm25 stats out of sync with chunks — rebuilding"
    );
    let rows = client
        .query("SELECT text FROM chunks", &[])
        .await
        .map_err(pg_err)?;
    let mut df: std::collections::HashMap<String, i64> = std::collections::HashMap::new();
    let mut tokens: i64 = 0;
    for r in &rows {
        let text: String = r.get(0);
        let toks = crate::bm25::tokenize(&text);
        tokens += toks.len() as i64;
        for t in toks.into_iter().collect::<std::collections::HashSet<_>>() {
            *df.entry(t).or_default() += 1;
        }
    }
    let tx = client.build_transaction().start().await.map_err(pg_err)?;
    tx.execute("DELETE FROM bm25_terms", &[]).await.map_err(pg_err)?;
    tx.execute("DELETE FROM bm25_corpus", &[]).await.map_err(pg_err)?;
    tx.execute(
        "INSERT INTO bm25_corpus(singleton, chunks, tokens) VALUES (TRUE, $1, $2)",
        &[&actual, &tokens],
    )
    .await
    .map_err(pg_err)?;
    let terms: Vec<String> = df.keys().cloned().collect();
    let dfs: Vec<i64> = df.values().copied().collect();
    tx.execute(
        "INSERT INTO bm25_terms(term, df) SELECT * FROM UNNEST($1::text[], $2::bigint[])",
        &[&terms, &dfs],
    )
    .await
    .map_err(pg_err)?;
    tx.commit().await.map_err(pg_err)?;
    tracing::info!(chunks = actual, terms = df.len(), "bm25 stats rebuilt");
    Ok(())
}
