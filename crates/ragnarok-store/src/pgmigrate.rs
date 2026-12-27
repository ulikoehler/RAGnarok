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
/// `pub(crate)` so in-crate tests can replay history up to a chosen
/// version (upgrade-path regression tests).
pub(crate) const MIGRATIONS: &[(i32, &str)] = &[
    (1, include_str!("../migrations/0001_initial.sql")),
    (2, include_str!("../migrations/0002_bm25_stats.sql")),
    (3, include_str!("../migrations/0003_chunk_colbert_rows.sql")),
    (4, include_str!("../migrations/0004_dedup_registry.sql")),
    (
        5,
        include_str!("../migrations/0005_dedup_reindex_queue.sql"),
    ),
    (6, include_str!("../migrations/0006_chunk_lex_text.sql")),
    (
        7,
        include_str!("../migrations/0007_dedup_lex_stale_stamp.sql"),
    ),
    (8, include_str!("../migrations/0008_lex_text_dedup.sql")),
    (
        9,
        include_str!("../migrations/0009_dedup_claim_confirm.sql"),
    ),
];

/// Newest migration this binary knows — bump together with MIGRATIONS.
/// Public so the S8 backup manifest can refuse newer-than-binary dumps.
pub const NEWEST_VERSION: i32 = 9;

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
    let result = apply_pending(client).await;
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

#[cfg(test)]
mod tests {
    use super::*;

    /// Apply migrations `(from, to]` exactly like `apply_pending`, but
    /// bounded — builds historic schema shapes for upgrade tests.
    async fn apply_range(client: &mut Client, from: i32, to: i32) -> Result<()> {
        for (version, sql) in MIGRATIONS.iter().filter(|(v, _)| *v > from && *v <= to) {
            let tx = client.build_transaction().start().await.map_err(pg_err)?;
            tx.batch_execute(sql).await.map_err(pg_err)?;
            tx.execute(
                "INSERT INTO _schema_migrations(version) VALUES ($1)",
                &[version],
            )
            .await
            .map_err(pg_err)?;
            tx.commit().await.map_err(pg_err)?;
        }
        Ok(())
    }

    async fn insert_doc(
        client: &Client,
        id: &str,
        path: &str,
        doc_type: &str,
        lex_text: Option<&str>,
    ) {
        client
            .execute(
                "INSERT INTO documents(id, source_id, path, hash, doc_type,
                    size, indexed_at, chunk_count, metadata)
                 VALUES($1,'s1',$2,'h',$3,100,0,1,'{}'::jsonb)",
                &[&id, &path, &doc_type],
            )
            .await
            .unwrap();
        let cols = if lex_text.is_some() {
            "INSERT INTO chunks(id, document_id, chunk_index, page, text,
                token_count, lex_text) VALUES($1,$2,0,0,'t',1,$3)"
        } else {
            "INSERT INTO chunks(id, document_id, chunk_index, page, text,
                token_count) VALUES($1,$2,0,0,'t',1)"
        };
        match lex_text {
            Some(lex) => client
                .execute(cols, &[&format!("c-{id}"), &id, &lex])
                .await
                .unwrap(),
            None => client
                .execute(cols, &[&format!("c-{id}"), &id])
                .await
                .unwrap(),
        };
    }

    /// #62 upgrade path: migration v7 stamps `lex_input_v="0"` on
    /// exactly the documents that (a) skipped dedup content
    /// (`dedup_refs` carriers) and (b) predate `lex_text` (any chunk
    /// still NULL). Non-carriers and already-migrated v6+ docs are
    /// untouched.
    #[tokio::test]
    async fn v7_stamps_only_pre_v6_dedup_carriers() {
        let db = ragnarok_testsupport::postgres()
            .await
            .database("migv7")
            .await
            .unwrap();
        let mut client = db.connect().await.unwrap();
        apply_range(&mut client, 0, 6).await.unwrap();

        // pre-v6 carrier: refs row + chunks without lex_text
        insert_doc(&client, "doc-old", "/old.eml", "email", None).await;
        // v6+ carrier: refs row + lex_text already persisted
        insert_doc(&client, "doc-new", "/new.eml", "email", Some("masked")).await;
        // email that never deduped anything
        insert_doc(&client, "doc-plain", "/plain.eml", "email", None).await;
        // non-email doc that never deduped
        insert_doc(&client, "doc-txt", "/a.txt", "text", None).await;
        client
            .execute(
                "INSERT INTO dedup_paragraphs(hash, scheme, owner_doc_id,
                    first_seen_at) VALUES('h','dedup_v1','o',0)",
                &[],
            )
            .await
            .unwrap();
        for id in ["doc-old", "doc-new"] {
            client
                .execute(
                    "INSERT INTO dedup_refs(doc_id, para_hash) VALUES($1,'h')",
                    &[&id],
                )
                .await
                .unwrap();
        }

        apply_range(&mut client, 6, NEWEST_VERSION).await.unwrap();

        for (id, want) in [
            ("doc-old", Some("0")),
            ("doc-new", None),
            ("doc-plain", None),
            ("doc-txt", None),
        ] {
            let got: Option<String> = client
                .query_one(
                    "SELECT metadata->>'lex_input_v' FROM documents WHERE id=$1",
                    &[&id],
                )
                .await
                .unwrap()
                .get(0);
            assert_eq!(got.as_deref(), want, "doc {id}");
        }
        // the still-open client connection would block DROP DATABASE
        // on the spawned backend (no FORCE) — release it first
        drop(client);
        db.close().await.unwrap();
    }

    /// #72: migration v8 rewrites duplicated `lex_text = text` rows to
    /// NULL (reads COALESCE) while preserving genuinely masked input
    /// and the fully-deduped empty-string marker.
    #[tokio::test]
    async fn v8_nulls_duplicated_lex_text() {
        let db = ragnarok_testsupport::postgres()
            .await
            .database("migv8")
            .await
            .unwrap();
        let mut client = db.connect().await.unwrap();
        apply_range(&mut client, 0, 7).await.unwrap();

        insert_doc(&client, "doc-dup", "/dup.txt", "text", Some("t")).await;
        insert_doc(&client, "doc-masked", "/m.eml", "email", Some("masked   ")).await;
        insert_doc(&client, "doc-full", "/f.eml", "email", Some("")).await;
        insert_doc(&client, "doc-null", "/n.txt", "text", None).await;

        apply_range(&mut client, 7, NEWEST_VERSION).await.unwrap();

        for (id, want) in [
            ("doc-dup", None),
            ("doc-masked", Some("masked   ")),
            ("doc-full", Some("")),
            ("doc-null", None),
        ] {
            let got: Option<String> = client
                .query_one(
                    "SELECT c.lex_text FROM chunks c JOIN documents d
                        ON d.id = c.document_id WHERE d.id=$1",
                    &[&id],
                )
                .await
                .unwrap()
                .get(0);
            assert_eq!(got.as_deref(), want, "doc {id}");
        }
        // the still-open client connection would block DROP DATABASE
        drop(client);
        db.close().await.unwrap();
    }

    /// #71: migration v9 backfills `owner_doc_hash` from live owner
    /// documents (pre-v9 rows belong to committed ingests); rows with
    /// missing owners stay NULL for the orphan scan.
    #[tokio::test]
    async fn v9_backfills_owner_doc_hash_for_live_owners() {
        let db = ragnarok_testsupport::postgres()
            .await
            .database("migv9")
            .await
            .unwrap();
        let mut client = db.connect().await.unwrap();
        apply_range(&mut client, 0, 8).await.unwrap();

        insert_doc(&client, "doc-live", "/live.eml", "email", None).await;
        // documents.hash is 'h' in the fixture insert
        for (hash, owner) in [("h-live", "doc-live"), ("h-dead", "doc-gone")] {
            client
                .execute(
                    "INSERT INTO dedup_paragraphs(hash, scheme, owner_doc_id,
                        first_seen_at) VALUES($1,'dedup_v1',$2,0)",
                    &[&hash, &owner],
                )
                .await
                .unwrap();
        }
        apply_range(&mut client, 8, NEWEST_VERSION).await.unwrap();

        for (hash, want) in [("h-live", Some("h")), ("h-dead", None)] {
            let got: Option<String> = client
                .query_one(
                    "SELECT owner_doc_hash FROM dedup_paragraphs WHERE hash=$1",
                    &[&hash],
                )
                .await
                .unwrap()
                .get(0);
            assert_eq!(got.as_deref(), want, "hash {hash}");
        }
        drop(client);
        db.close().await.unwrap();
    }
}
