-- R3.4 (issue #31) owner-deletion healing: reindex-propagation queue.
--
-- When delete_document drops a dedup_paragraphs owner, each orphaned
-- hash gets ONE live carrier document enqueued here (deterministic
-- pick — lowest doc id). A background task drains the queue by
-- re-ingesting carriers through the normal pipeline; the carrier's
-- re-ingestion hits the orphan rule in claim_dedup (dead owners are
-- stolen) and re-embeds the content, re-assigning ownership.
--
-- doc_id is the CARRIER document id (a documents.id), not a hash —
-- one carrier re-ingest heals every hash it skipped. Rows survive
-- crashes: drain acks only after successful re-ingest, so a restart
-- simply resumes. The maintenance pass (dedup_heal) drops rows whose
-- carrier document no longer exists.

CREATE TABLE dedup_reindex_queue (
    doc_id       TEXT PRIMARY KEY,
    enqueued_at  BIGINT NOT NULL
);
