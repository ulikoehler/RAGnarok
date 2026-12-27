-- #71: dedup claims commit in their own transaction BEFORE embedding
-- (first-writer-wins race semantics), so an inference failure or
-- crash between claim and chunk-commit left rows claiming content no
-- live indexed document embeds. When the owner document existed (a
-- modified owner's re-ingest), the missing-owner scan could never
-- classify the row — carriers skipped the content forever.
--
-- owner_doc_hash is the confirmation watermark: NULL at claim time,
-- stamped with the owner's indexed content hash in the chunk-commit
-- transaction. A row still NULL past the grace window whose owner
-- document exists is a provably dead claim — the heal scan drops it
-- so dangling refs re-enqueue a live carrier.
--
-- Backfill: pre-v9 rows belong to committed ingests (any pre-v9
-- crash-window rows are exactly the unrecoverable state this fixes —
-- they heal on the next natural re-ingest of the content), so stamp
-- them from the owner's current document row. Rows with missing
-- owners stay NULL and are handled by the orphan scan as before.

ALTER TABLE dedup_paragraphs ADD COLUMN owner_doc_hash TEXT;

UPDATE dedup_paragraphs p
SET owner_doc_hash = d.hash
FROM documents d
WHERE d.id = p.owner_doc_id;
