-- R3.3 cross-document email quote dedup registry (issue #30 —
-- ticket-authoritative schema).
--
-- dedup_paragraphs: one row per normalized-paragraph hash that at
-- least one indexed email document embeds. `owner_doc_id` is the
-- document that claimed the hash first (INSERT ... ON CONFLICT DO
-- NOTHING — first writer wins; order affects ownership, never
-- completeness). `first_seen_at` is unix seconds.
--
-- dedup_refs: documents that SKIPPED a hash because it was already
-- registered — the paragraph→documents occurrence table R3.4's
-- owner-deletion healing walks to find carrier documents.
--
-- Deliberate deviation from the ticket's literal DDL: `para_hash`
-- carries NO foreign key to dedup_paragraphs. A plain REFERENCES
-- would force either ON DELETE CASCADE (destroying the carrier map
-- healing needs) or block owner-row release on document deletion.
-- Dangling refs are safe: R3.4 resolves carriers by para_hash
-- regardless of whether the owner row still exists.
--
-- The safety invariant: only exact-duplicate normalized paragraphs
-- are ever skipped; unregistered/orphaned content is always indexed.

CREATE TABLE dedup_paragraphs (
    hash           TEXT PRIMARY KEY,
    scheme         TEXT NOT NULL,
    owner_doc_id   TEXT NOT NULL,
    first_seen_at  BIGINT NOT NULL
);

CREATE INDEX idx_dedup_paragraphs_owner ON dedup_paragraphs (owner_doc_id);

CREATE TABLE dedup_refs (
    doc_id     TEXT NOT NULL,
    para_hash  TEXT NOT NULL,
    PRIMARY KEY (doc_id, para_hash)
);

CREATE INDEX idx_dedup_refs_hash ON dedup_refs (para_hash);
