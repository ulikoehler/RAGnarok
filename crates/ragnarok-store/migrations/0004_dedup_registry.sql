-- R3.3 cross-document email quote dedup registry.
--
-- dedup_paragraphs: one row per normalized-paragraph hash that at least
-- one indexed email document embeds. `owner_doc_id` is the document
-- that claimed the hash first (INSERT ... ON CONFLICT DO NOTHING —
-- first writer wins; order affects ownership, never completeness).
-- dedup_refs: documents that SKIPPED a hash because it was already
-- registered — the healing map for owner-deletion (R3.4).
--
-- The safety invariant: only exact-duplicate normalized paragraphs are
-- ever skipped; unregistered/orphaned content is always indexed.

CREATE TABLE dedup_paragraphs (
    para_hash      TEXT PRIMARY KEY,
    scheme         TEXT NOT NULL,
    owner_doc_id   TEXT NOT NULL,
    first_seen_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE dedup_refs (
    doc_id    TEXT NOT NULL,
    para_hash TEXT NOT NULL,
    PRIMARY KEY (doc_id, para_hash)
);

CREATE INDEX idx_dedup_refs_hash ON dedup_refs (para_hash);
