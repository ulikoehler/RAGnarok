-- #62 follow-up (second-pass audit): pre-v6 dedup carriers cannot
-- reconstruct their masked lexical input.
--
-- Schema v6 added `chunks.lex_text`, but it cannot be backfilled: the
-- dedup-masked embed input only exists at index time. Documents that
-- actually skipped dedup content — carriers with `dedup_refs` rows —
-- and whose chunks all predate v6 (`lex_text IS NULL`) would
-- otherwise keep feeding display `text` (quoted paragraphs included)
-- into BM25 stats and refresh forever, reintroducing exactly the
-- defect #62 removed.
--
-- Those documents get a `lex_input_v = "0"` metadata stamp; the
-- staleness classifier flags them so `only_stale` reindex regenerates
-- `lex_text` through the normal pipeline. `upsert_document` replaces
-- `metadata` wholesale, so the stamp clears itself on reindex.
--
-- Deliberately NOT stamped:
-- * documents without `dedup_refs` — nothing was ever masked, so
--   `COALESCE(lex_text, text)` already yields the correct input;
-- * documents written at schema v6+ — every chunk carries `lex_text`.

UPDATE documents d
SET metadata = d.metadata || '{"lex_input_v":"0"}'::jsonb
WHERE EXISTS (
    SELECT 1 FROM dedup_refs r WHERE r.doc_id = d.id
)
AND EXISTS (
    SELECT 1 FROM chunks c
    WHERE c.document_id = d.id AND c.lex_text IS NULL
);
