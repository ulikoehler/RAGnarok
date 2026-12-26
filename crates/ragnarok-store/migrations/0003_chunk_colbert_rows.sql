-- R2.6: per-chunk multivec (ColBERT) row counts for the storage
-- diagnostics surface (`ragnarok storage-report`, multivec section).
--
-- colbert_rows: number of token rows stored in the qdrant `colbert`
-- multivector for this chunk — the adaptive-budget outcome
-- (tokenselect::row_budget_for). NULL means "no multivec rows": either
-- the chunk predates R2.6, multivec is disabled, or the document's type
-- is disabled in [multivec.doc_types]. Written by
-- pgmeta::replace_chunks_colbert inside the same transaction as the
-- chunk rows; stats queries treat NULL as "no rows".

ALTER TABLE chunks ADD COLUMN colbert_rows INTEGER
    CHECK (colbert_rows IS NULL OR colbert_rows >= 0);
