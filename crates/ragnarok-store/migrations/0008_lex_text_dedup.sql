-- #72: lex_text duplicated display text for every ordinary chunk.
-- The column only needs a value when the lexical input DIFFERS from
-- `text` — the dedup-masked embed input (empty string marks a fully
-- deduped chunk). Every read uses COALESCE(lex_text, text), so NULL
-- for unmasked chunks is byte-for-byte equivalent and halves the
-- postgres chunk-text footprint for non-deduped content.

UPDATE chunks SET lex_text = NULL WHERE lex_text = text;
