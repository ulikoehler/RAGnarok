-- R1.7/R3 (#62): persist each chunk's LEXICAL representation alongside
-- its display text.
--
-- `chunks.text` keeps the full display text (including deduped email
-- quotes) for UI/streaming. BM25 sparse vectors, corpus df/avgdl stats
-- and the R1.7 refresh all operate on the masked embedding input
-- (`Chunk::embed_source`) — `lex_text` stores exactly that: masked
-- text for partially-deduped chunks, empty string for fully-deduped
-- chunks (which carry no vector point), and plain text otherwise.
--
-- NULL marks rows written before this migration: readers fall back to
-- `text` (their stats were built from `text` too, so decrements stay
-- balanced). A reindex rewrites them with the masked representation.

ALTER TABLE chunks ADD COLUMN lex_text TEXT;
