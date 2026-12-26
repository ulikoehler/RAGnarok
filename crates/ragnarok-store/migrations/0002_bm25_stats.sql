-- R1.2: BM25 corpus statistics for the application-side sparse-vector
-- lexical channel (ADR-1, flavor "sparse").
--
-- bm25_terms: document frequency per term — df counts CHUNKS containing
-- the term (a term in 3 chunks contributes df=3). Maintained inside the
-- same transaction as every chunk insert/delete (pgmeta::replace_chunks
-- / delete_document) via INSERT .. ON CONFLICT DO UPDATE with signed
-- deltas — safe under concurrent ingestion writers.
--
-- bm25_corpus: singleton row (id = 1) tracking chunk_count and
-- total_len (sum of BM25-token counts over all chunks) for avgdl.
--
-- These stats feed the point-in-time IDF baked into stored sparse
-- vectors; R1.7's refresh job rewrites vectors when they drift.

CREATE TABLE bm25_terms (
    term TEXT PRIMARY KEY,
    df BIGINT NOT NULL CHECK (df >= 0)
);

CREATE TABLE bm25_corpus (
    id SMALLINT PRIMARY KEY CHECK (id = 1),
    chunk_count BIGINT NOT NULL CHECK (chunk_count >= 0),
    total_len BIGINT NOT NULL CHECK (total_len >= 0)
);

INSERT INTO bm25_corpus (id, chunk_count, total_len) VALUES (1, 0, 0);
