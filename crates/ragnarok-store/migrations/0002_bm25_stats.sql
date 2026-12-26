-- R1.2: corpus statistics for application-side BM25 sparse vectors
-- (ADR-1 flavor F1). `bm25_terms.df` = number of chunks containing the
-- term (a chunk is the BM25 "document"); `bm25_corpus` is a
-- single-row aggregate of chunk count and total token count, giving
-- N and avgdl for idf / length normalization. Both are maintained
-- transactionally inside pgmeta's chunk-mutation paths
-- (replace_chunks/delete_document) so stats can never drift from the
-- live `chunks` table. IDF snapshots are point-in-time by design —
-- R1.7 owns user-facing refresh.

CREATE TABLE bm25_terms (
    term TEXT PRIMARY KEY,
    df BIGINT NOT NULL CHECK (df >= 0)
);

CREATE TABLE bm25_corpus (
    singleton BOOLEAN PRIMARY KEY DEFAULT TRUE CHECK (singleton),
    chunks BIGINT NOT NULL CHECK (chunks >= 0),
    tokens BIGINT NOT NULL CHECK (tokens >= 0)
);
INSERT INTO bm25_corpus(singleton, chunks, tokens) VALUES (TRUE, 0, 0);
