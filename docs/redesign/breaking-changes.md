# Breaking changes & deprecation inventory (R4.2, issue #36)

Master inventory of every user-visible surface the redesign series
retires or changes semantics on. This table is the backbone of the R4.5
migration guide — keep it current when a ticket lands a breaking
change. Verified against git history: the series **removed zero config
keys** (field-level diff of `config.rs`/`model.rs` structs vs the
pre-series and v1 snapshots shows additions only).

## v1 → v2 (deployment topology)

Ratified decision (PG0): fresh-install-only, no migration tool — there
are no productive v1 instances to migrate.

| Surface | v1 | v2 | Disposition |
|---|---|---|---|
| Metadata store | embedded SQLite | postgres ≥ 16 (compose) | deployment.md; `[storage.postgres]` required — missing-url boot error now names the compose stack |
| Vector store | embedded qdrant-edge shard | qdrant server ≥ 1.20 (compose) | same |
| `data_dir` contents | self-contained | models/backups only — index lives in pg+qdrant | not portable; reinstall = fresh index |
| Auth | single-user | multi-user + sessions + API keys | additive; old deployments simply gain the login screen |
| UI | embedded SPA | Angular SPA (same surface, rebuilt) | n/a |

A v1 `config.toml` still **parses** (every v1 field survives), but boot
fails without `[storage.postgres]`/`RAGNAROK_PG_URL` — that error is
the migration signal.

## Series-internal changes (v2 development)

| Surface | Change | Ticket | Disposition |
|---|---|---|---|
| Config keys | none removed or renamed — additions only (`[retrieval]`, `[retrieval.bm25]`, `[multivec]`, `[storage.*]`, `[email_dedup]`, …) | all | strict parse keeps working; `KEY_HINTS` in `config.rs` gives targeted errors for known relocation traps (`retrieval.sparse_weight`, `retrieval.lexical_weight`, `retrieval.colbert_weight`) |
| `mode="lexical"` (search request) | semantics redefined: postgres tsvector FTS → BM25 channel | R1.2/R1.5 | name kept for compat; now means "BM25 only, no embedder". Documented in API docs |
| `SearchRequest.sparse_candidates` / `SearchTuning.sparse_candidates` | field removed | R1.5 | request bodies are NOT strict-parsed → silently ignored. Accepted: forward-compat beats strictness for request payloads; noted here so it is not a "silent" change |
| `EmbeddingTriple.sparse`, `lexical_search`, hashing-sparse channel | removed (internal) | R1.5 | no user surface |
| `[retrieval.bm25] flavor` switch on existing index | boot **refuses** (`bm25_flavor_active` lock) | R1.3 | error message instructs reindex; points carry one lexical representation |
| `vector_dim` / embedder model switch | boot **refuses** when dense dim changes | pre-existing | unchanged exception per R4.1 — still fatal, still instructs reindex; executable recovery: stop daemon, `ragnarok reset-index-locks --yes` (#65) |
| `[retrieval.bm25] flavor` switch recovery | boot refuses; drop-collection-only instructions were a deadlock | #65 | `ragnarok reset-index-locks [--yes] [--keep-collection]` clears both postgres locks and drops the qdrant collection; boot errors name it |
| `max_colbert_tokens` default | 128 → 512 | R2.3 | semantic change to an existing key; only affects new ingests until reindex (no stamp — it is an embedder-candidate cap, not in `index_fingerprint` — see gaps) |
| `[multivec] enabled` | opt-in, default `false` | R2.2 | additive; remote backend + enabled refused at boot with explanatory error |
| `[multivec.doc_types]` shipped default | every type enabled | R2.6 | quality-motivated (code rows pay off); disabling is config-only, takes effect on reindex |
| ONNX multivec token-row representation | strided 128d resample → **native hidden-dim rows** (e.g. 1024d bge-m3), no resampling | #60 | **behavior/schema change**: `mv_fp` includes `native_token_rows_v1` so `only_stale` reindexes old multivec docs; a legacy 128d `colbert` collection refuses to open — run `reset-index-locks --yes` + reindex. No config key added. |
| `chunks.lex_text` (postgres schema v6) | persisted masked lexical input for BM25 stats/refresh | #62 | additive column (NULL on pre-v6 rows falls back to `text`). **Operator action for deduped content:** schema v7 stamps pre-v6 dedup *carrier* docs `metadata.lex_input_v="0"` because their masked lexical input is unrecoverable — run `POST /api/v1/admin/reindex {"only_stale": true}` (or a full reindex) to regenerate it; until then those docs' BM25 stats/refresh tokenize the unmasked display text. Non-carrier docs need no action |
| `lex_text` dedup (postgres schema v8) | unmasked chunks stop duplicating display text in `lex_text` | #72 | additive cleanup migration (`UPDATE chunks SET lex_text = NULL WHERE lex_text = text`); reads already COALESCE — no operator action, no behavior change |
| dedup claim confirmation (postgres schema v9) | `dedup_paragraphs.owner_doc_hash` watermarks chunk-commit-confirmed claims; dead pre-commit claims (crash/inference failure) become stealable and are dropped by the periodic heal scan | #71 | additive column + backfill from live owners; no operator action — pre-v9 committed rows are stamped, crash-window rows heal automatically |
| `GET /api/v1/admin/dedup/audit` `danglingRefs` + heal counts | added | #64 | additive; `POST /admin/dedup/heal` also repairs dangling refs / deleted-carrier refs |
| `metadata["dedup.fp"]` policy stamp | added (all dedup knobs + enable switch) | #66 | additive; legacy `dedup.scheme`-only docs fall back to scheme + default-policy comparison; enable/disable/knob changes flag `only_stale` |
| `colbert_weight` request field | added | R2.5 | additive |
| `only_stale` reindex | now re-embeds unchanged content (was silently skipped by hash dedupe) | R4.1 | **bugfix with behavior change**: `POST /admin/reindex` is slower but actually re-stamps; required for the staleness framework to work |
| `GET /api/v1/setup` `staleDocs` | now counts ALL staleness dimensions (was embedder-only) | R4.1 | number may increase vs before — same "needs reindex" meaning |
| `GET /api/v1/admin/staleness`, `mv_fp`/`dedup.scheme` stamps | added | R4.1 | additive |
| `[email_dedup]` | new section, **default ON** — masks quoted text out of embed input | R3.3/R3.7 | shipped default-on, documented in deployment.md and R3 closeout; `dedup.fp` staleness catches enable/disable + knob changes (#66) |
| `[retrieval.bm25] auto_refresh_interval_hours` | added | R1.7 | additive; `0` = manual |
| `fusion = "server"` | **rejected** — only app-side weighted RRF (`fusion = "rrf"`) exists | R1.6/R1.8 | config validation rejects `server`; not an implemented option |

## Known gaps (no fingerprint — operator must know)

- `[crawler]` chunking knobs (`chunk_min/max_tokens`, `chunk_overlap`)
  and preprocess changes alter chunk boundaries; nothing stamps them.
  Full reindex is the only correct response — documented in the
  deployment.md reindex matrix.
- `inference.max_colbert_tokens` is not part of the multivec
  `index_fingerprint` (it caps the candidate pool before selection);
  changing it shifts row content without tripping `mv_fp`. Same
  full-reindex guidance applies.
- BM25 `k1`/`b`/`language`(sparse) drift is handled by the R1.7 refresh
  job, not staleness — by design.
