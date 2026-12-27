# Deployment

RAGnarök deploys as **three processes**: the `ragnarok` daemon, a
PostgreSQL server (metadata system of record) and a Qdrant server
(vector index). The supported path is Docker Compose; bare-metal is
supported by pointing the same config at your own services.

Companion docs: [drill.md](redesign/drill.md) (executed fresh-install
rehearsal + timings), [rollback.md](redesign/rollback.md) (failure-mode
catalog + disaster recovery), [breaking-changes.md](redesign/breaking-changes.md)
(config keys that moved or were retired).

## Quickstart (< 15 min to a working search)

```bash
docker compose up -d --build     # daemon + postgres + qdrant
docker compose logs ragnarok | grep -i password   # bootstrap admin password
# open http://localhost:7878 → log in → Settings → Quellen → add a
# filesystem source (mount docs read-only, e.g. -v /docs:/docs:ro)
```

Ingest starts immediately; `GET /api/v1/documents` (or the Documents
tab) shows progress. Search works with the deterministic hashing
embedder — no model download needed. Everything below is reference;
you can stop here and run a real deployment.

## Compose (recommended)

```bash
docker compose up -d
```

This builds the daemon image, waits for postgres and qdrant to report
healthy, then serves the UI on <http://localhost:7878>. On first boot
the admin password is generated and printed **once** to the container
log (`docker compose logs ragnarok`) — set `RAGNAROK_ADMIN_PASSWORD`
in the compose environment to pin it instead.

`docker-compose.yml` pins both dependencies by digest
(`postgres:17-alpine`, `qdrant/qdrant:v1.21.0`). The qdrant pin must stay
≥ `MIN_QDRANT_VERSION` in `crates/ragnarok-store/src/vector/mod.rs` and
the testsupport `QDRANT_VERSION` — bump all three together.

### Credentials — read this

The compose file ships **public dev credentials**
(`ragnarok`/`ragnarok-dev`). That is fine for local evaluation; for any
shared or production deployment change `POSTGRES_PASSWORD` (and update
`RAGNAROK_PG_URL` to match). Credentials travel only inside the compose
network — never commit real secrets to the repo, and never paste the
`RAGNAROK_PG_URL` value into tickets/logs: the daemon scrubs userinfo
from every log line and error message, but the URL itself is a secret.

### Volumes

| Volume | Contents |
|---|---|
| `pg-data` | PostgreSQL data (documents metadata, users, sessions, audit, chat) |
| `qdrant-data` | Vector index (dense + lexical + ColBERT segments) |
| `ragnarok-data` | `/data` in the daemon: `config.toml`, embedding models, backups, snapshots |

Back up all three volumes for full-system DR. The metadata database
has its own backup path (below); `pg-data`/`qdrant-data` volume
snapshots remain the fastest point-in-time option.

### Backups and restore

`POST /api/v1/admin/backup` (admin bearer) writes a consistent snapshot
to `ragnarok-data/backups/` and `GET/DELETE /api/v1/admin/backups[/{name}]`
manage the set. Postgres is the only metadata backend (S9), so every
backup is `ragnarok-backup-<ts>.pgdump.gz`: an application-side
portable dump — gzip JSONL of every user table (`documents`, `chunks`,
`blobs`, users/sessions, chat state, filters/grants, api keys, audit,
saved searches, settings) captured inside **one repeatable-read
transaction**, so the snapshot is a single instant even while the
daemon keeps writing. `_schema_migrations` is excluded (migration
state belongs to the migrator). Long dumps under heavy write load
extend the snapshot's WAL horizon — schedule backups in low-traffic
windows.

**Vectors are never in the backup** — the qdrant collection is derived
state; reindex after a restore (`POST /api/v1/admin/reindex` or the UI).

Restore with the CLI (stop the daemon first — a live restore races writers):

```bash
ragnarok restore-backup /data/backups/ragnarok-backup-….pgdump.gz   # prompts; --yes skips
docker compose exec ragnarok ragnarok restore-backup /data/backups/… # inside the container
```

The postgres restore wipes and rebuilds every metadata table in one
transaction (FK-ordered inserts, identity sequences reset, per-table
row counts verified against the manifest) and refuses dumps written by
a newer schema. Credentials caution: a `.pgdump.gz` contains password
hashes, session tokens and API-key hashes — treat backup files like the
database itself.

`[resources] external_reserve_bytes` (default 1 GiB) subtracts from the
daemon RAM budget to leave room for co-located postgres/qdrant; raise it
on hosts where those services are memory-hungry.

## Configuration surface

Storage is configured via `config.toml` and/or environment variables.
Precedence: **config file wins over env** for values set in both.

```toml
[storage.postgres]
url = "postgres://user:pass@dbhost:5432/ragnarok"   # NEVER logged
pool_size = 8                                        # deadpool max

[storage.qdrant]
url = "http://qdrant:6334"      # gRPC endpoint (REST is 6333)
collection = "chunks"           # default
```

Environment overrides:

| Variable | Effect |
|---|---|
| `RAGNAROK_PG_URL` | postgres DSN — **required**: alone it satisfies the metadata backend (no `[storage.postgres]` table needed); boot fails when neither this nor `url` resolves |
| `RAGNAROK_QDRANT_URL` | qdrant gRPC endpoint; default `http://127.0.0.1:6334` — qdrant is a hard dependency, there is no embedded fallback |

Other runtime env vars: `RAGNAROK_ADMIN_PASSWORD` (bootstrap admin),
`RAGNAROK_API`/`RAGNAROK_TOKEN` (CLI/MCP), `RAGNAROK_NEW_PASSWORD`
(`passwd` subcommand).

### Retrieval tuning (`[retrieval]`)

Hybrid search runs two channels in parallel — dense ANN and BM25 —
fused by application-side weighted reciprocal rank fusion (R1.4):

```toml
[retrieval]
fusion = "rrf"            # app-side weighted RRF (only strategy — R1.6
                          # evaluated qdrant server-side fusion and kept this)
rrf_k = 60                # RRF constant: score += weight / (k + rank)
dense_weight = 1.0        # 0 disables the dense channel
bm25_weight = 1.0         # 0 disables the BM25 channel
prefetch_factor = 4       # per-channel overfetch = limit * factor (floor 64)

[retrieval.bm25]
flavor = "sparse"         # sparse-vector BM25 (default) | fulltext (qdrant
                          # payload text index — needs a full reindex to switch)
language = "english"      # Snowball stemmer for the fulltext flavor
k1 = 1.2                  # BM25 term-frequency saturation
b = 0.75                  # BM25 document-length normalization
refresh_batch = 500       # chunks per batch in the IDF refresh job
auto_refresh_interval_hours = 0   # 0 = manual only; N = refresh every N hours
```

BM25 document vectors bake corpus IDF in at index time, so their weights
drift as the corpus grows. The refresh job (R1.7) rewrites only the
`bm25` named sparse vector on every point — dense vectors and payloads
are untouched, no inference runs. It is keyset-paginated over `chunks`,
checkpoints to `runtime_settings` after every batch, and resumes an
interrupted run from its cursor on the next trigger. Since schema v6
(#62) BM25 stats and refresh tokenize the persisted `chunks.lex_text`.
The column is only populated when the lexical input differs from the
display text — dedup-masked input, empty string for fully deduped
chunks; ordinary chunks store NULL and reads fall back to `text`
(schema v8, #72 — unmasked content is not duplicated in postgres).

(masked lexical input — empty for fully-deduped chunks, which are
skipped; points deleted concurrently are skipped instead of failing
the pass), so deduped quoted text never re-enters lexical vectors or
corpus statistics. On upgrade from pre-v6, migration v7 stamps dedup
carriers whose masked input cannot be reconstructed
(`metadata.lex_input_v="0"`); they surface in the staleness report and
`only_stale` reindex regenerates `lex_text` — see the reindex matrix.

Admin API (AdminAuth):

| Endpoint | Effect |
|---|---|
| `POST /api/v1/admin/bm25/refresh` | start a refresh (409 while running) |
| `GET /api/v1/admin/bm25/status` | job + persisted checkpoint: `flavor`, `applicable`, `running`, `done`/`total`, `lastRun`, `stalenessEstimate` (chunks added since last completed refresh), `lastError` |
| `POST /api/v1/admin/bm25/cancel` | cancel the running job — checkpoint flips to `cancelled`, next trigger resumes from the cursor |

With `flavor = "fulltext"` the refresh is a no-op (`applicable: false`)
— qdrant's text index recomputes IDF itself.

Weights are `>= 0` and at least one must be `> 0` — misconfiguration
fails at boot. Per-request overrides exist on the search API
(`dense_weight`/`bm25_weight`/`dense_candidates`/`fts_candidates`/`rrf_k`):
request fields win over config, `null`/absent falls back to `[retrieval]`.
A channel that errors at query time degrades to the surviving channels
with a warning in the log — the search still answers (same fallback
philosophy as the rerank stage).

### Embedding backend (`[inference]`)

```toml
[inference]
backend = "auto"        # auto | onnx | hashing | remote
provider = "auto"       # onnx EP: auto | cpu | vulkan | webgpu | coreml
model = "bge-m3"        # registry id; changing it changes the vector
                        # space → only_stale reindex (or full rebuild on
                        # dim change)
auto_provision = true   # download model files at boot / on demand
rerank = true           # cross-encoder rerank of top-N fused hits
workers = 2             # concurrent inference workers
batch_size = 8          # texts per forward pass
max_colbert_tokens = 512# candidate pool ceiling for multivec rows

# remote backend (OpenAI-compatible /embeddings; dense only — BM25 is
# computed store-side so lexical still works, but [multivec] must stay
# disabled since remote APIs return no token rows):
# remote_url = "http://ollama:11434/v1"
# remote_model = "nomic-embed-text"        # required for backend="remote"
# remote_dimensions = 768                  # optional passthrough
# remote_api_key_env = "OPENAI_API_KEY"    # or remote_api_key (never logged)
# remote_query_prefix = "search_query:"    # e.g. Nomic/E5-style prompts
# remote_document_prefix = "search_document:"

# onnx overrides (rarely needed):
# model_dir / model_url / model_sha256      # provisioned model location/pin
# reranker_dir / reranker_url / reranker_sha256  # bge-reranker-base mirror
```

`backend = "auto"` resolves to `onnx` only when the binary was built
with the feature **and** the model is already on disk — it never
triggers an implicit download on first boot; set `auto_provision` or
call `POST /api/v1/inference/model/download`. `remote` sends document
text off-machine — point `remote_url` at a local server to keep
embeddings private. The UI Embedding tab reports the resolved backend,
model state, and live download progress; `PUT /api/v1/inference`
persists changes (embeddings are model-bound → `needsRestart`, no
hot-swap).

### Multi-token representation (`[multivec]`)

```toml
[multivec]
enabled = false          # default: off — storage (R2.4) + query-side
                         # MaxSim rescore (R2.5) both gated by this
selection = "uniform"    # first | uniform | attention (R2.3)
row_budget = 64          # adaptive-budget CAP (>= 8, <=
                         # inference.max_colbert_tokens)
budget_ratio_percent = 25 # rows ≈ chunk_tokens * ratio / 100,
                         # clamped to [min_rows, row_budget] (R2.6)
min_rows = 8             # adaptive-budget floor
weight = 0.5             # MaxSim share of the final blended score;
                         # 0 disables the rescore stage entirely
rescore_factor = 4       # fused candidates rescored per final hit
rescore_min = 32         # minimum rescore window (floor)

[multivec.doc_types]     # per-type enablement (R2.6); keys are doc
email = true             # types (pdf, email, word, spreadsheet,
default = true           # presentation, text, markdown, html, code,
                         # image, unknown) + "default". Absent key →
                         # "default" → true. Disabled types produce
                         # NO token rows (storage + extraction saved).
                         # Shipped default: empty table = all types on.
```

When enabled, embedders produce per-token embedding rows
(`EmbeddingOutput.tokens`, contract v2 — R2.2) alongside the dense
vector: the ONNX backend extracts real (non-special, non-pad) token
rows from hidden states, capped at `inference.max_colbert_tokens`;
the hashing embedder produces deterministic pseudo-rows for tests.
With `enabled = false` the row extraction is skipped entirely —
that is the cost saving the switch exists for.

`selection` picks which candidate rows survive the budget on
documents: `first` (prefix), `uniform` (evenly spaced), or
`attention` (top rows by pre-normalization hidden-state L2 norm —
the salience proxy measured in the R2.1/R2.3 sweeps). Query rows
are never selected: all candidates are kept (queries are short,
MaxSim is query-row-sensitive, and query rows are never stored).
`inference.max_colbert_tokens` is the candidate pool ceiling
selection draws from (default 512).

**Adaptive budgets (R2.6).** `row_budget` is a *cap*, not a fixed
count: each chunk keeps `clamp(tokens * budget_ratio_percent / 100,
min_rows, row_budget)` rows, where `tokens` is the embedder's
candidate count. A 500-token chunk caps at 64 rows, a 100-token
chunk keeps 25, a 20-token chunk keeps the 8-row floor — short
chunks stop paying for rows they cannot use. `budget_ratio_percent
= 100` with `min_rows = row_budget` reproduces the old fixed
budget exactly. Defaults (25/8/64) come from the R2.3 measurement
matrix (`spikes/r21/budget_results.json`: MaxSim quality peaks at
32–64 rows and degrades at 128+; the per-doc-type spike showed the
win concentrated in short conversational text) — see issue #26.

**Per-doc-type enablement (R2.6).** `[multivec.doc_types]` disables
row production per document type — the embedder skips extraction
entirely, so disabled types cost nothing in storage *or* compute.
Chunks of disabled types simply carry no `colbert` vector and score
`maxsim = 0` in the rescore (graceful — the fused RRF term still
ranks them). The shipped default enables **every** type: the R2.6
golden-set A/B (`ragnarok-eval --multivec` arms, artifacts in the
issue) showed disabling `code` cost far more than it saved — code
chunks are major relevant targets and adaptive-budget MaxSim rows
pay off there (fs-doc nDCG 0.107 with code rows vs 0.029 without).
Disable a type only with corpus-specific evidence; an absent key
falls back to `default`, which itself defaults to `true`.

**Index-policy drift.** Budget/enablement are embed-time decisions:
changing them affects only newly indexed chunks until reindex. The
engine persists a fingerprint of the index-time policy
(`token_rows` representation version, `enabled`, `selection`,
`row_budget`, `budget_ratio_percent`, `min_rows`, `doc_types` —
query-time knobs like `weight` are excluded) in `runtime_settings` on
first index and stamps each document's `metadata.mv_fp`; `only_stale`
reindexes mismatches. It warns, never refuses — stale rows degrade
gracefully. `ragnarok storage-report` prints the
rows-per-chunk distribution (avg/p95, per doc type) from
`chunks.colbert_rows` so operators can see what the policy costs.

`enabled = true` + `inference.backend = "remote"` is **refused at
boot**: remote embedding APIs return dense vectors only, so token
rows cannot be produced. Dense+BM25 hybrid retrieval is unaffected
either way.

With `enabled = true` the store adds a named `colbert` multivector to
the chunks collection (`Dot` distance, `max_sim` comparator, turbo4
on-disk, `m=0`/`memory=Cold` per the R2.1 spike) at the **embedder's
native token width** (`Embedder::token_dim`: 1024 for bge-m3 ONNX,
128 for the synthetic hashing embedder; #60 — no strided resampling)
and writes the selected rows on every chunk upsert; collections
created before the flag existed get the vector added at boot
(idempotent, same pattern as the R1.2 sparse vector). A collection
whose existing `colbert` width differs from the active embedder
refuses to open with a `reset-index-locks --yes` + reindex instruction.
Chunks with no rows (whitespace text, remote backend, disabled doc
type) simply carry no `colbert` vector — verified to score zero
rather than error in max_sim queries. Measured cost at 64 rows/chunk:
~4.5 KB/chunk steady-state segment storage at 128d (turbo4 ≈ 64 B/row
+ overhead); native 1024d rows are ~8× larger before compression —
measure/validate with `verification/R67-verification-gaps.md` before
enabling multivec at scale. Query-side MaxSim rescore (R2.5) re-orders the top of the fused
candidate window: one server-side query on the `colbert` vector
restricted to the fused ids (`has_id`) plus the scope filter again.
The final score blends the two top-anchored normalized signals —

```
final = (1 - colbert_weight) * (fused_rrf / max fused_rrf)
      + colbert_weight       * (maxsim   / max maxsim)
```

Raw MaxSim is never blended directly (it sums over query rows —
unbounded and query-length dependent); both terms are normalized to
[0,1] over the rescore window first. Candidates without stored rows
get `maxsim = 0` — no late-interaction bonus, but a strong fused rank
still surfaces them through the RRF term. The rescore window is
`limit * rescore_factor` floored at `rescore_min` (the retrieval
`prefetch_factor` sizing applies only while multivec is disabled).
Per-request control is the `colbert_weight` search field — `null`/absent
uses `[multivec] weight`, `0` disables the stage and skips the extra
query entirely.

## Reindex & staleness (R4.1)

Every index-time policy leaves a stamp; drift between stamps and live
config is reported by `GET /api/v1/admin/staleness` (admin) and warned
about at boot. `POST /api/v1/admin/reindex {"onlyStale": true}`
re-ingests exactly the flagged set — reindex bypasses content-hash
dedupe, so unchanged files are still re-embedded and re-stamped.

Response shape: `{total, staleByEmbedder, staleByBm25, staleByMultivec,
staleByDedup, staleDocs, docs[], docsTruncated}` — `docs` lists each
stale document with its `dimensions` (capped at 500 entries; counts are
always exact).

| Change | Detection | Required action |
|---|---|---|
| `inference.backend` / `inference.model` (embedder identity) | per-doc `metadata.embedder` | `only_stale` reindex. If the dense dim also changed, boot **refuses** (`vector_dim` lock) → stop the daemon, run `ragnarok reset-index-locks --yes` (clears the lock + drops the qdrant collection), start the daemon, then full reindex |
| `[retrieval.bm25] flavor` | `bm25_flavor_active` setting | **boot refuses** — points carry only one lexical representation. Revert the flavor, or stop the daemon, run `ragnarok reset-index-locks --yes`, start the daemon, then full reindex |
| `[retrieval.bm25] k1`, `b`, `language` (sparse) | none per-doc | `POST /api/v1/admin/bm25/refresh` rewrites sparse vectors with current stats — no re-embed needed |
| `[retrieval.bm25] language` (fulltext) | none | payload text-index analyzer is collection-level → drop collection + full reindex |
| `[multivec] enabled`, `selection`, `row_budget`, `budget_ratio_percent`, `min_rows`, `doc_types` | per-doc `metadata.mv_fp` fingerprint | `only_stale` reindex |
| `[multivec] weight`, `rescore_factor`, `rescore_min` | none — query-time only | none |
| BM25 IDF drift (corpus growth) | not staleness | `POST /api/v1/admin/bm25/refresh` (or `auto_refresh_interval_hours`) |
| `[email_dedup]` index-time knobs — `enabled` (enable→disable or disable→enable), `min_quote_depth`, `max_paragraph_chars`, `inline_context`, `inline_context_max_chars` | per-doc `metadata.dedup.fp` policy fingerprint (legacy docs: `dedup.scheme` + default-policy comparison) | `only_stale` reindex — disabling after masked indexing re-embeds quotes; enabling re-masks eligible quotes; gate/inline-context changes re-chunk/re-embed accordingly |
| `[email_dedup]` scheme version bump | `dedup.scheme` / `dedup.fp` | full reindex (registry hashes invalidated) |
| postgres schema v6→v7 upgrade | per-doc `metadata.lex_input_v="0"` stamp on pre-v6 dedup carriers (chunks predating `lex_text`) | `only_stale` reindex — regenerates the masked lexical input; the stamp clears when the document is rewritten. Non-carrier docs are untouched |
| `[crawler]` chunking / preprocessing knobs | **no fingerprint** | full reindex — these change chunk boundaries, which no stamp tracks |
| qdrant collection / postgres restore | n/a | full reindex after restore |

Boot prints one warn line with the per-dimension counts whenever
`staleDocs > 0`; it never refuses for staleness (only `vector_dim` and
`bm25_flavor` mismatches are boot-fatal).

### Recovering from a boot-fatal index lock (`reset-index-locks`)

`vector_dim` and `bm25_flavor_active` live in postgres
`runtime_settings`, not in qdrant — dropping the qdrant collection
alone does **not** clear them, so the daemon keeps refusing to boot.
The executable recovery path is the CLI (stop the daemon first):

```bash
ragnarok --config /path/to/config.toml reset-index-locks --yes
# container: docker compose exec ragnarok ragnarok reset-index-locks --yes
```

It clears both lock settings and drops the configured qdrant
collection, then prints the next step. Update the config to the new
model/flavor, start the daemon, and run a full reindex
(`POST /api/v1/admin/reindex` or the UI) — metadata in postgres is
untouched by the command. Without `--yes` it prompts for the literal
word `reset`; `--keep-collection` clears only the postgres locks (the
collection must then be dropped manually if the dense dimension or
BM25 flavor changed). The boot-refusal errors name this command too.

### Email quote dedup (`[email_dedup]`, R3.3)

Email replies quote their parents; without dedup every reply
re-embeds the same paragraphs. With dedup enabled (the default), the
ingest pipeline segments each email body (`>`/`»`/Outlook/forward
styles, EN+DE), normalizes each paragraph conservatively, and hashes
it (`dedup_v1` sha-256). A quoted paragraph whose hash is already
registered to a **different** document is masked out of the embedding
input — the chunk text stays stored for display and context. Only a
chunk whose *entire* embed input is deduplicated content produces no
vector points on any channel (dense, BM25 sparse, fulltext, ColBERT);
partially masked chunks still write all channels from their remaining
unmasked text (`SearchEngine::index_document` skips only chunks whose
`embed_source()` is empty).

The safety invariant: **only exact-duplicate normalized paragraphs are
ever skipped** — unregistered ("orphan") content, the sender's own
text, and anything the classifier is unsure about is always indexed.
Registry **refs** (the "this doc skipped hash X" rows) commit in the
same transaction as the chunk rows, so a crash can't leave refs
claiming content that isn't indexed. **Claims** commit in their own
transaction *before* embedding (first-writer-wins race semantics), so
they carry a confirmation watermark (#71, schema v9): `owner_doc_hash`
stays NULL at claim time and is stamped with the owner's indexed
content hash in the chunk-commit transaction. A row still NULL past
the 300 s grace window is a provably dead claim — inference failure
or crash after `claim_dedup`, including a modified owner's re-ingest
dying after claiming new hashes. Three independent mechanisms close
that window: dead claims are stealable at claim time (a carrier
re-ingesting the content embeds it instead of skipping), the
background heal worker runs the full consistency scan every 5 minutes
(dropping dead claims, enqueuing carriers for orphaned/dangling
hashes, re-enqueueing alternates when a selected carrier is deleted
before its drain), and `/admin/dedup/audit` + `/admin/dedup/heal`
expose the same scan manually (`unconfirmed` counts pending
confirmation — nonzero beyond the grace window means dead ingests
were or are being repaired). On document deletion the doc's owned hashes are released
(unregistered content is re-indexed by the orphan rule — the safe
direction); refs other docs hold feed the R3.4 owner-deletion healing
queue. Owner **modification** releases ownership with the same
propagation (#64: one live carrier enqueued, stale row dropped);
`GET /api/v1/admin/dedup/audit` counts `danglingRefs` and
`POST /api/v1/admin/dedup/heal` re-enqueues live carriers for them
idempotently. The dedup policy fingerprint (`dedup.fp`) covers the
enable switch, quote gates and inline-context knobs (#66) so those
changes flag email docs stale for `only_stale` reindex.

**Cross-scope semantics (#69).** Dedup ownership is **global across the
corpus** — grants and scopes are search-time filters, not dedup
partitions. If a user's scope includes a reply but not the canonical
owner document, the quoted paragraph is still masked out of the reply's
embedding input, so it may be unsearchable within that user's scope
(the quote remains visible in the reply's stored text, and inline `» `
excerpts stay searchable). This is a recall edge, not a leak: search
hits, chunks, streaming and chat tools all enforce scope (out-of-scope
ids are 404). The full rationale and alternatives are in
`docs/redesign/spikes/R3-scope-dedup-semantics.md`; disable
`[email_dedup]` and reindex if that recall tradeoff is unacceptable for
a deployment.

```toml
[email_dedup]
enabled = true          # false reproduces pre-R3 indexing exactly
min_quote_depth = 1     # dedup applies to quotes at this depth and
                        # deeper; signature/list-footer boilerplate
                        # (depth 0) is always eligible
max_paragraph_chars = 0 # quoted paragraphs longer than this bypass
                        # dedup entirely; 0 = no cap
inline_context = true   # R3.5: inline replies (new text strictly
                        # between quoted blocks) get a bounded
                        # `» `-prefixed excerpt of the nearest
                        # preceding quoted paragraph prepended to
                        # BOTH stored chunk text and the embed input —
                        # content-free answers like "Ja, genau so."
                        # stay interpretable after the quote is masked
inline_context_max_chars = 320  # per-excerpt char bound, cut at a
                        # word boundary with an ellipsis; 0 disables
```

Context excerpts are capped per document at
`min(dedup.bytes_saved, 8 × inline_context_max_chars × inline
segments)` so pathological alternating replies can't re-inflate the
document; per-doc counters ride `dedup.inline_segments` /
`dedup.inline_bytes` in `documents.metadata`. Paragraph hashes are
computed on the pure text **before** excerpts attach — context is
annotation, never part of the dedup hash input. Top-posted and
bottom-posted replies, unprefixed Outlook-style inline replies, and
non-email docs get no excerpts.

Per-document stats (`dedup.paragraphs`/`dedup.deduped`/
`dedup.bytes_saved`) ride `documents.metadata`. Scope: `DocType::Email`
only — `#att:` attachment children and all other doc types are
untouched. Reindexing a document re-embeds its own registered content
(ownership is sticky per doc), and registry rows for content a doc no
longer embeds are released on reindex.

### Dedup self-healing (`dedup_reindex_queue`, R3.4)

Deleting a document that owns dedup paragraphs does not silently lose
the content: `delete_document` enqueues ONE live carrier document per
orphaned hash (lowest doc id among `dedup_refs` carriers that still
exist) into `dedup_reindex_queue`, all in the delete transaction. A
background task drains the queue every ~15 s idle, re-ingesting each
carrier through the normal pipeline — forced past the
unchanged-content-hash skip, since the source bytes didn't change but
the index did. The carrier's re-ingestion hits the orphan rule
(`claim_dedup` steals ownership rows whose owner document no longer
exists, after a 5-minute grace so in-flight ingests aren't robbed)
and re-embeds the paragraphs; refs repair themselves at chunk commit.
Healing granularity is the whole carrier document — deliberate, no
surgical re-embedding exists.

Crash windows are safe by construction: queue rows persist until the
carrier re-ingest commits, so a restart resumes where it left off.
`POST /api/v1/admin/reindex`-style eventual consistency applies — a
minutes-scale hole is the documented tradeoff.

Operator surface:

- `GET /api/v1/admin/dedup/audit` — read-only counts: registered
  paragraphs, live vs missing owners, refs, queued carriers.
- `POST /api/v1/admin/dedup/heal` — maintenance pass for states the
  delete path can't see (crash windows, bugs): enqueues carriers for
  orphaned hashes, drops registry rows whose content is genuinely
  gone, drops queue rows pointing at deleted documents. Returns
  `{enqueued, droppedOrphanRows, droppedQueueRows}`.

## Operations runbook

**Health.** `GET /healthz` — process alive (200 always). `GET /readyz` —
can serve searches: 200 once the metadata DB answers and, on the ONNX
backend, the embedding model is provisioned; hashing/remote report
ready immediately and the reranker never gates (it falls back to
hybrid order). `GET /metrics` — Prometheus. Wire `readyz` to your
orchestrator; wire `healthz` to liveness.

**Logs.** One JSON-ish tracing stream on stdout. Lines to watch:
`index staleness: N of M documents need reindex` (boot warning, per
R4.1), `storage backends validated` (boot summary with versions),
`web fetch failed`/`imap` errors (per-source), `bm25 refresh` job
lines, `reindex` job progress via `TelemetryEvent::Reindex` on
`/ws/v1/events`.

**Backups.** `POST /api/v1/admin/backup` snapshots postgres metadata
to `<data_dir>/backups/*.pgdump.gz`; `GET /api/v1/admin/backup` lists,
`GET/DELETE /api/v1/admin/backup/{name}` downloads/deletes. No built-in scheduler — cron an admin-token curl, and
ship the files off-host (the `{name}` GET above downloads).
Restore procedure and disaster catalog: [rollback.md](redesign/rollback.md).

**BM25 IDF drift.** Sparse-flavor BM25 bakes corpus IDF at index time;
as the corpus grows, weights drift. `auto_refresh_interval_hours > 0`
schedules it, or `POST /api/v1/admin/bm25/refresh` manually (status at
`GET /api/v1/admin/bm25/status`). Fulltext flavor needs nothing —
qdrant recomputes.

**Staleness & reindex.** `GET /api/v1/admin/staleness` reports
per-dimension stale counts; `POST /api/v1/admin/reindex
{"onlyStale": true}` fixes exactly those, `{}` rebuilds everything.
The change→action matrix is the table under "Reindex & staleness".

**Sizing (measured, `small` drill fixture ≈ 244 docs).** Boot →
readyz ~1 s; ingest ~7–8 docs/s end-to-end on the hashing embedder
(244 docs ≈ 30 s including watcher settle); `only_stale` reindex
244 docs ≈ 9 s; qdrant-loss full rebuild ≈ 6 s; pg backup restore
< 1 s for a ~90 KB metadata set. Scale roughly linearly with document
count × embedder throughput — ONNX embedding dominates ingest time;
hashing is the floor. Storage amplification is dominated by dense
fp32 + pg metadata, not multivec rows (see R2.7 closeout for the
honest amplification numbers).

## Feature notes operators ask about

- **Email dedup** masks *exact-duplicate normalized* quoted paragraphs
  from the embedding input. It does **not** catch: marker-less inline
  replies interleaved with new text (indistinguishable from new
  content — safe direction, always indexed), HTML-only mails whose
  quote structure was already flattened by `html_to_text`, and lines
  starting with `|` or `}` (markdown-table/brace chars classify as
  quote markers — accepted false-positive direction is *under*-dedup,
  never data loss). `DocType::Email` only; attachments untouched.
- **Disable multivec** when: `inference.backend = "remote"` (forced —
  remote APIs return dense only, boot refuses otherwise), storage is
  tight, or you don't need the late-interaction rescore — `enabled =
  false` skips row extraction entirely and `weight = 0` skips the
  rescore query. Quality cost is real but modest (R2.7: adaptive
  multivec ≈ +3–7 % r@10 over dense+BM25 on the golden set).
- **BM25 flavor**: `sparse` (default) is model-free, works everywhere,
  and its vectors are tiny; `fulltext` uses qdrant's payload text
  index — better linguistic matching (stemming, `language`) but costs
  a full reindex to switch and stores text twice (payload + index).
  Both fuse identically; pick per corpus, not per deployment.

## Boot validation

Before serving, the daemon:

1. Connects postgres, runs pending migrations, and refuses servers
   **< 16** (`server_version_num` check).
2. Probes qdrant `health_check` and refuses versions **< 1.20**
   (`MIN_QDRANT_VERSION`).
3. Ensures the vector collection exists, then logs one summary line:

   ```
   storage backends validated metadata=postgres pg_version=17.2 \
       qdrant=1.21.0@http://qdrant:6334 collection=chunks
   ```

Failure messages name the endpoint (credentials stripped) and point
here. Example — postgres container stopped:

```
cannot reach postgres at postgres:5432 — is the service running?
(see docs/deployment.md)
```

## Local development against containerized deps

```bash
docker compose -f docker-compose.yml -f compose.dev.yml up -d postgres qdrant
RAGNAROK_PG_URL=postgres://ragnarok:ragnarok-dev@127.0.0.1:5432/ragnarok \
RAGNAROK_QDRANT_URL=http://127.0.0.1:6334 \
cargo run -- serve --data-dir ./data
```

`compose.dev.yml` publishes the dependency ports on **loopback only**
(5432, 6333 REST for the qdrant dashboard, 6334 gRPC). The dev
credentials are public — do not expose these ports beyond localhost.

## Bare metal

Install postgres ≥ 16 and qdrant ≥ 1.20 yourself, then either:

- set `RAGNAROK_PG_URL` + `RAGNAROK_QDRANT_URL`, or
- write `[storage.postgres]` / `[storage.qdrant]` in `config.toml`.

TLS: the daemon speaks plain TCP to both — terminate TLS in front of
postgres (compose network, stunnel, provider endpoint) and put your
reverse proxy in front of the HTTP port. `sslmode` values other than
`disable`/`prefer` are not supported yet.

## Verifying a deployment

```bash
docker compose up -d --build
curl -fsS http://localhost:7878/healthz
```

Then log in at <http://localhost:7878>, add a filesystem source (mount
documents read-only into the container first), and run a search — a
fresh install needs no LLM: hybrid search works with the deterministic
hashing embedder until you configure an inference backend.
