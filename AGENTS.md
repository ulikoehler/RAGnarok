# RAGnarök v2.0

Privacy-first, embedded hybrid vector-search & RAG engine (Rust/Tokio).
Monitors filesystem sources, PDFs, Office docs, emails and strictly
read-only IMAP mailboxes; produces dense embeddings in the selected
model's dim plus token-level multivector rows (ONNX: native hidden width,
e.g. 1024d for bge-m3; synthetic hashing: 128d — see the model registry
under ragnarok-server); lexical retrieval is app-side BM25 in
ragnarok-store. Stores them in a Qdrant vector store with postgres
metadata; serves a REST
+ WebSocket API and an embedded single-page UI.

## Workspace

- `crates/ragnarok-core` — models, config, ids, telemetry, errors
- `crates/ragnarok-crawler` — FS watcher/scanner/chunker, parsers
  (text/email/office/pdf), strict read-only IMAP crawler, ingest pipeline,
  `remote.rs` — **non-copying remote sources**: `paperless` (Paperless-NGX
  REST, indexes server-side OCR text, `Authorization: Token` from env var),
  `web_dav` (recursive PROPFIND, Basic auth via env var, include/exclude
  globs on decoded paths; hrefs stay percent-encoded for re-fetch),
  `web` (URL list, HTML→text stripper, optional same-host link follow
  depth 1 / 50-page cap), `feed` (RSS/Atom, optional full-text fetch),
  plus `remote_s3.rs`, `remote_git.rs`, `remote_dav.rs`:
  `s3` (ListObjectsV2 + in-house SigV4 signing — KAT-tested against the
  published AWS example signature; path/virtual-host styles, pagination,
  key include/exclude globs), `git` (GitHub/Gitea/Forgejo REST:
  `git/trees/{ref}?recursive=1` inventory, blob sha as etag, `contents`
  endpoint fetch — raw media type or JSON+base64 fallback),
  `cal_dav` (`kind: caldav|carddav` — REPORT `calendar-query` /
  `addressbook-query` embeds full iCalendar/vCard payloads inline;
  `dav_data_to_text` unfolds lines, decodes quoted-printable, unescapes,
  humanizes `DTSTART`-style datetimes and keeps only whitelisted VEVENT/
  VCARD fields — VALARM content stays out of the index).
  Remote docs get `metadata.remote_url`; ETag/change-token is the
  `documents.hash`, so unchanged docs skip and vanished docs are deleted
  from the index. Originals are **never** copied — `/documents/{id}/stream`
  re-fetches them live via `remote::fetch_for_record` when no blob/fs file
  exists.
  `preprocess.rs` runs on every parsed block inside `index_parsed`
  (fs, remote, attachments — single choke point before chunking):
  `strip_html` (gated on `looks_like_html`, reuses `remote::html_to_text`)
  + `strip_opaque_blobs` (≥64-char whitespace-free runs that are ≥80 %
  base64url alphabet — MIME blobs, JWTs, PGP armor, `data:` URIs —
  tokenize ~1 real token/char and carry no searchable semantics;
  >140-char URLs are truncated). The chunker additionally hard-bounds
  chunk text at `max_tokens*8` chars so whitespace-poor text can't
  slip a giant chunk past the whitespace-word token estimate.
- `crates/ragnarok-inference` — `Embedder` trait (`embed`, `embed_query`,
  `embed_batch`, `dense_dim`, `token_dim`, `count_tokens`,
  `provider_label`, `gpu_dead`), deterministic `HashingEmbedder`
  (default), spec-driven `OnnxEmbedder` + `models.rs` registry
  (`ModelSpec::token_dim`), optional ONNX backend via `--features onnx`,
  plus `remote.rs` `RemoteEmbedder`: OpenAI-compatible `POST {url}/embeddings`
  (`backend = "remote"`; not onnx-gated). Retries 429/5xx + transport
  errors (5 attempts, exp. backoff, honors `Retry-After`), sorts
  `data[]` by `index`, validates count + stable dims, L2-normalizes.
  APIs return dense only — remote produces NO token rows and
  `[multivec] enabled` + `backend = "remote"` is **refused at boot**
  (no fake local ColBERT fallback). ONNX token rows are stored at the
  model's **native hidden width** (`spec.token_dim`, e.g. 1024 for
  bge-m3) with NO strided resampling (#60); a graph whose token output
  width disagrees with the spec is an inference error. Synthetic
  `HashingEmbedder` rows stay 128d; `SubwordCounter` provides real
  tokenizer accounting for token-savings reports (#67). `dense_dim` is
  learned from a warmup probe at `connect()` — before the store opens —
  and `remote_dimensions` mismatches fail the boot. Config:
  `inference.remote_url` (default `https://api.openai.com/v1`),
  `remote_model` (required), `remote_dimensions`, `remote_api_key` /
  `remote_api_key_env` (default `OPENAI_API_KEY`) → `remote_embed_key`
  runtime setting, `remote_{query,document}_prefix` (e.g. Nomic
  `search_query:`/`search_document:` on Ollama). `PUT /inference`
  accepts `remoteUrl/remoteModel/remoteDimensions/remoteApiKey/
  remote{Query,Document}Prefix` — the key goes server-side only (GET
  shows `…last4` + `keySource`: config|env|stored|none), empty keeps
  stored, empty URL/model/prefixes clear to default. `name()` is
  `remote:{model}` → stale-doc reindex detects model switches.
  **Privacy boundary**: remote means document text leaves the machine —
  the UI warns explicitly; point `remote_url` at a local server to keep
  embeddings on-device.
- `crates/ragnarok-store` — `VectorEngine` over a **Qdrant server**
  (`qdrant-client` gRPC, S5; dense {model dim} HNSW m16/ef128 + int8
  quant pinned, `doc_id` keyword payload index; `colbert` multivector
  at `embedder.token_dim()` — native hidden width for ONNX, 128 for
  synthetic hashing — turbo4/max_sim/m=0/cold, written when
  `[multivec] enabled` (R2.4); a collection whose colbert width differs
  refuses to open with a reindex/`reset-index-locks` instruction;
  query-side MaxSim rescore in R2.5) +
  `MetadataDb` (postgres — the only metadata backend since S9) +
  `SearchEngine` (RRF hybrid dense+BM25; MaxSim rescore over the
  `colbert` multivec when `[multivec] enabled`, R2.5).
  BM25 lexical channel (R1.2, ADR-1 flavor `sparse`): app-side BM25 —
  `bm25.rs` tokenizer (alnum, lower, len≥2) + FNV-1a `term_index` → u32;
  doc sparse vectors `idf·(k1+1)·tf/(tf+k1(1−b+b·dl/avgdl))` with
  `Modifier::Idf` off (idf baked in), query vectors binary weight-1.0.
  Corpus stats live in postgres `bm25_terms`/`bm25_corpus` (schema v2),
  maintained transactionally inside `replace_chunks`/`delete_document`;
  `chunks.lex_text` (schema v6, #62; NULL for unmasked chunks since
  schema v8/#72) persists the masked lexical input
  (empty for fully-deduped chunks) so stats, initial sparse vectors and
  `bm25_refresh` all tokenize the same dedup-masked representation.
  Schema v7 stamps pre-v6 dedup carriers `metadata.lex_input_v="0"`
  (masked input unrecoverable) → `only_stale` reindex regenerates it.
  Dedup claims (#71, schema v9): `dedup_paragraphs.owner_doc_hash` is
  the chunk-commit confirmation watermark — NULL at `claim_dedup` time,
  stamped in `replace_chunks`; rows NULL past the 300 s grace with a
  live owner are dead claims (crash/inference failure), stealable at
  claim time and dropped by the heal scan, which the background
  dedupheal worker now runs every 5 min (carrier-loss re-enqueue
  included).
  `update_bm25_vectors` tolerates missing points (concurrent deletion);
  `bm25_ensure_stats` rebuilds on drift at engine open. Named sparse
  vector `bm25` on the collection; `create_vector_name` upgrades
  pre-R1.2 collections.
  Config `[retrieval]` (R1.4): `fusion=rrf`, `rrf_k`, `dense_weight`,
  `bm25_weight`, `prefetch_factor` — request fields override per query;
  channel errors degrade to the surviving channel. `[retrieval.bm25]`:
  `flavor=sparse|fulltext` (R1.3 — qdrant payload text index, Snowball
  `language`), k1, b, `refresh_batch`, `auto_refresh_interval_hours`.
  R1.7: stored sparse vectors bake index-time IDF, so
  `SearchEngine::bm25_refresh` rewrites them against a fresh stats
  snapshot — keyset-paginated, checkpointed to `runtime_settings`
  (`bm25_refresh`, resume-on-`running`), admin endpoints
  `/api/v1/admin/bm25/{refresh,status,cancel}` + telemetry
  `Bm25Refresh`; fulltext flavor is a no-op. The hashing-sparse channel and
  postgres tsvector `lexical_search` were retired in R1.5; `mode=lexical`
  now means BM25-channel-only. The R1.1 spike was quarantined under
  `spikes/r1.1-bm25-flavor/spike.rs` (#70) — its `RAGNAROK_SPIKE_BM25`
  env redirection no longer exists in the production search path.
  R1.6 evaluated qdrant
  server-side prefetch+RRF fusion and kept app-side (degradation +
  per-channel observability win over ~11–16 % latency) — report at
  `docs/redesign/spikes/R1.6-fusion-location.md`.
- `crates/ragnarok-resource` — RAM/CPU telemetry, budget math,
  backpressure semaphore
- `crates/ragnarok-corpusgen` — deterministic synthetic eval corpus
  (R0.3): seeded maildir `.eml` threads (gt/Outlook/inline-reply styles,
  DE+EN, multipart/HTML, attachments) + fs docs + `corpus-truth.json`
  quote-edge ground truth for R3 dedup measurement. `--profile
  small|ci|full`, accidental-duplicate rate asserted < 1 %
- `crates/ragnarok-eval` — golden-set retrieval eval harness (R0.2):
  `ragnarok-eval --target inprocess|http` ingests the corpus through the
  real pipeline (throwaway pg+qdrant via testsupport, or a live daemon
  over HTTP), scores recall@5/10/20 + MRR@10 + nDCG@10 overall and
  per-tag against `golden/golden-ci.jsonl` (120 reviewed queries),
  emits a schema-versioned artifact, and `--baseline` gates CI on
  >0.5pp regressions. `--commit/--embedder/--storage-report/--notes`
  attach the provenance block required of committed baselines in
  `eval/baselines/` (R0.4); `.github/workflows/eval-gate.yml` runs the
  ci-profile eval on retrieval-affecting PRs against `CURRENT_BASELINE`.
  See `docs/redesign/eval-harness.md`
- `crates/ragnarok-server` — Axum REST + `/ws/v1/events` + document stream.
  **Multi-user auth** (`auth.rs`): Argon2 password hashes, opaque session
  tokens (`Authorization: Bearer` or `?token=` for WS/iframes),
  `SessionAuth`/`AdminAuth` extractors for both `AppState` and `ChatState`
  routers. First boot seeds `admin` (password from
  `RAGNAROK_ADMIN_PASSWORD`, else a generated one printed once to stderr).
  **Scoped search** (`ragnarok-core/scope.rs` + `ragnarok-store/scope.rs`):
  `ScopeFilter` = `include`/`exclude` trees of `ScopeExpr` (`any`/`all`/`not`
  + predicates: `docIds`, `sourceIds/Names/Paths`, `path`, `docTypes`,
  `emailFolder/From/To/Subject`; glob semantics, full match). Stored filters
  live in `filters` (owner or global); `grants` map users → filters with
  `allow`/`deny` mode. `effective_scope(user_id)` resolves grants into a
  `Permitted` doc-id set (allow = union, deny = union, deny applied last);
  **no grants = unrestricted**, admins bypass. Every request scope is
  intersected with the grant scope — callers narrow, never widen. The doc-id
  set becomes a qdrant payload filter (`doc_id` match_any) plus a
  post-enrichment `perm.allows` check. Document streaming answers **404**
  for out-of-scope ids (no existence leak). Admin API: `admin.rs` —
  users CRUD + `grants` matrix + filter CRUD (`/api/v1/filters*` user-facing
  list/create-own, `/api/v1/admin/*` admin-only, 401 vs 403 distinguished).
  `/api/v1/chat/*` LLM agent (`agent.rs`): OpenAI-compatible streaming
  client (reqwest), in-process tool dispatch (`search`, `read_document`,
  `list_documents`, `list_sources`, `system_stats`, `todo_read/write`,
  `task_done`), step budget, context compaction at 75%, `pending_state`
  parking. `chat.rs` carries the SSE surface: run-claim with 15 min steal
  window, attach-with-replay live map, `stop` (cancel flag, polled between
  steps/tools/mid-stream), `steer` (queue drained at step boundary),
  `continue` (resumes parked context). `GET/PUT /api/v1/chat/settings`
  configures the provider (apiKey never leaves the server — masked …last4).
  Admin probes: `GET /api/v1/chat/settings/models?baseUrl=&apiKey=` lists
  `GET {base}/models` ids, `POST /api/v1/chat/settings/test` runs a real
  minimal completion — both accept unsaved overrides and fall back to the
  stored row.
  Document browser: `GET /api/v1/documents` (params `source`, `type`, `q`,
  `sort` ∈ path|indexed_at|modified|size|doc_type, `dir`, `limit` ≤200,
  `offset`) returns `{items, total}` — scope-filtered like search, `total`
  is the post-scope count. `GET /documents/{id}/chunks` lists chunk text,
  page/bbox/line_range/token_count (out-of-scope → 404). Admin mutations:
  `DELETE /documents/{id}` drops doc + vectors (a still-existing file is
  re-picked by the next scan/watch cycle), `POST /documents/{id}/reindex`
  re-parses now — blob-backed docs (IMAP) re-parse the stored source, FS
  docs re-read disk, remote docs rebuild a `RemoteDoc` and re-fetch.
  Inference provisioning: `GET/PUT /api/v1/inference` (admin) reports
  `{backend, onnxCompiled, model}` and persists a backend switch to the
  config file (`needsRestart` — embeddings are model-bound, no hot-swap).
  `inference.backend` defaults to `auto`: `main.rs::resolve_backend`
  picks ONNX when the binary has the feature AND the model is already
  provisioned, hashing otherwise (no implicit download on boot); the
  resolved concrete backend is what `AppState` reports — `auto` never
  reaches the UI and `needsRestart` compares effective backends.
  `POST /api/v1/admin/restart` re-execs the daemon binary (spawn
  `/proc/self/exe` with the same args/env, then graceful shutdown) —
  `serve()` retries `AddrInUse` for 15 s so the child can take the port.
  Setup wizard: `GET /api/v1/setup` reports `{done, backend,
  onnxCompiled, model, staleDocs, sources, llmConfigured}` (backend is
  always concrete), `POST /api/v1/setup/done` persists the flag in
  `runtime_settings`; the Angular `/setup` wizard (admin) walks engine
  download → restart → stale reindex → first source → optional LLM and
  is where the hashing→onnx transition happens — users never see a
  backend choice anywhere.
  `POST /api/v1/inference/model/download` (optional `{"model": id}` body)
  spawns the provisioner. **Model registry** (`ragnarok-inference/src/
  models.rs`): curated `MODELS` specs — id, HF mirror base URL, file
  manifest, `dense_dim`, `max_seq`, pooling (CLS/mean), `token_type_ids`
  need, `query_prefix`/`document_prefix` (E5-style), languages. Ships
  `bge-m3` (1024d, default), `bge-small/base-en-v1.5`, `multilingual-
  e5-small/base`, `paraphrase-multilingual-MiniLM-L12-v2`, `all-MiniLM-
  L6-v2` — all Xenova-quantized exports. `inference.model` selects one;
  each model lives in `data_dir/models/{id}/` and downloads
  independently (`Provisioner::for_model`; `size=0` entries are
  unpinned — stream → `.part` → atomic rename, reject empty, let ONNX
  reject corrupt). `PUT /api/v1/inference` accepts `{model}` — validates
  against the registry, persists, returns `needsRestart` (never
  hot-swap: dims/vector space change). `GET /inference` reports
  `modelId`, `denseDim`, and `models[]` with per-model provisioning
  state + `active` flag; UI Embedding tab has the picker. The store
  persists `vector_dim` on create and `SearchEngine::open` rejects a
  mismatch with a "reindex required" error — model switches need a
  `reindex` (docs carry `metadata.embedder` = spec id, so
  `only_stale` catches them). `provision.rs` also downloads the pinned
  `BAAI/bge-m3` `onnx/` export (external-data `model.onnx`+
  `model.onnx_data`+`Constant_7_attr__value`+`tokenizer.json`) into
  `data_dir/models/bge-m3/` — streamed to `.part`, SHA-256 for LFS
  files, git-blob SHA-1 for small ones, atomic rename, progress over
  `TelemetryEvent::ModelDownload` + `/inference` status. Config knobs:
  `inference.model_url` (mirror base), `model_sha256` (pin override),
  `auto_provision` (auto-download on `backend=onnx` startup).
  `onnx.rs` (`OnnxEmbedder`) is spec-driven: inputs are fed by name
  (`token_type_ids` only when the graph asks for it), outputs resolve
  dynamically (`sentence_embedding`/`dense_vecs`, else
  `last_hidden_state`/`token_embeddings` → spec pooling for dense +
  native hidden-width rows for late interaction — no resampling, #60),
  `embed_batch` pads to max seq and runs ONE forward for the batch,
  query/doc prefixing rides on the text. ORT env is a process singleton
  (`ep::environment()` — embedder and reranker share it, a second
  `ort::init().build()` errors). `inference.provider`: `auto` (GPU EPs
  fail-silently → CPU), `cpu`, or explicit `webgpu`/`vulkan`/`coreml`
  (error on failure). `gpu_probe.rs` (ash, dlopens libvulkan) reads the
  largest real GPU's `DEVICE_LOCAL` heap budget — `auto` boots straight
  to CPU when `model_bytes*2 > budget` (graph + workspace can't fit)
  or a `gpu_dead` marker exists; explicit providers bypass both checks.
  GPU self-healing in `onnx.rs`: on device-loss/OOM
  (`is_device_loss` — never shape errors) the session rebuilds once on
  the same provider with a halved seq cap; a second loss marks the GPU
  dead (`GpuState::Dead`), rebuilds on CPU, and the reason is persisted
  as the `gpu_dead` meta setting — later boots in `auto` mode start on
  CPU directly (explicit providers ignore the marker). The live EP and
  reason surface via `Embedder::provider_label`/`gpu_dead` → pool →
  pipeline → `GET /inference` (`provider`, `gpuDead`) → Embedding tab.
  Rerank stage: `rerank.rs` cross-encodes (query, doc) pairs of the top
  `rerank_top` fused candidates (request field, default 20, 0 = off);
  `Reranker` trait + deterministic `LexicalReranker` for tests +
  `OnnxReranker` (bge-reranker-base int8, `Provisioner::for_reranker`
  downloads ~280 MB pinned `Xenova/bge-reranker-base` into
  `models/bge-reranker/`). `inference.rerank` + `reranker_dir/url/sha256`
  gate it; PUT /inference accepts `{backend?, rerank?}`;
  `POST /inference/reranker/download` mirrors the model endpoint.
  Failed/disabled rerank falls back to hybrid order.
  API keys (headless clients): `POST /api/v1/apikeys` (admin) mints a
  `ragk_…` token bound to a user + optional `scope` JSON — the raw key is
  returned once, only its SHA-256 hash (`api_keys.key_hash`) is stored.
  `GET`/`DELETE` list/revoke. Auth: `SessionAuth` is a 2-tuple —
  `.0` the resolved user, `.1` the key's scope JSON (`None` for
  sessions); `effective_search_scope(meta, user, key_scope, filter_id,
  inline)` intersects `grants AND key AND filter AND inline`, chat's
  `thread_perm` narrows by the key scope too. Keys never widen, and a
  disabled bound user makes them dead like expired sessions.
- `crates/ragnarok-ui` — `rust-embed`-bundled Angular 22 SPA (source:
  `frontend/`, built bundle committed to `assets/` because rust-embed
  embeds at compile time — rebuild the bundle before `cargo build`)
- `src/main.rs` — `ragnarok` CLI: `serve`, `index`, `sources`, `search`

## Frontend (`crates/ragnarok-ui/frontend`)

```bash
npm install            # once
npm run icons          # regenerate subset icon font + src/rag-icons.css
                       # (edit ICONS in scripts/build-icons.mjs first)
npx ng build           # production bundle → ../assets/ (committed!)
npx ng test --watch=false   # Vitest unit tests (jsdom)
# CI enforces the committed bundle matches source (git diff after build)
# and runs scripts/check-docs-consistency.py for stale docs/asset claims.
```

Angular 22 + TypeScript ~6.0, standalone components + signals.
Icons: subsetted Bootstrap-Icons font (`public/fonts/rag-icons.woff2`,
~7 kB) with generated `.ri ri-*` classes — no icon lib, no inline SVGs.
Auth: `auth.service` (token in localStorage, `/me` restore),
`authInterceptor` (Bearer header + 401 → `/login`), `authGuard`/`adminGuard`.
Login page is the only public route. `chat.service.streamFetch` and the WS
(`?token=`) attach tokens manually — `fetch`/WebSocket bypass interceptors.
Filter UI at `/filters` (JSON editor with presets, admin "global" flag),
grant matrix + user admin at `/admin`, filter selector + inline scope JSON
in search. `/settings` (admin) is a tabbed hub: **LLM-Provider** (18
OpenAI-compatible presets, masked-key field, model picker via
`/settings/models`, live `/settings/test`, effort select matching
`apply_thinking_mode`), **Quellen** (embedded `rag-sources`),
**Monitoring** (embedded `rag-stats`). WS frames are serde-tagged
`{"event":"stats",…}` with fields flattened — read `ev.event`, not `type`.
`/documents` (all users, scope-filtered) is the inventory browser: path/type/
source filters + sort + pagination, expandable chunk rows, admin-only
reindex/delete buttons, filename links into `/doc/:id`. `/settings` also
has an **Embedding** tab: engine status (Hashing vs BGE-M3/ONNX —
status only, no backend selector), model state, live download progress,
rerank toggle and provider/GPU-fallback info. The `/setup` route is the
first-run wizard (adminGuard): login redirects admins there while
`setup.done` is unset, and the nav links to it as "Einrichtung".
`/doc/:id` viewer: PDFs render via `pdfjs-dist` on `<canvas>` (lazy chunk,
worker served from the bundle root) so chunk bounding boxes overlay —
`?page=N&bbox=x0,y0,x1,y1` (page 1-based, bbox normalized 0..1 top-left,
the parser already flips PDF y-up → y-down). Search hits and per-chunk ⧉
links carry both params; page/chunk values elsewhere stay **0-based**.
Non-PDF types keep the sandboxed `<iframe>` stream. The component
subscribes to `paramMap` (Angular reuses it across `/doc/:id` switches —
a snapshot keeps showing the first doc).
Chat uses `fetch`/ReadableStream SSE parsing (partial chunks, LF/CRLF/CR,
keep-alives, unterminated final frame) — mirrors RiskMaster's protocol
(`data: {json}\n\n`). Events: `token`, `reasoning`, `status`, `citation`,
`tool_call`, `tool_result`, `todos`, `steered`, `compacted`,
`awaiting_continue`, `done`, `error`. Composer switches to
Lenken/Stop while a run is in flight; `awaiting_continue` arms the
"Fortsetzen" bar; the ⚙ panel edits global provider settings.

Completion is explicit: a run only ends in `done` after the model calls
`task_done`. Ending a step without it parks the context in
`chat_threads.pending_state` and emits `awaiting_continue` — the step
budget and user stops use the same park/resume mechanics.

## Commands

```bash
cargo build --workspace            # build
cargo test --workspace             # all tests
cargo clippy --workspace --all-targets
cargo fmt --all
cargo llvm-cov --workspace --summary-only   # coverage (~88% lines / ~90% regions)

# memory cap is required for full test/coverage runs on this machine
systemd-run --user --scope -p MemoryMax=8G cargo test --workspace

# frontend unit tests (Vitest + jsdom, TestBed-capable)
cd crates/ragnarok-ui/frontend && npx ng test --watch=false

# browser E2E smoke (opt-in — needs target/debug/ragnarok built first,
# spawns its own daemon on :7980 with a throwaway data dir)
cd crates/ragnarok-ui/frontend && npx playwright test
# PW_CHROME_PATH=/usr/bin/chromium overrides the Chrome binary

# compose stack (postgres+qdrant+ragnarok) / deps-only for local dev
# (see docs/deployment.md)
docker compose up -d --build
docker compose -f docker-compose.yml -f compose.dev.yml up -d postgres qdrant
```

## CLI

```bash
cargo run -- serve --config ragnarok.toml        # daemon on configured bind
cargo run -- index /path --data-dir ./data       # one-shot index
cargo run -- digest /path --data-dir ./data      # ingest a source once (auto-detects maildir via new/cur/tmp; --kind fs|maildir)
cargo run -- benchmark --data-dir ./data          # per-model chunks/min on synthetic emails (--download fetches all, --models a,b, --provider auto|cpu|…, --secs N); auto probes the Vulkan heap and runs each model on GPU only when it fits
cargo run -- sources --data-dir ./data           # list sources
cargo run -- search "query" --data-dir ./data    # hybrid search
cargo run -- mcp                                 # MCP stdio proxy (env: RAGNAROK_API, RAGNAROK_TOKEN)
cargo run -- storage-report [--json] [--out f]  # per-mechanism storage report (R0.1): pg table sizes, qdrant estimate, corpus stats; JSON schema versioned for R0.4 baselines
```

## MCP (AI-agent interface)

`crates/ragnarok-server/src/mcp.rs` implements the MCP tool surface as
newline/batch JSON-RPC 2.0. Two entry points:

- **HTTP**: `POST /api/mcp`, `Authorization: Bearer <session|ragk_…>`,
  single or batch body; notification-only bodies get `202 Accepted`.
- **stdio**: `ragnarok mcp` proxies stdin lines → `POST $RAGNAROK_API/api/mcp`
  with `Bearer $RAGNAROK_TOKEN` (for Claude Desktop / Cursor).

Tools (all read-only): `search`, `read_document`, `list_documents`,
`list_sources`, `list_filters`, `system_stats`. Per-call scope =
`user grants ∧ API-key scope ∧ optional args.filterId` via
`routes::effective_search_scope` — a key can only narrow, never widen.
Tool failures surface as MCP `isError` content; transport problems as
JSON-RPC errors (`-32700/-32600/-32601/-32602`).

Claude Desktop config:

```json
{"mcpServers": {"ragnarok": {"command": "/path/to/ragnarok", "args": ["mcp"],
  "env": {"RAGNAROK_API": "http://127.0.0.1:7901",
          "RAGNAROK_TOKEN": "ragk_…"}}}}
```

Config file: `--config` TOML (see `ragnarok-core` `Config`); defaults are
sensible. Data dir defaults to `./data` (db + snapshots). Config structs
and `SourceConfig` reject unknown keys — typos like `[storage] data_dir`
or `crawl = true` fail at load instead of being silently ignored.

## Hard requirements

- IMAP is **strictly read-only**: `EXAMINE` + `UID FETCH … BODY.PEEK[]`,
  never `SELECT`/`STORE`/`DELETE`/`EXPUNGE`/etc. A protocol-audit test
  (`imap.rs`, `pipeline.rs`) asserts this on a real socket.
- RAM budget: `min(total*0.70, available-2GiB)`; soft limit 75%, hard 90%
  (ingestion blocks on a semaphore).
- PDF parser is a custom `lopdf` content-stream state machine producing
  normalized top-left-origin bounding boxes for the viewer overlay.
- OCR (`parsers/ocr.rs`, `[crawler.ocr]`): `image/*` extensions and PDFs
  with < `pdf_text_threshold` (32) extractable chars go through
  tesseract (`stdin→stdout tsv`); scan-PDF pages are rasterized by
  `pdftoppm -png -r {dpi}` into a tempdir first. TSV word rows are
  grouped into line blocks carrying **real normalized bboxes**, so the
  viewer overlay works on scans. Subprocesses get `timeout_secs` and are
  killed on overrun; `max_pages` caps scan rasterization. Set
  `enabled=false` to disable (images then land in `Unsupported`).
- The qdrant server is a hard dependency since S5: `[storage.qdrant]`
  (`url` gRPC endpoint, default `http://127.0.0.1:6334`, env override
  `RAGNAROK_QDRANT_URL`; `collection`, default `chunks`). `VectorEngine::open`
  creates the collection when absent and refuses a dense-dim mismatch —
  same "reindex required" contract as the `vector_dim` metadata check.
- The LLM API key in `chat_settings` is server-side only: GET responses
  return a `…last4` mask, an empty `apiKey` on PUT keeps the stored one.
- Every API surface enforces scope: `/search`, document stream, chat agent
  tools (`search`/`read_document`/`list_documents` carry `RunParams.perm`).
  A stored `filterId` must be owned/global/granted — foreign ids are 403.
- Remote sources never persist original bytes: indexed text comes from
  API/OCR/feed summaries or a one-shot fetch; `blob`/`fs` lookups miss by
  design, so streaming must go through `fetch_for_record`. Credentials
  always come from env vars (`token_env`, `password_env`) — never stored.
  `POST /api/v1/sources/{id}/rescan` spawns a cycle for every source kind
  except `imap` (which polls on its own loop → 400).
- Runtime settings (`GET/PUT /api/v1/settings/runtime`, admin-gated):
  `RuntimeConfig` covers chunker bounds, `max_file_bytes`, OCR
  enable/lang and backpressure soft/hard/permits. Persisted as the
  `runtime` JSON blob in `runtime_settings` (kv table) and applied at
  boot in `main.rs` — beats `config.toml`. `IngestPipeline` holds the
  live knobs (`RwLock<ChunkerConfig>`, `AtomicU64`, parser-registry
  swap on OCR toggle); `BackpressureController::update_config` swaps
  `ResourceConfig` and re-targets the semaphore. Per-source poll
  intervals: `POST /sources/{id}/poll {secs≥30}` writes `config_json`
  AND sets `pipeline.poll_overrides` — remote/imap loops re-read it
  every cycle. `file_system` correctly rejects (watch, not poll).
- `cargo-llvm-cov` line coverage ~88% / ~90% regions. The agent loop is
  covered by a scripted mock OpenAI server in `ragnarok-server/src/lib.rs`
  (tool calls, parallel calls, dedup, stop/steer/continue, provider
  failure, empty-step nudge, thread delete, settings round-trip).

## Metrics

`GET /metrics` (bearer-auth, Prometheus exposition v0.0.4) in
`crates/ragnarok-server/src/metrics.rs` — hand-rolled format builder with
label escaping. Gauges: `ragnarok_indexed_{documents,chunks}`,
`queue_depth`, `files_per_sec`, `process_rss_bytes`, `budget_bytes`,
`ram_{used,available}_bytes`, `cpu_percent`, `thread_count`, `pressure`,
`uptime_secs`, `qdrant_up` (health_check probe), and on the postgres
backend `pg_pool_{size,available,waiting,max_size}`; per-source
`ragnarok_source_files{source,name,type,state}`
with state ∈ indexed/total/error.

Backups (S8): `POST /api/v1/admin/backup` writes
`ragnarok-backup-<ts>.pgdump.gz` — gzip-JSONL dump of every user table
in one repeatable-read txn (`ragnarok-store/src/pgbackup.rs`, `to_jsonb`
rows → `jsonb_populate_recordset` restore, FK-ordered, identity
sequences reset, manifest row-count verification) — into
`<data_dir>/backups/`. Restore: `ragnarok restore-backup <file> [--yes]`
— live logical restore, daemon stopped; vectors are never backed up
(reindex after).

## Audit log

`audit_log` (postgres) records security-relevant actions with
`actor`/`actor_kind` (`session`/`apikey`/`admin`/`anonymous`), `action`,
`target`, `detail` — emitted at login ok/fail, search, document
delete/reindex, source add/delete/poll, api-key create/delete, runtime
settings and the global reindex. `GET /api/v1/audit` (admin) supports
`action`/`actor` filters + pagination; retention keeps the newest 10k rows.

## Attachment ingestion

EML attachments and `.zip` members ingest as **child documents** at
deterministic paths `{parent}#att:{filename}` — same dedup rules as
top-level docs (unchanged content hash → skip). Depth cap is 1 (a
`#att:` path never spawns children), per-member cap is
`max_file_bytes` (archives additionally cap at 64 MB/member). The inner
extension picks the DocType; unsupported members skip individually.
Children carry `metadata.parent`/`container`/`attachment_idx` and die
with the parent (path-prefix cascade in `engine.delete_document`).

## mbox splitting (R3.8)

`.mbox` is a container of RFC-822 messages, not a single message —
`mail-parser` alone would index only the first. Top-level `.mbox`
(fs path, virtual/blob, remote sources) fans out in
`pipeline::ingest_mbox`: the file becomes a manifest doc at its own
path (`metadata.container="mbox"`, `mbox_messages`, one
subject/from/date line per message, capped at 500) and each message
ingests as `{file}#msg:{n}` — dedup-eligible email docs whose own
attachments become `{file}#msg:{n}#att:{name}` grandchildren.
`mbox::split` cuts on `From ` envelope lines and restores `>From`
escapes; indices are From-line ordinals so mid-file deletions
renumber (positional identity, same tradeoff as `#att:` names) and
the ingest sweep drops `#msg:` children beyond the current count.
An `.mbox` with no `From ` lines falls back to ordinary single-doc
parse; an `.mbox` *attachment* is skipped with a warning — splitting
is top-level only. `#msg:` children own no bytes: streaming and
reindex resolve them lazily through the container
(`routes::member_bytes`), they cascade-delete with the parent
(`#msg:` prefix alongside `#att:`), and remote sweeps keep them via
root-path matching.

## Retrieval redesign (active)

The v3 storage/retrieval redesign is a GitHub issue series:
epics [#41](https://github.com/ulikoehler/RAGnarok/issues/41)–[#46](https://github.com/ulikoehler/RAGnarok/issues/46)
with tickets #1–#48. **Done:** epic S (postgres+qdrant storage),
R0 (measurement harness), R1 (BM25 hybrid — sparse+fulltext flavors,
weighted RRF, IDF refresh; closeout `docs/redesign/closeouts/
R1-bm25-hybrid.md`), R2 (configurable multitoken
representation — closeout `docs/redesign/closeouts/R2-multivec.md`),
R4 rollout (unified staleness framework, deprecation inventory,
fresh-install + disaster drills, deployment guide —
`docs/redesign/{drill,rollback,breaking-changes}.md`,
`docs/deployment.md`). **Shipped:** R3 email
quote dedup (#28–#34, #48 landed — R3.6 measurements in
`docs/redesign/verification/R3-dedup-measurements.md`, R3.7 closeout in
`docs/redesign/closeouts/R3-email-dedup.md`, mbox splitting in
`crates/ragnarok-crawler/src/mbox.rs`); audit follow-ups #60–#70
addressed in the verification/consistency pass
(`docs/redesign/verification/R67-verification-gaps.md`,
`docs/redesign/spikes/R3-scope-dedup-semantics.md`). **Series closeout:**
`docs/redesign/closeouts/SERIES.md` — final grading report pending
maintainer sign-off on #40.
R4 detail: `staleness.rs` in
store: per-doc `mv_fp`/`embedder`/`dedup.fp` (+ legacy `dedup.scheme`)
stamps vs live probe; the multivec fingerprint includes the token-row
representation version (`native_token_rows_v1`, #60); the dedup
fingerprint covers enabled + all quote/inline-context knobs (#66);
`GET /api/v1/admin/staleness`, `only_stale` reindex consumes the same
classification, reindex bypasses content-hash dedupe, operator matrix
in `docs/deployment.md`. Boot-fatal `vector_dim`/`bm25_flavor_active`
locks are cleared by `ragnarok reset-index-locks [--yes]
[--keep-collection]` (#65), which drops the qdrant collection too;
boot errors name that command. R3.4/#64: owner modification releases
ownership with the same carrier-enqueue propagation as deletion;
`dedup_audit` reports `danglingRefs`; `dedup_heal` re-enqueues live
carriers for dangling refs idempotently.
R2 detail: embedder contract v2 `EmbeddingOutput{dense,
tokens: Option<TokenEmbeddings>}`, token selection (R2.3) and qdrant
`colbert` multivec storage at turbo4/max_sim (R2.4) and query-side
MaxSim rescore (R2.5) all gated by `[multivec] enabled` (default off;
remote backend + enabled is refused at boot). Rescore: one filtered
`colbert` query over the fused window (`has_id` + scope filter,
window = `limit*rescore_factor` floor `rescore_min`), blended as
`(1-w)·rrf_norm + w·maxsim_norm` — `weight` is the config default,
`colbert_weight` on the search request overrides it per request
(`0` = off, skips the extra query). R2.6 adaptive policy:
`row_budget` is a CAP — per-chunk rows =
`clamp(tokens·budget_ratio_percent/100, min_rows, row_budget)`
(defaults 25/8/64); `[multivec.doc_types]` enables/disables row
production per doc type (embed-time — disabled types emit no token
rows at all; shipped default enables every type — the R2.6 golden
A/B showed disabling `code` loses more quality than it saves); the index-time policy
fingerprint persists to `runtime_settings.multivec_index_fp` and a
mismatched boot logs a warning; `chunks.colbert_rows` (schema v3)
feeds the rows-per-chunk avg/p95 section of `storage-report` and the
eval artifact's `multivec_rows` field.
Ratified
decisions in `docs/redesign/PG0-storage-architecture-decision.md`
(owner locked: compose-first deployment, qdrant server, user-selectable
BM25 flavors defaulting to sparse-vector, fresh-install-only deployment (no migration tool — no productive v1 instances)). `docs/redesign/README.md` indexes the analysis/design documents
— read it plus the relevant epic before touching `ragnarok-store`, the
embedder contract, or the email parser.
