# Storage Architecture Decision Memo — replacing SQLite (and what else)

**Status:** RATIFIED — owner decisions received (D1 hybrid compose-first
+ embedded-spawn dev/test; D2 qdrant server, no pgvector; D3 user-selectable
BM25 flavors, default sparse-vector with IDF-refresh reindex call;
D4/D5 as recommended; D6 **REVISED** — fresh-install only, no migration tool). This memo is now
the architecture preamble of the series. **The implementation-facing
tickets live in GitHub issues** — epics [#41](https://github.com/ulikoehler/RAGnarok/issues/41)–[#46](https://github.com/ulikoehler/RAGnarok/issues/46),
tickets #1–#40.

**Driver:** owner's directive — SQLite is out; replacement may be
Postgres, another database, or a combination, chosen on merit.

---

> **REVISED (post-ratification):** no productive v1 deployments exist —
> fresh-install only, migration tool cancelled (GitHub #7 closed). All references
> to the migration tool in this memo and the series are void; R4 epic re-scoped to
> fresh-install drill + deployment guide.

## 1. What is actually being decided

The current system has **four storage jobs**, today split across two
embedded stores:

| Job | Today | Scaling pain |
|---|---|---|
| System of record — documents, chunk text, users, sessions, grants, filters, chat state, audit, IMAP state, sources | SQLite (`ragnarok.db`, one mutex'd connection) | single-writer serialization of ingestion vs chat vs search enrichment; no concurrent writers, ever |
| Lexical retrieval (BM25-ish) | SQLite FTS5 | same writer bottleneck + no real multilingual stemming |
| Dense vector ANN | qdrant-edge embedded shard | embedded shard is single-process, single-writer — fine per se, but locked to the daemon machine |
| Multi-token (ColBERT) rows | qdrant-edge multivector, uncompressed | the 80%-of-storage problem from the original redesign |

So "SQLite doesn't scale" decomposes into **two independent questions**:

1. what replaces the *system of record* (the job SQLite actually does), and
2. what does *retrieval* (lexical + dense + multivector) — which SQLite
   was never really doing anyway (FTS5 aside, the shard does it).

That decomposition is what makes a combination architecture not only
acceptable but natural — and it preserves the system's existing shape:
**the architecture today is already a two-tier split** (metadata db +
derived vector store, the latter rebuildable from the former). The
redesign can upgrade both tiers without inventing a new shape.

## 2. Technology survey, compressed to what matters

Verified facts (December 2026), not memory:

**PostgreSQL 16/17** — the obvious system-of-record candidate:
MVCC concurrent writers, JSONB (metadata becomes genuinely
queryable/indexable — today's `metadata_json` is a dumb TEXT column),
mature ops ecosystem. Built-in FTS (`tsvector`/`ts_rank`) is **not
BM25** — it's tf/cover-density ranking — but has **built-in Snowball
dictionaries for German**, which neither FTS5 nor most alternatives
give you for free. Extensions: `pgvector` (dense ANN: fp32 to 2000d,
fp16 to 4000d indexable, binary quantization, HNSW — but **no
multi-vector type at all**); `pg_search`/ParadeDB (real BM25 via
Tantivy, but **AGPL-3.0**, needs `shared_preload_libraries` pre-pg17,
and is absent from most managed Postgres — Neon is literally removing
it in December 2026).

**Qdrant server** (Apache-2.0, Rust, single container/binary) — the
embedded shard's full sibling, and the landscape-changer:
- **native multi-vectors since 1.10** with MaxSim composable inside
  one Query API call (prefetch → rescore pipelines server-side)
- **multivector quantization is first-class**: scalar int8 historically,
  and as of 1.19 `turbo4` — 4-bit storage, 8× compression, *designed
  for multivector cost*, with published independent benchmarks
  (NDCG@20 −0.4%, recall@20 −0.6%, p50 latency +4% vs fp32)
- **BM25 built-in**, two flavors: (i) full-text index *with scoring* on
  payload text — real BM25, dynamic average-doc-length, plus
  tokenization/stemming/stopword config per language (Snowball); (ii)
  `qdrant/bm25` sparse-vector inference server-side
- payload indexing + filtering is mature — the `doc_id` scope pushdown
  the redesign needs is the tool's home turf
- memmap-native storage model — RAM commitment is explicit and small,
  which matches this project's RAM-budget governance philosophy in a
  way Postgres shared_buffers never will
- hybrid prefetch + RRF fusion + multivector rescore can execute **in
  one server-side query** — potentially absorbing a chunk of the search
  pipeline's orchestration code

**Rejected without deep evaluation** (reasons recorded):
Elasticsearch/OpenSearch (JVM operational mass, wrong deployment class
for this product), Milvus/Weaviate/Vespa (same, distributed-systems
machinery for a single-node problem), LanceDB-embedded (interesting
but re-embeds the single-writer problem the user is leaving SQLite
for, Rust embedded maturity uneven), Meilisearch (server search
engine, not a vector+document store combo), SurrealDB et al. (immature
at this exact intersection), keeping any SQLite (owner constraint).

## 3. The candidate architectures

### A. Postgres maximal consolidation
postgres = system of record + pgvector (dense) + pg_search or tsvector
(BM25) + multivector rows as `bytea` tables or the file sidecar.
*One system to run.* But: pgvector has **no multivector type** — the
single biggest storage problem in the redesign stays home-grown; HNSW
performance/memory residency in shared_buffers is operationally awkward
at corpus scale; pg_search is AGPL and deployment-constrained, tsvector
isn't real BM25. Consolidation purity is paid for with exactly the
quality compromises the redesign is trying to eliminate.

### B. Postgres + Qdrant server (recommended)
postgres = system of record (everything relational incl. chunk text,
quote registry, multivec bookkeeping, users, chat). Qdrant server =
all retrieval: dense HNSW + BM25 + multivectors. *Two systems, each
best-in-class at its job — and the same two-tier shape the system
already has* (SQLite+edge-shard → postgres+qdrant-server). Qdrant is
derived/rebuildable state; postgres is the truth. License-clean
(Apache-2.0 + PostgreSQL license). Cost: two services to deploy,
backup, and keep consistent.

### C. Qdrant server + minimal relational layer
Qdrant absorbs even more (it's not a document database — chat state,
auth, grants don't belong there). Rejected: relational work is real
and postgres does it; this direction is architecture astronautics in
reverse.

## 4. The decisions, in dependency order

### ◆ D1 — Deployment topology (OWNER — product positioning)

The embedded single-binary era ends with SQLite regardless of anything
else; the question is what replaces it.

- **D1a. Compose-first** — `docker compose` ships `ragnarok` +
  `postgres` + `qdrant`; bare-metal installs point the daemon at
  endpoints in `config.toml` (`[storage.postgres] url=…`,
  `[storage.qdrant] url=…`). Setup wizard gains a connection check.
  *Recommended as the primary production shape.*
- **D1b. Appliance-spawn** — the daemon spawns postgres (via
  `postgresql_embedded` — real crate, downloads/bundles binaries,
  ephemeral ports) and qdrant (single static binary) as children.
  Preserves one-command deployment at large cost: ~150 MB+ of binaries
  per platform, `pg_upgrade` migration paths on version bumps,
  crash-supervision logic, license-compatible but distribution-heavy.
  *Not recommended for production; but note — this machinery is exactly
  what the test suite wants anyway (D7), so it will exist.*
- **D1c.** D1a production + D1b strictly as dev/test convenience.
  **Recommendation: D1c.**

### ◆ D2 — Retrieval engine: Qdrant server vs pgvector (OWNER ratifies)

**Recommendation: Qdrant server**, and it's not close on the merits
that matter to *this* redesign: native multivectors with compression
(the 80%-of-storage problem gets attacked by the database itself:
8× from turbo4 before any row-budget tuning), BM25 in the same system,
memmap RAM behavior, same-vendor migration path from the embedded
shard. pgvector's one argument is consolidation — but consolidation
was never actually available at full quality, because pgvector has no
multivector answer. Where I hold the honest uncertainty: Qdrant means
a second stateful service forever; if you value one-system ops above
retrieval quality/features, that's a legitimate call — but say it
knowing the multivector sidecar epic comes back in full.

### D3 — BM25 implementation detail (technical, spike-decided)

Inside the Qdrant-server answer there are two flavors plus an
outsider, and the trade is real:

- **D3-i. Qdrant full-text index with scoring on payload text** —
  real BM25, dynamic corpus statistics, per-language stemmer config
  (German covered). Cost: **chunk text must live in the Qdrant
  payload** — duplicating ~2–4 KiB/chunk that's already in postgres
  for hit display. Storage amplification of raw text: 2× (memmap'd,
  cold). 
- **D3-ii. `qdrant/bm25` sparse-vector inference** — no payload text
  needed (sparse vectors are small), but IDF is baked at write time
  and goes stale as the corpus grows — needs periodic refresh
  passdesign; also defaults to English stemming unless configured.
- **D3-iii. Postgres tsvector/ts_rank as the lexical channel** — text
  stored exactly once (it's there anyway), German stemming built-in,
  but *not BM25* — quality delta is a measurement question, not a
  fatalist one: on 256–512-token chunks, length normalization matters
  less than on documents. If the delta is noise on the golden set,
  this is the zero-duplication boring winner.

**Decision procedure (already the R1.1 spike's job, reframed):**
golden-set recall slice + storage measurement per variant. My prior:
D3-i wins on quality, D3-iii is the value pick, D3-ii is dominated and
likely eliminated early.

### D4 — Retrieval fusion location (technical)

Qdrant's Query API can do prefetch(dense) + prefetch(BM25) + RRF +
multivector-rescore in a single server round-trip. Tempting — but the
ragnarok pipeline layers rerank/MMR/exact-boost/scope-enrichment on
top, and fusion weights are meant to be hot-tunable per request.
**Recommendation: use server-side fusion for the candidate stage but
keep scoring/blending ownership application-side initially** — measure
whether server-side prefetch+RRF matches the hand-rolled pipeline on
the golden set before deleting anything. This is a sub-decision inside
the R1 rework, not a fork of the architecture.

### ◆ D5 — What postgres is shaped like (mostly technical, one owner input)

- driver: `tokio-postgres` + `deadpool-postgres` — matches the
  codebase's hand-rolled culture; sqlx's compile-time query checking
  wants a live database at build time (CI friction) — rejected.
- **the async blast radius is the real cost**: `MetadataDb` is
  currently synchronous-with-mutex (40 `conn.lock` sites in
  `metadata.rs` alone) with `spawn_blocking` wrappers; postgres makes
  every call genuinely async. Every method signature and every call
  site (engine, routes, agent, chat, pipeline, admin) changes.
  Mechanical but wide — the largest single refactor in the series.
- schema modernization rides along free: JSONB for metadata, real
  foreign keys, identity columns — and scope predicates on
  `emailFrom`/`emailSubject` become indexable JSONB expressions instead
  of JSON-text extraction.
- **◆ owner input**: connection model — single database+schema per
  installation (assumed; multi-tenant database-per-tenant is NOT
  proposed — confirm).

### ◆ D6 — Migration of existing installations (OWNER — support policy)

Non-derivable state exists and **cannot** be re-ingested: users,
password hashes, filters, grants, API-key hashes, chat threads, audit
log, saved searches, IMAP sync state (`uidvalidity`/uid cursors —
losing these means re-pulling entire mailboxes), sources, runtime
settings. Ergo a real migration tool is mandatory:

`ragnarok migrate-to-postgres --sqlite data/ragnarok.db --pg …` —
reads SQLite read-only (rusqlite stays as a *migration-only*
dependency), ETLs every table with idempotent upserts, verifies row
counts + spot checksums, writes a migration marker. Vectors/chunk
embeddings are NOT migrated — they're derived; the migration ends with
a reindex (which the redesign wants anyway). **Owner decision: is
in-place migration a hard requirement, or is "export config, fresh
install, re-sync" acceptable for your user base?** The latter halves
the ticket's size but is a support-policy call, not a technical one.

### D7 — Test/dev infrastructure (technical)

The suite currently boots tempfile-SQLite per test, hundreds of times.
Postgres-per-test needs `postgresql_embedded` (spawns real postgres on
ephemeral ports — this is where D1b's machinery pays for itself) plus
database-per-test or schema-per-test isolation, plus qdrant test
containers/binaries. Real cost: suite runtime and CI service
management. Non-optional — a storage rewrite without per-test
isolation is unverifiable. Sized into the storage epic honestly
(4–6 dev-days of it).

### D8 — Backup/operations story (technical)

Today: `VACUUM INTO` one file. After: `pg_dump` (or base backup) +
optionally Qdrant snapshots. Pleasant surprise available: **since
Qdrant is derived state, backups can be postgres-only** — restore =
postgres restore + reindex. Backup small and fast, restore slower.
Whether to also snapshot qdrant becomes a user-tunable tradeoff
(backup size/time vs restore time), not an architecture constraint.

### D9 — RAM/resource governance adaptation (technical)

The resource crate currently governs one process. Postgres
(shared_buffers — tune small, it's not the hot path) and Qdrant
(memmap + explicit cache config) live outside that budget. The
telemetry/pressure model needs to account for child/external processes
or explicitly document the budget as daemon-only. Small ticket, but
the honesty of the "privacy-first embedded appliance" story depends on
it not silently regressing.

### ◆ D10 — Version/pinning policy (OWNER rubber-stamp)

postgres 16+ (17 preferred), Qdrant ≥ 1.19 (turbo4 availability) —
pin minimums in docs and health-check at boot, refuse to boot on
incapable versions with a clear error rather than degrade silently
(project culture: fail loudly). Docker images pinned by digest in
compose.

## 5. Impact map — what this does to the existing ticket series

| Epic | Fate | Why |
|---|---|---|
| **new S — Storage transition** | **inserted, goes FIRST** | postgres adoption + qdrant-server adoption + test infra + packaging + migration tool. Every later ticket writes SQL or vector calls — doing this first avoids double work |
| R0 harness | survives, lightly rewritten | storage reporter now introspects `pg_relation_size` + Qdrant telemetry instead of dbstat/segment files — actually *easier*, both have size APIs |
| R1 BM25 hybrid | heavily rewritten | FTS5 track (R1.2) deleted entirely — was about to be built and thrown away, the sequencing save alone justifies deciding now. Becomes: D3 spike → qdrant-BM25 integration → sparse-hashing retirement (unchanged) → fusion tuning. Server-side fusion evaluation added |
| R2 multivector | **sidecar epic (R2.2) deleted** — biggest single effort saving in the series (~5–8 dev-days) | qdrant native multivectors + turbo4/int8 replace the hand-built store. Survives intact: adaptive row budgets, token-selection strategies, dim/config surface, mode-matrix measurement — *the configurability you asked for is unchanged; it configures database capability now instead of a custom file format* |
| R3 email dedup | ~95% unaffected | crawler-side design untouched; registry tables become postgres tables (simpler — concurrent writers now legal). Starts in parallel with storage transition once test infra exists |
| R4 rollout | roughly doubles | ~~sqlite→pg ETL~~ cancelled (fresh-install) + reindex-driven vector rebuild + compose packaging + ops docs |

Revised critical path: **S → (R0 adaptation ∥ R3 start) → R1 → R2 →
R4-closeout**. Effort delta vs the pre-postgres series: storage
transition adds ~15–25 dev-days; R2.2 deletion saves ~5–8; R1.2
avoidance saves ~4–5; net series grows by roughly a week or two of
ideal time but the ceiling of the result is substantially higher.

## 6. My recommendation summary

If you want the one-paragraph version to ratify or push back on:

**Postgres (16+) as system of record + Qdrant server (≥1.19) as the
entire retrieval engine — dense HNSW, BM25-on-payload-text (pending
the D3 spike), turbo4-compressed multivectors. Compose-first
deployment, embedded-spawn only for dev/test. Hard cutover with a real
sqlite→postgres migration tool; vectors rebuilt by reindex, never
migrated. The configurable multivector system and email dedup designs
survive unchanged in concept — the multivec substrate just becomes a
database feature instead of a custom file format, which is the
biggest effort saving in the series.**

## 7. What I need from you

1. **D1**: ratify compose-first (or argue for appliance-spawn production)
2. **D2**: ratify Qdrant server over pgvector-maximal-consolidation
3. **D6**: ~~is in-place sqlite→postgres migration a hard requirement,~~ **ANSWERED: no —
   fresh-install only (no productive v1 deployments exist)**,
   or is fresh-install acceptable?
4. **D5**: single-database-per-install assumption confirmed?
5. anything in section 2–4 you read differently — especially if you
   have production experience with any of these systems that
   contradicts the analysis; evidence beats my priors

After answers: I restructure the ticket series (new epic S + rewrites
of R0/R1/R2/R4) with the same level of detail as before.
