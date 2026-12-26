# Epic R4 — Migration, rollout & documentation

> **STATUS — design background, superseded as plan of record.** This
> document predates the postgres pivot (`PG0-storage-architecture-decision.md`).
> The implementation-facing ticket series now lives in **GitHub issues**
> — epic R4: [#46](https://github.com/ulikoehler/RAGnarok/issues/46), tickets #35–#40. Where this document conflicts with the GitHub tickets, the
> tickets win. Extended by the pivot (the sqlite→postgres ETL is now central
> — see ticket #7) but the rollout-discipline design remains valid.

The redesign touches the on-disk formats of every subsystem (shard
schema, multivec sidecar, SQLite tables, FTS layout) plus the config
surface. This epic owns the boring-but-lethal part: how existing
installations get from v1 to v2 without data loss, silent corruption,
or a broken config file — and how a bad outcome is rolled back.

**Relevant current facts:**
- Config structs **reject unknown keys** (`config.rs` tests enforce
  it) — so *removing* a key (`max_colbert_tokens`, `colbert_weight`)
  is a breaking change for existing config files unless a deprecation
  window is built deliberately.
- `vector_dim` in `runtime_settings` already demonstrates the
  model-bound-store guard pattern (`engine.rs:95-107`) — schema
  versioning follows it.
- The reindex job (`server/reindex.rs`) walks documents and
  re-ingests them with progress/cancel — it is the migration vehicle.
  IMAP blobs are in `blobs`, fs docs re-read from disk, remote docs
  re-fetch: every document type is re-ingestible by design.
- The edge shard is single-writer; boot-time migration steps run
  before the engine fully opens.
- `/api/v1/admin/restart` re-exec + the setup wizard flow already
  teach the UI how to survive a restarting backend.

---

## R4.1 — Store schema versioning + boot migrations

**Priority:** P0 · **Estimate:** 2–3 days · **Depends on:** —
(early — R1.3 and R2.3 both consume it)

### Design

`runtime_settings` key `store_schema_version` (absent = v1):

| Version | Meaning |
|---|---|
| 1 | v1: shard has `lexical` sparse + `colbert` multivec; content-bearing `chunks_fts` |
| 2 | dense-only shard; multivec sidecar; external-content FTS; quote registry tables |

Boot sequence (`SearchEngine::open` / `MetadataDb::open` — currently
migration logic lives in `migrate()`; extend the pattern):

```text
read version
if version == target: done
if version < target:
    apply steps in order, each transactional/idempotent:
      - sqlite-side: new tables (multivec_index, quote_registry,
        quote_refs) — CREATE IF NOT EXISTS is already the house style
      - FTS rebuild (R1.2.1 migration step) — backfill pattern exists
      - shard-vector drops: best-effort DeleteVectorName for lexical/
        colbert IF qdrant-edge applies it to loaded shards (verified
        in the R1.3.3/R2.1 test matrix) — else leave inert; correctness
        is unaffected because nothing queries those names, and bytes
        are reclaimed by the reindex-driven rebuild (R4.3)
    write new version
if version > target: refuse to boot with a clear downgrade message
```

Non-negotiable properties: every step idempotent (crash mid-migration
re-runs safely); no step requires network or sources to be reachable
(migration is a local-data operation; re-fetching is the reindexer's
job, not the migrator's).

### Sub-tickets

- [ ] R4.1.1 — version key + step runner + refuse-newer behavior +
      unit tests (v1 fixture db → migrated, twice-migrated = no-op,
      v99 → boot error)
- [ ] R4.1.2 — shard vector-drop test matrix (the shared R1.3.3/R2.1
      experiment lands here): v1-config-created shard reopened under
      v2 config — document load behavior exactly; implement whichever
      path (drop op / inert ignore) evidence supports
- [ ] R4.1.3 — v1 fixture data dirs committed as test assets
      (small, hashing-generated) so migration tests run real v1 bytes,
      not synthetic approximations

### Acceptance criteria

- A v1 data dir (with docs, FTS rows, sessions, chat state — the
  fixture must be representative) boots on v2 code, migrates cleanly,
  serves searches, and reports version 2.
- Migration of an empty/corrupt-intermediate state never panics —
  fuzz the version key + partial states.

---

## R4.2 — Config deprecation window

**Priority:** P1 · **Estimate:** 1 day · **Depends on:** R2.5

The strict-unknown-keys rule means renamed/removed keys are breaking
changes. Window design (one release):

- `inference.max_colbert_tokens`: still accepted in v2, mapped onto
  `multivec.max_rows` with a **stderr deprecation warning** at load;
  removed in v3 (unknown-key error then tells stragglers exactly what
  happened — acceptable because the warning ran for a full release)
- `colbert_weight` search field: serde `alias` — silently accepted
  (it's an API field, not a config key; API compatibility is stronger
  than config strictness), documented as deprecated in API surface
- new `[inference.multivec]` / `[crawler.email]` / `[search]` sections:
  unknown keys inside them rejected from day one (strictness culture
  preserved for everything new)

- [ ] implementation + config-load tests: old key warns + maps; both
      keys present → new key wins + conflict warning; v3 removal
      ticket stubbed in the tracker as a follow-up note in the code
      (comment at the compat shim)

---

## R4.3 — Reindex-driven migration path + UX

**Priority:** P0 · **Estimate:** 2–3 days · **Depends on:** R1.3, R2.5, R3.5

### The user story to implement

After upgrading, the admin opens the UI (or CLI) and sees: the index
is on schema v2, **N documents carry v1-shape data** (no multivec
sidecar rows / pre-dedup email text / stale config hashes), with a
one-click (or one-command) migration reindex. Progress, failure
surfacing, and cancel already exist in the reindex job — this ticket
extends it:

- [ ] R4.3.1 — staleness detection generalized: today `only_stale`
      compares `metadata.embedder`; extend to a computed staleness
      reason set per document: `{embedder, multivec_config,
      quote_transform}` — each checked against its live hash; the
      reindex job filter accepts `stale: [reasons]`
- [ ] R4.3.2 — ordering inside a migration reindex: emails benefit
      from thread-complete ingestion order (ownership stability);
      sort documents by `(thread_root, date)` within sources where
      metadata exists — cheap determinism win, test it
- [ ] R4.3.3 — byte reclamation: after a successful full migration
      reindex, prompt/perform the dense-only shard rebuild or drop —
      the only way inert v1 vector bytes actually leave the disk.
      Design: `POST /api/v1/admin/rebuild-vectors` — wipes vectorstore
      + sidecar and re-embeds everything from metadata/stored blobs?
      **No — too destructive for one click.** Investigate scope
      carefully in implementation; conservative version: document the
      CLI path (`reindex` after removing vectorstore) with strong
      warnings, UI offers only the reindex. Owner decision required —
      ticket includes the question explicitly.
- [ ] R4.3.4 — CLI parity: `ragnarok reindex --stale` flags mirroring
      the API for headless migrations (sysadmin-upgrade scenario —
      package updates shouldn't require a browser)

### Acceptance criteria

- End-to-end migration drill in CI-ish form: v1 fixture → boot v2 →
  migrate → migration reindex → storage measured → recall on the
  fixture's mini golden set matches pre-migration numbers. Scripted
  in `tests/` or a `scripts/migration-drill.sh`.

---

## R4.4 — UI updates

**Priority:** P2 · **Estimate:** 2–3 days · **Depends on:** R4.3

Kept minimal — the redesign is backend-first:

- [ ] Embedding tab (`/settings`): multivec mode/rows/quantization
      display, sidecar bytes + dedup savings counters, staleness
      counts with a migration-reindex action; remove/rewrite any UI
      text claiming ColBERT specifics that no longer hold (check
      `mcp.rs` descriptions, chat-tool blurbs — they say
      "dense+sparse+ColBERT" today)
- [ ] search UI: expose `mode="lexical"` (already exists backend-side,
      apparently unwired in the UI — verify) and deprecation-aware
      handling of `colbert_weight` → `multivec_weight` if the UI sets
      it
- [ ] setup wizard: staleness step generalized per R4.3.1 reasons

No visual redesign — wiring and labels only.

---

## R4.5 — Documentation

**Priority:** P1 · **Estimate:** 1–2 days · **Depends on:** R4.3

- [ ] AGENTS.md rewrite of the affected sections (it is the project's
      memory: embedder contract, store layout, search pipeline,
      `[inference]`/`[crawler]` config reference, new CLI commands,
      the multivec sidecar format, the quote-dedup invariants
      including **"dedup may only ever skip exact duplicates"**)
- [ ] README.md user-facing feature description updates
- [ ] `docs/migration-v2.md` — operator-facing migration guide:
      what changes, what to expect (reindex duration scales, downtime
      none but degraded-quality window during reindex — say it
      honestly), rollback instructions
- [ ] the redesign docs themselves get a closing `STATUS` header per
      epic file as tickets complete (they are living documents during
      the series, then historical record — don't delete them)

---

## R4.6 — Rollback strategy + legacy reader

**Priority:** P1 · **Estimate:** 1–2 days · **Depends on:** R4.1

Rollback reality check: once the shard schema drops vectors and email
text is indexed deduped, *bytes on disk are v2-shaped* — a binary
downgrade cannot read the new sidecar. Honest design:

- v2 keeps **read compatibility with v1 data** for one release (that's
  what staleness detection + inert-vector tolerance already provides —
  the migration path is forward-only but never forced)
- the reverse direction (v2 → v1) is **not** supported beyond: config
  `quote_mode = "off"` + multivec `mode = "off"` + full reindex on the
  v1 binary after downgrade — data remains because originals/blobs are
  the source of truth, embeddings are derived. Document this as the
  answer and test the critical half: v2 code reads v1 data correctly
  throughout the migration window (the R4.3.4 drill covers it).
- [ ] write the rollback section of `docs/migration-v2.md` with exact
      commands; validate the downgrade-reindex path once manually on
      the fixture and record the outcome

---

## Epic-level risks

- **Partial migration states compounding**: a user who upgrades during
  the middle of the ticket series (e.g. has R1 but not R2) must land
  in a consistent intermediate — the version-stepper design handles
  this *only if every step is independent and idempotent*. Review each
  migration step against that rule specifically at implementation
  time.
- **Support burden of one-release deprecation**: removal in v3 needs a
  tracked follow-up or the shim rots. The series' final ticket list
  must include the v3 cleanup items as recorded follow-ups (create
  them when closing R4.2 — do not rely on memory).
