# Rollback paths & failure-mode catalog (R4.4, #38)

Fresh-install scope: there is no v1 data to migrate, so "rollback" means
*disaster recovery* — getting a broken deployment back to a working one.
Every row below was either executed in `scripts/disaster-drill.py`
(36/36 checks green, ~66 s on the `small` fixture) or verified against
the code paths cited. Operators ARE the responders — every action is a
concrete command.

## Mental model

- **Postgres is the source of truth.** Documents, chunks metadata,
  users/grants/filters, sessions, chat, audit, runtime settings, IMAP
  state — everything durable lives there.
- **Qdrant is derived state.** Dense/sparse/colbert vectors can always
  be rebuilt from postgres metadata via a full reindex. Losing qdrant
  costs re-embedding time, never data.
- **Document ids are deterministic** (`source_id` + path hash), so a
  restored postgres and a surviving qdrant still line up — a pg-only
  restore needs **no** reindex.
- **Backups are full snapshots** (`POST /api/v1/admin/backup` →
  `<data_dir>/backups/ragnarok-backup-<ts>.pgdump.gz`, postgres custom
  format). There is no built-in scheduler and no point-in-time recovery
  — see "PITR" below.

## Failure-mode catalog

| # | Failure | Detection | Operator action |
|---|---------|-----------|-----------------|
| 1 | **Postgres down/corrupted** | `GET /readyz` → `{"database":false,"ready":false}` (503); API 5xx; daemon log `metadata store`/`pg` errors | If transient: restart postgres, daemon reconnects (verified: 0.8 s recovery, zero doc loss). If volume lost/corrupt: stop daemon → `docker compose rm -sf postgres && docker volume rm <proj>_pg-data && docker compose up -d postgres` → `ragnarok --config config.toml --data-dir DATA restore-backup DATA/backups/<latest>.pgdump.gz --yes` → start daemon. **Executed**: full restore of 244 docs + users + chat + grants in <10 s total. |
| 2 | **Qdrant storage lost/corrupt** | Searches return empty/garbage while `readyz` stays green and `/admin/staleness` shows `staleDocs:0` — vector loss is **invisible to staleness** (pg stamps still match config). Spot-check: `POST /api/v1/search {"query":"<known term>"}` returns nothing | Stop daemon (optional) → recreate qdrant (fresh container/volume; `VectorEngine::open` auto-creates the collection) → `POST /api/v1/admin/reindex {}` (full, NOT `onlyStale`) → poll `GET /api/v1/admin/reindex` until `running:false`. **Executed**: 244/244 docs rebuilt in 6.0 s; marker search hit immediately after. Cost scales with corpus × embedder speed — hashing ~25 docs/s on this fixture, ONNX slower. |
| 3 | **Partial ingestion corruption** (bad parse, half-written doc) | `GET /api/v1/documents` shows the doc; search misbehaves on it; ingest feed shows `failed` | `POST /api/v1/documents/{id}/reindex` re-parses just that doc (attachment children re-parse via parent — R4.3 fix). For wider corruption: restore newest backup (loses everything after it) or live with it — chunks are rebuildable per-doc. |
| 4 | **Version-skew deploy** (new daemon, old/newer pg schema or qdrant) | Boot **refuses** with a targeted error: `vector_dim` mismatch → "reindex required"; `bm25_flavor` change → boot refuse; qdrant < `MIN_QDRANT_VERSION` → refuse; retired/moved config keys → `KEY_HINTS` targeted message (R4.2, `docs/redesign/breaking-changes.md`) | Read the boot error — it names the exact mismatch. Pg schema: migrations are forward-only; an **older** daemon against a newer schema must not run — restore a pre-upgrade backup or redeploy the newer daemon. Qdrant too old: upgrade qdrant, never downgrade the daemon's expectation. For `vector_dim` / `bm25_flavor_active` lock recovery stop the daemon and run `ragnarok reset-index-locks --yes` (#65 — clears both postgres locks and drops the qdrant collection), then restart and reindex. |
| 5 | **Host loss** | Everything gone | `docker compose up -d` (fresh volumes) → daemon boots, migrations run, admin bootstrap prints a password → `POST /api/v1/admin/backup`-restore is impossible (no backup survived) → re-add sources via API/UI → full ingest. If backups were shipped off-host (`GET /api/v1/admin/backups/{name}` download), restore them first, then reindex only if qdrant was also lost. **Drill coverage**: the fresh-install drill *is* this scenario minus the backup-restore step. |
| 6 | **Config error after upgrade** | Daemon refuses to boot; stderr names the key (strict parsing + R4.2 `KEY_HINTS` give "did you mean" targets for relocated keys) | Fix `config.toml` per the error, restart. Env-var equivalents (`RAGNAROK_*`) take precedence where documented. |
| 7 | **Disk full (host or volume)** | Ingest/search start returning 5xx (`error sending request`/`No space left`); `df -h` confirms | Free space → retry. Verified in drill: qdrant tmpfs filled to ~95 % → document reindex 500s cleanly, daemon stays up, recovers on cleanup. No corruption observed; qdrant's WAL makes partial writes recoverable on restart. |
| 8 | **Daemon crash / kill mid-ingest** | `readyz` down; restart via compose/systemd | Just restart — hash dedupe makes the next scan idempotent (verified: restart + full rescan → zero duplicate documents). In-flight docs re-ingest cleanly. |

## Executed disaster drill

`scripts/disaster-drill.py` (reuses the fresh-install fixture world)
ran the two real disasters end-to-end — **36/36 checks, 65.7 s**:

| step | result | time |
|---|---|---|
| `POST /admin/backup` → `ragnarok-backup-*.pgdump.gz` (90 KB) | ok | — |
| `docker volume rm pg-data` → fresh postgres → `restore-backup --yes` | all rows restored | **0.3 s** |
| daemon on restored metadata: login, 244/244 docs, users, chat, marker search | all green | boot 1.0 s |
| `docker rm qdrant` (tmpfs storage destroyed) → daemon recreates collection | ok | boot 1.0 s |
| full `POST /admin/reindex {}` → 244/244, 0 failed | vectors rebuilt | **6.0 s** |
| marker + hybrid search post-rebuild | hits | — |

## Backup & restore cheat sheet

```bash
# take a snapshot (admin session or API key)
curl -X POST $BASE/api/v1/admin/backup -H "Authorization: Bearer $TOKEN"
#   → {"name":"ragnarok-backup-<ts>.pgdump.gz","bytes":N}
# file lands in <data_dir>/backups/ — ship it off-host on a schedule

# restore (daemon STOPPED — it races writers otherwise)
ragnarok --config config.toml --data-dir /data \
  restore-backup /data/backups/ragnarok-backup-<ts>.pgdump.gz --yes
# prints per-table row counts; vectors are NOT in the backup (derived)
```

**PITR honesty**: snapshots are point-in-time only at backup granularity.
For finer recovery, enable postgres WAL archiving / pgBackRest on the
pg container yourself — the dump format is standard `pg_dump` custom, so
any pg tooling works. Scheduled backups: cron hitting `POST
/admin/backup` with an admin token (no built-in scheduler yet).

## Forward-compatibility note

If a real migration need ever appears (a user accumulates data worth
keeping across a breaking release), the honest answer is **an importer
against the old binary**, not an in-place migrator: the v1 code path is
slated for removal in this series, dual-schema support would double the
test surface forever, and document/chunk/vector formats have already
changed shape twice (sqlite→postgres, sparse→bm25, colbert policies).
A one-shot `v1-export → v2-import` tool — run the old daemon's search/
dump surface, re-ingest through the new pipeline — is a bounded,
deletable artifact; maintaining live migration code is not. Revisit
only if a paying deployment actually needs it.
