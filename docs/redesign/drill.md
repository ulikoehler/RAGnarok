# Fresh-install drill (R4.3, #37)

Proves a from-scratch deployment works end to end — the thing unit tests
can't: real postgres, real qdrant, real HTTP surface, real failure modes.

## What runs

`scripts/fresh-install-drill.py` (stdlib-only Python 3) orchestrates:

1. **Fresh dependencies** — `docker compose -p ragnarok-drill -f
   docker-compose.yml -f compose.drill.yml up -d postgres qdrant`. The
   drill override (`compose.drill.yml`) uses isolated host ports
   (15432/16333/16334) and puts qdrant storage on a bounded 1 GiB tmpfs
   so disk-full injection can't touch the host disk.
2. **Fixture world via the API only** — `ragnarok-corpusgen --profile
   small` produces the maildir + docs corpus; the script adds a marker
   doc and a two-message `.mbox` fixture (`ZZ-DRILL-MBOX.mbox`, #67)
   under the filesystem source, then creates
   users (alice/bob), a global filter, allow/deny grants, a scoped API
   key, three sources (filesystem, maildir, web — the web source is a
   local `http.server`), a saved search, a chat thread whose agent run
   executes a real `search` tool call + `task_done` against a stub
   OpenAI-compatible LLM, and one `imap_state` row (the only direct-SQL
   touch — no API exposes it; it exists purely for inventory realism).
   Audit rows accrue from every mutation.
3. **Verification battery** — healthz/readyz, login/me, scoped search
   (alice sees the marker doc, bob's deny-grant hides it), API-key auth,
   document inventory, `.mbox` manifest + `#msg:{n}` children ingested
   and searchable (#67), sources list, saved-search run, chat history,
   staleness endpoint shape.
4. **Staleness exercise (R4.1)** — flip `[multivec] enabled`, restart,
   verify `staleByMultivec=244`, `POST /admin/reindex {"onlyStale":true}`,
   verify `staleDocs=0`, search still works.
5. **Failure injection** — `docker stop postgres` mid-flight → API
   degrades (healthz stays 200, search 401s) → restart → zero doc
   loss/dup; fill the qdrant tmpfs to ~95 % → document reindex fails
   with a surfaced 500, daemon stays up → free space → recovers;
   daemon restart + full rescan → hash dedupe means zero new documents.

## Results (run on this repo, `small` profile, 2026-12)

**40/40 checks passed in 79.5 s.**

| phase | timing |
|---|---:|
| cargo build (debug, warm cache) | 48.7 s |
| deps healthy | ~8 s |
| corpusgen small | 0.4 s |
| boot → readyz | **1.0 s** |
| ingest settle (244 docs, 3 sources) | 32.2 s |
| only_stale reindex (244 docs) | 9.1 s |
| postgres kill → recovery | 0.8 s |
| **total drill** | **79.5 s** |

Sizing: `small` ≈ 200 messages + fs docs → 244 indexed documents.
`--profile ci` (~1.5k messages) scales roughly linearly on ingest; the
script is profile-agnostic.

**Re-verified 2026-12-27 on post-R3 `main` with the #67 `.mbox`
fixture:** 42/42 checks passed in 140.2 s (247 documents incl. the
2-message mbox manifest + `#msg:{1,2}` children; only_stale reindex
18.2 s). The earlier 40/40 run at `35e1b98` predates the mbox fixture.

## Defects the drill caught (all fixed in this change)

1. **`GET /readyz` never went green on a fresh install.** The daemon
   always attaches the model provisioner, and readyz required *every*
   provisioner `Ready` — but `inference.rerank` defaults **on** and a
   fresh install has no models, so readiness stayed 503 forever even
   though hashing needs no files and a missing reranker just falls back
   to hybrid order. Fixed: only the ONNX *embedder* model gates
   readiness now (`routes::readyz`).
2. **`only_stale` reindex could never fully clear staleness for
   attachment children.** `parent#att:*` docs own no blob/file, so
   `reingest_record` fell into the remote-source branch and failed;
   even via the parent, `ingest_attachment`'s own hash dedupe skipped
   unchanged members. Fixed: `reingest_record` recurses into the parent
   container, and the pipeline's `force` flag now threads through
   `index_bytes`/`index_parsed`/`ingest_attachment` so explicit reindex
   bypasses dedupe at every depth.

## Running it

```bash
scripts/fresh-install-drill.py                # full drill, auto teardown
scripts/fresh-install-drill.py --keep         # leave containers + workdir
scripts/fresh-install-drill.py --profile ci   # bigger corpus
DRILL_SKIP_BUILD=1 scripts/fresh-install-drill.py   # reuse target/debug/ragnarok
```

Work dir holds `results.json` (every check + timings), `daemon.log`,
`config.toml`, `data/`, `corpus/`, `web/`. Exit code 0 = all checks
passed.

## CI

`.github/workflows/drill.yml` — `workflow_dispatch` only (manual):
the drill builds the daemon and runs real containers, too heavy for
per-PR CI. Trigger before releases or when deployment paths change:

```bash
gh workflow run fresh-install-drill.yml -f profile=small
```

## Known limitations

- Daemon runs natively (`cargo build` debug) against compose deps —
  the drill validates the system, not image packaging; the compose
  `ragnarok` service itself is env-config thin.
- "Disk full" fills a tmpfs, not a real disk — same ENOSPC semantics,
  zero host risk.
- The mock LLM covers the agent's tool-call loop (`search` +
  `task_done`); it is not a general provider test.
- `imap_state` is seeded by one SQL INSERT (no API exists); everything
  else is API-driven.
