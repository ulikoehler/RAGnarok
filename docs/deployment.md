# Deployment

RAGnarök deploys as **three processes**: the `ragnarok` daemon, a
PostgreSQL server (metadata system of record) and a Qdrant server
(vector index). The supported path is Docker Compose; bare-metal is
supported by pointing the same config at your own services.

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
manage the set. The format follows the metadata backend:

- **postgres** → `ragnarok-backup-<ts>.pgdump.gz`: an application-side
  portable dump — gzip JSONL of every user table (`documents`, `chunks`,
  `blobs`, users/sessions, chat state, filters/grants, api keys, audit,
  saved searches, settings) captured inside **one repeatable-read
  transaction**, so the snapshot is a single instant even while the
  daemon keeps writing. `_schema_migrations` is excluded (migration
  state belongs to the migrator). Long dumps under heavy write load
  extend the snapshot's WAL horizon — schedule backups in low-traffic
  windows.
- **sqlite** (legacy, until S9) → `ragnarok-backup-<ts>.db`: a
  `VACUUM INTO` image, restored by file replacement.

**Vectors are never in the backup** — the qdrant collection is derived
state; reindex after a restore (`POST /api/v1/admin/reindex` or the UI).

Restore with the CLI (daemon stopped for sqlite; for postgres stop it
too — a live restore races writers):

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
| `RAGNAROK_PG_URL` | postgres DSN — **alone this opts into postgres** (no `[storage.postgres]` table needed); unset = legacy SQLite at `data_dir/ragnarok.db` |
| `RAGNAROK_QDRANT_URL` | qdrant gRPC endpoint; default `http://127.0.0.1:6334` — qdrant is a hard dependency, there is no embedded fallback |

Other runtime env vars: `RAGNAROK_ADMIN_PASSWORD` (bootstrap admin),
`RAGNAROK_API`/`RAGNAROK_TOKEN` (CLI/MCP), `RAGNAROK_NEW_PASSWORD`
(`passwd` subcommand).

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
