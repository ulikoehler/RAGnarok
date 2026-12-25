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

Back up all three. `POST /api/v1/admin/backup` still snapshots the
metadata database into `ragnarok-data/backups/`; for a full-system
backup also snapshot the `pg-data` and `qdrant-data` volumes (or use
`pg_dump` + qdrant snapshots).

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
curl -fsS http://localhost:6333/healthz   # via: docker compose port qdrant 6333
```

Then log in at <http://localhost:7878>, add a filesystem source (mount
documents read-only into the container first), and run a search — a
fresh install needs no LLM: hybrid search works with the deterministic
hashing embedder until you configure an inference backend.
