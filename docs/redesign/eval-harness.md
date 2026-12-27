# Eval harness (R0.2)

`ragnarok-eval` measures retrieval quality against a golden query set so
every redesign claim (BM25 recall, multivec compression cost, dedup
regressions) is a number, not an argument.

## Pieces

- **Corpus**: `ragnarok-corpusgen --profile ci` (R0.3) — deterministic,
  seeded; `corpus-truth.json` carries the quote ground truth R3 needs.
- **Golden set**: `crates/ragnarok-eval/golden/golden-ci.jsonl` — 120
  queries, grades 1–3, tags per intent slice. Reviewed data — see
  `golden/README.md`.
- **Harness**: `cargo run -p ragnarok-eval --bin ragnarok-eval`.

## Targets

Both modes feed the same scoring code and record `"target"` in the
artifact so cross-mode comparisons are never accidental.

### `inprocess` (default, fast path)

```bash
cargo run -p ragnarok-corpusgen --bin ragnarok-corpusgen -- --profile ci --out corpus
cargo run -p ragnarok-eval --bin ragnarok-eval \
    --corpus corpus --label baseline --out eval-baseline.json
```

Spawns throwaway postgres + qdrant via `ragnarok-testsupport` (or
`RAGNAROK_TEST_EXTERNAL`/`RAGNAROK_TEST_PG_URL`/`RAGNAROK_TEST_QDRANT_*`
overrides), ingests `maildir/` + `docs/` through the **real**
`IngestPipeline` (maildir remote cycle + fs scan — no shortcuts), and
queries the in-process `SearchEngine` with the same `SearchRequest`
construction as the HTTP path. Uses the deterministic `HashingEmbedder`
by default; `--onnx-model <registry-id>` (e.g. `bge-m3-int8`, with
`--onnx-model-dir` override, `--onnx-provider cpu|auto|…`,
`--onnx-workers N`) switches to the real ONNX embedder for production
quality/storage measurements (#67; `--multivec` then stores native
hidden-dim token rows per #60). Example:

```bash
cargo run -p ragnarok-eval --bin ragnarok-eval -- \
    --corpus corpus --golden crates/ragnarok-eval/golden/golden-ci.jsonl \
    --onnx-model bge-m3-int8 --onnx-provider cpu --multivec \
    --label onnx-bge-m3-mv --out /tmp/onnx-mv.json
```

### `http` (external daemon — mandatory)

```bash
cargo run -p ragnarok-eval --bin ragnarok-eval --target http \
    --url http://localhost:7878 --user admin --password … \
    --corpus corpus --label daemon-run --out eval-daemon.json
# or: --token <session-or-ragk_…-key>
```

Logs in, deletes previous `ragnarok-eval-mail`/`ragnarok-eval-docs`
sources (cascades their documents — reruns start clean), registers the
corpus as maildir + fs sources, polls `GET /api/v1/sources` until idle,
then runs `POST /api/v1/search` per query. This mode is **required** for
the R0.4 v1 baseline: the pre-redesign binary has no postgres/qdrant
backends and cannot run in-process.

## Metrics

Doc-level (one entry per document, best chunk rank): **recall@5/10/20**,
**MRR@10**, **nDCG@10** (graded, gain = 2^grade−1). Reported overall and
per tag; negative-control queries are excluded from means.

## A/B comparisons & the CI gate

`--config tuning.toml` applies `[search]` overrides (`limit`,
`dense_candidates`, `fts_candidates`, `rrf_k`, `colbert_weight`,
`exact_boost`, `mode`, …) onto every `SearchRequest` — variants are CLI
invocations:

```toml
# variant-bm25.toml
[search]
fts_candidates = 64
exact_boost = 0.6
```

`--bm25-flavor sparse|fulltext` (in-process target only) selects the
BM25 backend flavor — R1.3's per-flavor comparison runs are CLI
invocations of the same corpus + golden set. `--multivec` (in-process
only, R2.4+) enables the `colbert` multivector storage + MaxSim
rescore; pair it with `[search] colbert_weight` to A/B the rescore
blend (`0` = storage on, rescore off — isolates the rescore query's
cost from the multivec footprint). `--repeat N --concurrency C` adds
latency-only passes whose raw millisecond samples land in the
artifact's `latency_samples` for p50/p95/p99 analysis (R1.6/R2.5).

`--baseline FILE` diffs against a previous artifact; any recall@10 or
nDCG@10 drop beyond `--max-recall10-drop`/`--max-ndcg10-drop`
(default **0.005** = 0.5pp overall; per-tag slices with ≥5 queries are
gated at **4×** that — see "Noise" for why small tags jitter)
prints `REGRESSION:` lines and exits **2**. CI usage:

```bash
ragnarok-eval --baseline evals/baseline-ci.json --out evals/current-ci.json
```

## Determinism

Corpus seed, hashing embedder, and scoring are deterministic — two
`--target inprocess` runs of the same config produce identical metrics;
the artifact has no timestamps so the JSON is byte-identical modulo
`label`/`target`. Observed exception: `--target http` against the v1
daemon showed ≤0.0006 aggregate drift between runs (qdrant-edge ANN
tie-breaks) — far below the 0.005 gate. The same effect appears
in-process at small scale: qdrant HNSW graphs depend on ingestion
insertion order (concurrency-dependent), so per-tag slices of ~15
queries jitter ~0.5pp across environments — hence the 4× per-tag gate
epsilon. If a future backend introduces larger nondeterminism (ONNX
threading), pin threads in eval config and note it here; flaky diffs
beyond that are a determinism bug, not noise.

## Runtime budget

ci profile: corpus gen ~1 s, ingest ~25 s, 120 queries ~5 s → **well
under the 10-minute CI budget**. `full` profile (~5k messages) is for
local deep-dives.

## Frozen baselines (R0.4)

`eval/baselines/` holds the machine-readable artifacts every epic is
measured against. Each is a `RunArtifact` JSON with a `provenance`
block (`commit`, `embedder`, `storage`, `notes`).

| file | system | metrics target |
|---|---|---|
| `v1-pre-redesign.json` | commit `f2f75dffa82fb69ff977db8c5f05bd39168878fe` — sqlite + embedded qdrant-edge, hashing embedder (dense 1024d + sparse + ColBERT 128d MaxSim rescore) | `--target http` (v1 cannot run in-process) |
| `v2-postgres-dense-only.json` | epic-S end state on `main` — postgres + qdrant server, dense-only (no lexical channel, no multivec rescore — deliberate quality regression, returns in R1/R2) | `--target inprocess` (same path CI uses) |
| `v2-r12-bm25-sparse.json` | R1.2 — app-side sparse-vector BM25 lexical channel fused at stage-1b (ADR-1 default flavor) | `--target inprocess` |
| `v2-r36-email-dedup.json` | R3.6 — dedup ON (defaults), inline context on, multivec off (pre-marker-inline corpus) | `--target inprocess` |
| `v2-r67-marker-inline.json` | #67 — same arm on the marker-inline corpus (`inline_marker` traffic; new CI `CURRENT_BASELINE`) | `--target inprocess` |

### Reproducing a baseline

```bash
# 1. corpus (deterministic — same seed everywhere)
cargo run -p ragnarok-corpusgen -- --profile ci --out /tmp/corpus

# 2a. v1 (retroactive — the binary is frozen at an exact commit)
git worktree add /tmp/ragnarok-v1 f2f75dffa82fb69ff977db8c5f05bd39168878fe
cd /tmp/ragnarok-v1 && cargo build --bin ragnarok --no-default-features
RAGNAROK_ADMIN_PASSWORD=… ./target/debug/ragnarok \
    --data-dir /tmp/v1-data --bind 127.0.0.1:17878 serve &

# 2b. v2 (current main; any postgres+qdrant works — compose dev override
#     or the testsupport-spawned pair used by --target inprocess)
./target/debug/ragnarok --config /tmp/v2.toml --data-dir /tmp/v2-data serve &

# 3. measure — http mode drives source registration + ingestion itself
cargo run -p ragnarok-eval --bin ragnarok-eval -- \
    --target http --url http://127.0.0.1:17878 \
    --user admin --password … \
    --corpus /tmp/corpus --label v1-pre-redesign \
    --commit f2f75dffa82fb69ff977db8c5f05bd39168878fe \
    --embedder "hashing (dense 1024d + colbert 128d)" \
    --storage-report v1-storage.json --notes "…" \
    --out eval/baselines/v1-pre-redesign.json

# v2 baseline uses --target inprocess (no daemon needed) plus a
# `ragnarok storage-report --json` run against the same backends.
```

v1 predates `storage-report`, so its `provenance.storage` is a hand-built
JSON (`du -sb` of the data dir + sqlite row counts) — the schema and
method are recorded inside the file itself.

### Noise

Corpus seed, hashing embedder, and scoring are deterministic — repeat
runs are byte-identical modulo `label`/`target`, so a flaky diff means a
determinism bug in the harness (fix in R0.2 scope), not "noise" to
widen thresholds for.

### Regression gate & baseline updates

`.github/workflows/eval-gate.yml` runs the ci-profile eval
(`--target inprocess`) on every PR touching retrieval crates and fails
on >0.5pp recall@10 / nDCG@10 drops vs `CURRENT_BASELINE`.

**Anti-gaming rule (non-optional):** updating a baseline or
`CURRENT_BASELINE` requires a "Baseline update justification" section in
the PR body explaining *why* the metric move is intended (e.g. "R1 BM25
restores lexical recall on exact-term queries"). A baseline bump without
justification is a review blocker — the gate exists to make quality
regressions falsifiable, and self-approved baseline edits defeat it.
