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
construction as the HTTP path. Uses the deterministic `HashingEmbedder`.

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

`--baseline FILE` diffs against a previous artifact; any recall@10 or
nDCG@10 drop beyond `--max-recall10-drop`/`--max-ndcg10-drop`
(default **0.005** = 0.5pp, per-tag slices with ≥5 queries also gated)
prints `REGRESSION:` lines and exits **2**. CI usage:

```bash
ragnarok-eval --baseline evals/baseline-ci.json --out evals/current-ci.json
```

## Determinism

The hashing embedder, corpus seed, and scoring are all deterministic —
two runs of the same config produce identical metrics; the artifact has
no timestamps so the JSON is byte-identical modulo `label`/`target`.
Verified by double-run (see PR #NN). If a future backend introduces
nondeterminism (ONNX threading), pin threads in eval config and note it
here.

## Runtime budget

ci profile: corpus gen ~1 s, ingest ~25 s, 120 queries ~5 s → **well
under the 10-minute CI budget**. `full` profile (~5k messages) is for
local deep-dives.
