# ADR-1 — BM25 implementation for the lexical channel (R1.1 spike)

**Status:** accepted — implemented as ADR-1 flavor `sparse` (R1.2,
PR #58); `fulltext` flavor added in R1.3 (#15)
**Date:** 2026-12-26 · **Spike branch:** `r11/bm25-flavor-spike`
**Harness:** `ragnarok-eval --target inprocess`, corpusgen `ci` profile
seed `1386232846` (1500 maildir msgs + 150 fs docs → 1742 docs /
1762 chunks), golden set `golden-ci.jsonl` (120 queries), hashing
embedder, throwaway postgres 17 + qdrant 1.21.0 per run.

> **Quarantine note (#70):** the spike prototype now lives only at
> `spikes/r1.1-bm25-flavor/spike.rs` — it is no longer compiled into
> the workspace and `RAGNAROK_SPIKE_BM25`/`RAGNAROK_SPIKE_AVGDL_FREEZE`
> no longer affect the production search path. References below to
> `spike.rs` / the env redirection describe the historical measurement
> setup; the reproduction section needs the pre-#70 commit.

## Context — the candidate set changed after S9

The epic text (`R1-bm25-vector-hybrid.md` §R1.1) was written while
sqlite+qdrant-edge still existed and framed the decision as "SQLite
FTS5 vs qdrant-edge shard-native BM25". **S9 removed both backends.**
The spike therefore measured the four flavors that actually exist on
current `main`:

| # | Flavor | Where BM25 lives | Status in spike |
|---|--------|------------------|-----------------|
| F1 | `app` — app-side sparse vectors | companion qdrant collection, own tokenizer + BM25 weights (`spike.rs`) | prototype, env `RAGNAROK_SPIKE_BM25=app` |
| F2 | `qdrant` — server inference | `Document{text, model:"qdrant/bm25"}` upserts; qdrant computes sparse vectors | prototype, env `=qdrant` |
| F3 | `fulltext` — payload text index | `{doc_id, text}` payload points + `text` field index (`word` tokenizer, lowercase, BM25 scoring); `TextQuery` searches | prototype, env `=fulltext` |
| F4 | `pg` — postgres tsvector | `lexical_search` in `pgmeta.rs`: `to_tsvector('simple')` + `ts_rank` + `websearch_to_tsquery` | **implemented for real** (was the R1 stub) |

All three qdrant flavors write to a companion collection
`<collection>-lexspike` so the dense collection is untouched; scope
filtering reuses the same `doc_id` payload filter. Deletes/re-indexes
mirror the dense path (`remove_many` on `delete_document` + stale-id
sweep). F4 lives in postgres and has no scope pushdown (enforced at
enrichment, same as today).

## Measurements

### Hybrid retrieval (default tuning — lexical channel fused with dense via RRF)

| flavor | r@5 | r@10 | r@20 | MRR@10 | nDCG@10 |
|--------|------|------|------|--------|---------|
| dense-only (`fts_candidates=0`) | 0.0232 | 0.0394 | 0.0556 | 0.2073 | 0.1017 |
| **F2 qdrant/bm25** | 0.0377 | **0.0724** | **0.1126** | 0.3037 | **0.1543** |
| F4 pg-tsvector (websearch) | **0.0489** | 0.0697 | 0.0862 | 0.2911 | 0.1410 |
| F3 fulltext | 0.0386 | 0.0608 | 0.1123 | **0.3234** | 0.1495 |
| F1 app-bm25 | 0.0395 | 0.0603 | **0.1127** | 0.3195 | 0.1494 |
| F4 pg-tsvector (OR-alnum variant) | 0.0246 | 0.0432 | 0.0716 | 0.2604 | 0.1197 |
| F4 pg-tsvector (AND-alnum variant) | 0.0224 | 0.0402 | 0.0569 | 0.2233 | 0.1044 |

Dense-only reproduces the frozen v2 baseline exactly (r@10 0.0394 /
nDCG 0.1017) — same corpus, same harness.

### Pure lexical channel (`mode=lexical`, no dense, no fusion)

| flavor | r@5 | r@10 | r@20 | MRR@10 | nDCG@10 |
|--------|------|------|------|--------|---------|
| **F1 app-bm25** | **0.0750** | **0.1308** | **0.2077** | 0.3612 | **0.2104** |
| F3 fulltext | 0.0749 | 0.1290 | 0.2103 | 0.3575 | 0.2071 |
| F2 qdrant/bm25 | 0.0700 | 0.1195 | 0.2019 | 0.3464 | 0.1893 |
| F4 pg-tsvector (websearch) | 0.0311 | 0.0402 | 0.0450 | 0.1579 | 0.0655 |
| F4 pg-tsvector (OR-alnum) | 0.0153 | 0.0314 | 0.0643 | 0.1772 | 0.0773 |
| F4 pg-tsvector (AND-alnum) | 0.0039 | 0.0081 | 0.0122 | 0.0655 | 0.0264 |

Per-tag highlights (fused r@10): `exact-term` is where lexical earns
its keep — dense 0.068 → F2 0.160 / F4 0.174 / F1 0.119 / F3 0.120.
`de` improves for all flavors (0.048 → 0.07–0.08). `email-metadata`
and `quoted-thread` are flat-to-slightly-worse for every flavor —
keyword channels don't help header/quote-heavy intents (expected;
R3 owns that slice).

### Query latency (measured separately, 1762-chunk collections)

| flavor | per-query latency |
|--------|-------------------|
| F1/F2/F3 (qdrant sparse/text query, REST) | ~1–4 ms |
| F4 (pg `to_tsvector` seq scan, **no index**) | ~190 ms |

F4's number is a seq scan computing `to_tsvector` per row — an
expression GIN index would change this fundamentally, at the cost of
index maintenance on every chunk write. Untested at >2k chunks; all
flavors need re-measurement at 100k+.

### Storage overhead (qdrant collection dir, 1762 chunks)

| collection | size |
|------------|------|
| dense (baseline, for reference) | ~18 MB |
| F2 qdrant/bm25 sparse | **4.6 MB** |
| F1 app-bm25 sparse | 5.0 MB |
| F3 fulltext (payload text + index) | 6.2 MB |
| F4 pg-tsvector | ~0 (computed from `chunks.text`, no copy) |

### Incremental-indexing correctness

`spike::tests::upsert_delete_readd_consistency` passes for F1/F2/F3:
upsert → hit, delete → gone, re-add same point id → hit. F4 is
trivially consistent (computed at query time). IDF/statistics drift on
growing corpora was **not** stress-tested — flagged as an R1.2
verification item, especially for F1's app-side avgdl (the spike
freezes it via `RAGNAROK_SPIKE_AVGDL_FREEZE` for measurement honesty).

## Findings

1. **Fused quality is close at the top.** F2 leads r@10 (0.0724) and
   nDCG (0.1543); F4-websearch is second (0.0697/0.1410); F1/F3 trail
   at ~0.060. The ~1pp spread between the top three is within the
   jitter measured on this harness (per-tag slices n≈15 jitter ~0.5pp;
   overall n=120 tighter but not noise-free). F4's r@20 collapse
   (0.086 vs ≥0.113) is the clearest quality signal against it.
2. **Pure lexical separates them honestly.** F1≈F3 (0.130) > F2
   (0.120) >> F4 (0.040). F2's server-side model tokenizes/stems
   differently (english snowball default, stopwords) — good for `en`,
   neutral for `de` here; F1/F3's dumb tokenizer won `de`/`fs-doc`
   slices by a hair.
3. **F4's AND semantics are a feature in fusion, a bug alone.** Every
   query-term variant of F4 was measured: `websearch_to_tsquery`
   (AND + punctuation-aware lexemes) fused best; OR-alnum and
   AND-alnum both lost because alphanumeric tokenization can't produce
   the `-2026`-style lexemes `simple` emits. Mode=lexical on F4 is
   weak standalone (r@10 0.040) — it only earns its place fused.
4. **F2 works fully self-hosted.** `qdrant/bm25` inference objects
   upsert and query correctly on the pinned self-hosted qdrant
   v1.21.0 (verified via gRPC in the eval runs — no Qdrant Cloud
   needed). This was the biggest feasibility risk and it is cleared.
5. **F3 is dominated.** Same quality as F1, more storage (full text in
   payload), slowest index path, and a second consistency domain
   (payload text must be rewritten on every reindex). Rejected.
6. **F4 has no scope pushdown** and the worst latency profile; it
   survives only because it is already implemented and costs nothing
   at query-planning time beyond the seq scan.

## Decision

**Adopt F1 — application-side sparse-vector BM25 — as the lexical
channel of record**, matching epic R1.2–R1.8 as written (flavor
`"sparse"`, postgres corpus statistics, `[retrieval.bm25]` k1/b
surface, R1.7 IDF-refresh machinery). **F2 (qdrant `qdrant/bm25`
inference) is the documented alternative** — its prototype was
quarantined under `spikes/r1.1-bm25-flavor/spike.rs` (#70), not wired
into production.

### Why F1 over F2 despite F2's headline numbers

A paired per-query analysis on the run artifacts (120 queries, same
corpus) shows the fused gap is **not statistically significant**:

- fused r@10, F2−F1: mean +0.0123, SE 0.0090, **t = 1.37** (15 wins /
  3 losses — driven by a handful of queries)
- fused nDCG@10, F2−F1: t = 1.08
- pure-lexical r@10, F1−F2: +0.0109, **t = 1.83** — directionally
  *better* for F1
- both beat dense-only decisively (t > 3.4)

On quality the two are a statistical tie. F1 wins on everything the
epic actually needs:

1. **Control**: own tokenizer (the `simple`/snowball asymmetries that
   made F4's en/de slices diverge don't apply), explicit k1/b in
   `[retrieval.bm25]`, IDF formula under our control.
2. **R1.7 stays meaningful**: corpus df/avgdl live in postgres tables
   we own — IDF refresh is an operation we can expose, verify, and
   test. With F2 the IDF statistics are opaque inside qdrant's sparse
   index; "refresh" degenerates to "rebuild the collection".
3. **No inference dependency**: works on any qdrant ≥1.8 with sparse
   vectors; F2 requires the inference path (verified on 1.21.0, but it
   is a newer, less-traveled feature).
4. **Prototype already exists**: `spike.rs`'s App flavor is ~200 LOC
   of tokenizer + BM25 weights + avgdl tracking, unit-tested for
   upsert/delete/re-add consistency — R1.2 is mostly stats tables and
   wiring, not research.

F2's genuine advantages — zero app-side BM25 code, smallest storage
(4.6 vs 5.0 MB), maintained-by-qdrant tokenizer — are real but do not
outweigh losing control of the scoring function in a privacy-first
embedded engine where retrieval quality *is* the product.

**Explicitly rejected:** F3 (dominated on every axis), F4-as-primary
(weak pure-lexical channel, no scope pushdown, ~190 ms unindexed
queries, AND-only semantics). F4 stays implemented in `pgmeta.rs` as the
zero-spike default — correct behavior when `RAGNAROK_SPIKE_BM25` is
unset.

## Caveats / follow-ups for R1.2+

- Fused deltas among F1/F2/F3 are near noise; if R1.2 tuning
  (rrf_k, fts_candidates, k1/b) reshuffles them, re-run the spike —
  the harness makes this a 3-command operation.
- `qdrant/bm25` model defaults (english stemming, stopwords, tokenizer)
  were not tuned; `Document.options` may expose k1/b/tokenizer
  overrides — relevant only if the F2 fallback is ever promoted.
- German decompounding is unaddressed by every flavor (as predicted in
  the epic); `de` gains came from plain term matching.
- IDF/statistics freshness on incremental updates needs a dedicated
  check during R1.2 implementation (delete-heavy workloads, corpus
  growth between restarts). The spike prototype tracks avgdl/doc-count
  in-memory and re-reads df per query — R1.2 moves df/N/avgdl into
  postgres tables with transactional maintenance.
- The spike's companion `{collection}-lexspike` collection is not
  covered by `storage-report` — irrelevant once F1 lands (the sparse
  vector lives on the main `chunks` collection as a named vector).
- `docs/redesign/R1-bm25-vector-hybrid.md` §R1.1 still describes the
  pre-S9 FTS5-vs-shard-native decision; this ADR supersedes it.

## Reproduction

The env redirection was removed in #70; these commands reproduce the
historical spike on the pre-#70 commit (the prototype source is kept
at `spikes/r1.1-bm25-flavor/spike.rs` for reference):

```bash
cargo build -p ragnarok-corpusgen -p ragnarok-eval
./target/debug/ragnarok-corpusgen --profile ci --out /tmp/spike-corpus
# per flavor (external test backends shown; testsupport defaults work too):
RAGNAROK_SPIKE_BM25=<app|qdrant|fulltext> \
  ./target/debug/ragnarok-eval --target inprocess \
  --corpus /tmp/spike-corpus \
  --golden crates/ragnarok-eval/golden/golden-ci.jsonl \
  --label <name> --out <artifact>.json
# pure-lexical variant adds: --config '[search]\nmode = "lexical"'
# dense-only reference: --config '[search]\nfts_candidates = 0'
```

Artifacts from this run: `/tmp/spike-results/*.json` (ephemeral —
regenerate via the commands above; the numbers in this document are
the record).

## R1.3 addendum — `fulltext` flavor lands (2026-12-26)

R1.3 implemented the ticket's second flavor on top of the R1.2 sparse
channel, plus the selection machinery the epic requires:

- **`[retrieval.bm25] language`** (default `"english"`) — Snowball
  stemmer language for the fulltext payload index; validated against
  the supported list at config load (`SNOWBALL_LANGUAGES`).
- **Fulltext channel**: chunk text is duplicated into a `text` point
  payload field; `VectorEngine::open` ensures a `TextIndexParams`
  field index (word tokenizer, lowercase, snowball stemmer, BM25
  scoring) when `flavor = "fulltext"`. Queries go through
  `TextQuery`/`Bm25Params{k,b}` — same `doc_id` scope filter, same
  fusion slots as sparse.
- **Flavor lock**: the active flavor is recorded once in
  `runtime_settings` (`bm25_flavor_active`); reopening with a
  different flavor fails boot with a reindex instruction — points
  carry exactly one lexical representation (sparse vector XOR payload
  text), so a switch without reindex would silently kill the channel.
  Mirrors the `vector_dim` contract.
- **Dispatch**: `Bm25Query::{Sparse,Text}` + the stored
  `Bm25Config` on `VectorEngine` select the query shape; the engine's
  index path writes sparse vectors XOR payload text accordingly.
  `bm25_terms`/`bm25_corpus` stats keep being maintained under both
  flavors (cheap; keeps a future flavor-switch reindex honest).
- **Eval**: `ragnarok-eval --bm25-flavor fulltext` (in-process only).

### Per-flavor golden-set comparison (same corpus/seed/harness as above)

| flavor | r@10 | exact-term r@10 | nDCG@10 |
|--------|------|-----------------|---------|
| dense-only | 0.0394 | 0.068 | 0.102 |
| sparse (R1.2, production default) | 0.0603 | 0.123 | 0.147 |
| **fulltext (R1.3)** | **0.0599** | **0.120** | **0.150** |

Fulltext is statistically indistinguishable from sparse on this golden
set — expected: both are BM25 over the same tokenizer-equivalent term
space; fulltext adds Snowball stemming (helps `de`/inflection) but loses
app-side IDF control and phrase-ish behavior differences wash out at
this corpus size. Sparse stays the default (ADR-1's F1 rationale —
scoring control, no payload duplication); fulltext is the operator
opt-in for stemming/multilingual corpora.

Artifacts: `/tmp/r13-results/fulltext.json` (ephemeral); sparse numbers
are the frozen `eval/baselines/v2-r12-bm25-sparse.json`.

## R1.4 addendum — weighted channel fusion lands (2026-12-26)

R1.4 made channel composition configuration: `[retrieval]` carries
`fusion` (enum; `rrf` — server-side evaluated and rejected in R1.6),
`rrf_k`, `dense_weight`,
`bm25_weight` and `prefetch_factor`; `SearchRequest` candidate counts,
`rrf_k` and both weights became `Option` — `None` resolves to config,
request fields win (precedence: request > `[retrieval]` > built-in
defaults). Validation rejects negative/non-finite weights and the
both-zero case at boot.

- **Execution**: `fetch_channels` runs dense ANN + BM25 under
  `tokio::join!`, logs per-channel latency/candidate count at debug,
  and degrades a failing channel to an empty list with a `warn!` —
  same fallback philosophy as the rerank stage. Both-weights-zero is
  a loud `InvalidInput`, not an empty result.
- **Fusion**: `reciprocal_rank_fusion_weighted(lists, k)` —
  `score = Σ_c w_c / (k + rank_c)`; non-positive-weight lists are
  skipped entirely. `reciprocal_rank_fusion` remains as the uniform
  wrapper.
- **A/B on the golden set** (ci corpus, same seed/harness):

  | run | r@10 | exact-term r@10 | de r@10 | semantic r@10 |
  |-----|------|-----------------|---------|---------------|
  | dense-only (`bm25_weight=0`) | 0.0391 | 0.068 | 0.048 | 0.039 |
  | hybrid 1.0/1.0 (this PR) | **0.0626** | **0.124** | **0.078** | 0.045 |

  Hybrid beats dense-only on exact-term and `de` without regressing
  semantic — the weight knobs are live (`bm25_weight=0` reproduces
  dense-only order exactly, verified in `weight_zero_disables_channel`).
  Artifacts: `/tmp/r14-results/{hybrid,dense-only}.json` (ephemeral).

## R1.6 addendum — fusion location decided: application-side (2026-12-26)

The server-side alternative (qdrant prefetch+`Rrf`, one round-trip) was
implemented behind `fusion = "server"` and measured on the golden set:
quality-identical (all metrics to 4 decimals, 115/120 queries
byte-identical) and ~11–16 % faster end-to-end — but it loses
per-channel degradation (a missing `bm25` named vector becomes a hard
search failure instead of dense-only results), per-channel candidate
lists for diagnostics, and exotic/spike channel support. Kept
app-side; full report + capability matrix:
`docs/redesign/spikes/R1.6-fusion-location.md`. R2.5 note: qdrant does
support nested prefetch → multivec rescore natively if the calculus
changes.
