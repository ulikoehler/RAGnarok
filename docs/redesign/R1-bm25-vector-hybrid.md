# Epic R1 — BM25 + dense-vector hybrid

> **STATUS — design background, superseded as plan of record.** This
> document predates the postgres pivot (`PG0-storage-architecture-decision.md`).
> The implementation-facing ticket series now lives in **GitHub issues**
> — epic R1: [#43](https://github.com/ulikoehler/RAGnarok/issues/43), tickets #13–#20. Where this document conflicts with the GitHub tickets, the
> tickets win. **Heavily rewritten by the pivot**: the FTS5 upgrade track is
> dead (it was SQLite-bound); BM25 flavor is user-selectable with
> sparse-vector default per ratified decision D3. The measurement
> discipline and fusion-weight reasoning here remain valid.

Replaces the three-channel status quo (dense HNSW + hashing-sparse +
FTS5-as-afterthought) with a deliberate two-channel hybrid: **dense
vectors for semantics, BM25 for lexical exactness**, fused with
configurable weights. The hashing-sparse channel is retired — it is a
strictly dominated duplicate of BM25 (README §1.2.4).

**Current state recap** (so tickets don't re-derive it):
- FTS5 BM25 already exists: `chunks_fts` virtual table
  (`metadata.rs:165`), queried by `MetadataDb::lexical_search`
  (`metadata.rs:640`) with AND-combined quoted terms, already fused
  into RRF as a third list (`engine.rs` "stage 1b") and already the
  whole of `mode="lexical"` search. This epic is *promotion and
  hardening*, not greenfield.
- The sparse channel is `VEC_LEXICAL` in the shard
  (`vector/mod.rs:32`), fed by `Embedder::embed().sparse`, consumed by
  `sparse_search` + RRF.
- qdrant-edge 0.9.0 ships native BM25 machinery (`bm25_embed` module,
  `ScoringQuery::Text`, `TextIndexParams` with scoring,
  `IdfCorpusParams`, Snowball stemmers) — a credible alternative
  implementation, evaluated in R1.1 rather than assumed.

---

## R1.1 — ADR-1 spike: FTS5 vs shard-native BM25

> **Superseded post-S9:** sqlite/qdrant-edge no longer exist, so the
> FTS5-vs-shard-native framing is obsolete. The spike ran against the
> four flavors that exist on current `main` (app-side sparse, qdrant
> `qdrant/bm25` inference, qdrant fulltext index, postgres tsvector)
> and its outcome is recorded in
> [`ADR-1-bm25-implementation.md`](ADR-1-bm25-implementation.md) —
> **recommended: qdrant `qdrant/bm25` inference, app-side sparse as
> fallback.** The text below is kept for history.

**Priority:** P0 · **Estimate:** 2–3 days · **Depends on:** R0.2

### Context / decision to make

Two candidate implementations for the lexical channel of record:

**Option F — upgraded SQLite FTS5** (incumbent):
- (+) already integrated, no new dependencies, text can stop being
  duplicated (external-content tables, R1.2.1)
- (+) BM25 ranking is the reference implementation (`bm25()` with
  per-column weights), battle-tested
- (−) no scope pushdown: candidate list is corpus-wide, scope enforced
  only at enrichment — deny-heavy scopes can starve the fusion list
  (documented today in `engine.rs` stage-1b comment)
- (−) second storage engine to keep consistent (already handled —
  FTS rows insert/delete in the same tx as chunks)

**Option Q — qdrant-edge native BM25:**
- (+) `ScoringQuery::Text` runs inside the shard query → payload
  filters (scope!) apply to the BM25 traversal exactly like dense
- (+) stemming support (`SnowballParams`, `qdrant-rust-stemmers`) —
  German compounds/decompounding story potentially better
- (+) one storage engine, one consistency domain
- (−) the text must live in the shard payload for indexing → chunk
  text duplicated *again* (shard payloads are per-point JSON; measure!)
- (−) maturity unknown at 0.9.0; IDF statistics behavior on
  incremental updates (`IdfCorpusParams` suggests corpus-dependent
  IDF — stale-IDF questions on growing corpora) must be understood
- (−) locks the redesign deeper into qdrant-edge internals

**Decision criteria (fixed in advance — this is the discipline of the
spike):** lexical-channel recall contribution on the R0 golden set
(slice `exact-term`), query latency p95, incremental-indexing
correctness (delete + re-add consistency), storage overhead bytes per
chunk, scope starvation behavior under a deny-50% scope, operational
complexity (judgment call, documented).

### Work

- [ ] R1.1.1 — read the qdrant-edge 0.9.0 `bm25_embed` source (vendored
      in the cargo registry after a build) and write a half-page
      mechanics summary in the ADR: how documents are indexed, how IDF
      is computed/maintained, what stemming config exists, whether
      payload text is mandatory
- [ ] R1.1.2 — implement a throwaway shard-native BM25 prototype behind
      a cargo feature or env flag (do *not* wire it into production
      paths; a scratch binary or `eval` subcommand variant is fine)
- [ ] R1.1.3 — run the decision-criteria measurements on the R0 harness
      for both options; same corpus, same queries, recorded in report
      JSONs
- [ ] R1.1.4 — write `docs/redesign/ADR-1-bm25-implementation.md` with
      the evidence table and the decision; owner sign-off required
      before R1.2/R1.3 continue past this point

### Acceptance criteria

- ADR exists, evidence-backed, decision recorded, owner-approved.
- Whichever option loses, the spike prototype is deleted or clearly
  quarantined — no half-wired second BM25 path survives in `main`.

### Risks

- Option Q may turn out to require deep qdrant-edge surgery (payload
  indexing config, text index creation) — timebox the prototype at 1.5
  days; if it can't produce numbers by then, that *is* the answer on
  operational complexity.

---

## R1.2 — FTS5 upgrade track

**Priority:** P0 · **Estimate:** 4–5 days · **Depends on:** R1.1
(assumes Option F wins; if Q wins this ticket is replaced by a
shard-native hardening track of similar shape — the sub-ticket
structure survives either way)

### R1.2.1 — External-content schema: stop duplicating chunk text

**Estimate:** 1.5–2 days

`chunks_fts` currently stores its own copy of every chunk's text.
FTS5 external-content mode (`content='chunks', content_rowid=...`)
indexes text in place instead.

Complication: external content requires an integer rowid mapping.
`chunks.id` is a TEXT uuid pk, but the table is rowid-backed (not
`WITHOUT ROWID`), so the implicit rowid exists. Design:

```sql
CREATE VIRTUAL TABLE chunks_fts USING fts5(
    text, content='chunks', content_rowid='rowid'
);
```

plus a mapping column or auxiliary table `chunk_rowid(rowid,
chunk_id)` — FTS MATCH yields rowids, join back to chunk ids. The
insert/delete trigger maintenance must live inside
`replace_chunks`/`delete_document` transactions (`metadata.rs:627` /
`:560`) — same atomicity as today, different statements.

Sub-tasks:
- [ ] schema migration in `migrate()` following the existing
      column-addition pattern (detect old vs new FTS layout via
      `PRAGMA table_info`/`sqlite_master` inspection; rebuild + backfill
      once — backfill path already exists at `metadata.rs:308` as a
      model)
- [ ] rewrite `lexical_search` to join rowid → chunk_id
- [ ] keep the `fts_stays_in_sync_on_replace_and_delete` test semantics
      (`metadata.rs:2672`) — extend with a reindex/replace storm test
- [ ] measure db size before/after on the R0 corpus; report in the
      PR — expect `chunks_fts` content bytes ≈ 0 (index overhead
      remains, that's fine)

**Risk:** external-content tables can return stale rows if the content
table is updated outside the FTS maintenance path. Mitigation: grep
audit — every `INSERT/DELETE` on `chunks` must pair with FTS
maintenance; add a debug assertion test that `chunks` rowids and FTS
rowids are exactly the same set after any mutation test.

### R1.2.2 — Tokenizer & stemming configuration

**Estimate:** 1 day

Today: FTS5 default `unicode61` tokenizer — language-neutral folding,
no stemming. The corpus is heavily German; compound nouns
("Wartungsvertrag") don't substring-match in either BM25
implementation. Deliberate, documented choice required:

- [ ] config surface `[search.lexical]` with `tokenizer = "unicode61"
      | "porter"`, `unicode61` options (`tokenchars`, `separators`) if
      needed for part-numbers like `SHM-31` — **hyphenated tokens are
      split by default**, so `SHM-31` indexes as `shm` + `31`; decide
      and test whether `-` joins `tokenchars` (affects email addresses,
      paths — measure on golden set, don't guess)
- [ ] stemming: porter is English-oriented; German stemming in FTS5
      means the `snowball` tokenizer isn't built-in — realistically the
      answer is "no stemming in v1, documented limitation,
      decompounding is out of scope" unless R1.1 showed shard-native
      stemming winning. Record the decision in the ADR appendix.
- [ ] eval-slice acceptance: `exact-term` recall on German queries must
      not regress vs baseline; report per-tokenizer-variant numbers.

### R1.2.3 — MATCH query builder hardening

**Estimate:** 1–1.5 days

`lexical_search` today: whitespace split, drop terms < 2 chars, quote
+ AND everything. Problems: strict AND starves recall on long natural
queries (chat agent asks full sentences!); no phrase support; no
prefix matching for part numbers; term dropping is silent.

Design a small query-grammar builder:
- [ ] mode `and` (current), mode `or` with rank by coverage, hybrid:
      `AND` of mandatory rare terms + `OR` of the rest — simplest useful
      version: if AND yields < `min_results` (say 3), retry as OR and
      merge, marking the OR results lower in fusion (they naturally
      score lower via bm25 anyway) — avoid overengineering, measure on
      golden set
- [ ] phrase passthrough: user text in `"double quotes"` maps to FTS5
      phrases
- [ ] prefix opt-in: trailing `*` preserved for token-prefix search
      (useful for `SHM-31*`/paths); document injection-safety (all
      user input stays quoted/escaped as today — `replace('"',"\"\"")`
      — and add a fuzz-ish test with MATCH metacharacters:
      `AND OR NOT NEAR ( ) " * ^` must never break out)
- [ ] chat-agent ergonomics: agent tool `search` passes natural
      language — verify long-query behavior with a regression test using
      a 12-word sentence query

### R1.2.4 — BM25 parameter surface

**Estimate:** 0.5 day

`bm25(chunks_fts)` uses default k1/b. Expose `bm25(chunks_fts, w...)`
column weights trivially (single column — no-op) and document k1/b as
fixed SQLite defaults; the *meaningful* knobs are query time and live
in fusion weights (R1.4). This sub-ticket is mostly verification +
documentation so nobody expects tuning here — keep it deliberately
small.

---

## R1.3 — Retire the sparse-hashing channel end-to-end

**Priority:** P0 · **Estimate:** 3–4 days · **Depends on:** R1.2, R4.1

### Context

Deletion epic-within-an-epic. The sparse channel touches: embedder
outputs (`EmbeddingTriple.sparse` in `ragnarok-core/model.rs:166-178`),
`HashingEmbedder` sparse computation (`hashing.rs`), `OnnxEmbedder`'s
`extract_sparse` (`onnx.rs:479`), the shard schema (`VEC_LEXICAL` in
`vector/mod.rs`), `VectorEngine::{upsert, sparse_search}`, RRF input
lists + `sparse_candidates` request field (`engine.rs`, `model.rs:812`),
and remote.rs's documented sparse fallback. Removing it deletes storage
and write amplification per chunk and simplifies the embedder contract
toward R2's v2.

### Sub-tickets

- [ ] R1.3.1 — **stop consuming first** (deploy-safe order):
      `search_once` drops `sparse_search` from fusion; `sparse_candidates`
      request field kept as accepted-but-ignored for one release
      (deprecation note in API docs + MCP schema description in
      `mcp.rs:56` updated — it currently advertises
      "dense+sparse+ColBERT+RRF+rerank")
- [ ] R1.3.2 — embedders stop producing sparse: `HashingEmbedder` drops
      the tf computation; `OnnxEmbedder::extract_sparse` deleted;
      `EmbeddingTriple.sparse` remains as a type-level empty field
      (the full type replacement is R2.3 — staged on purpose, see
      README §5.1); remote embedder comment updated
- [ ] R1.3.3 — shard schema drop: remove `VEC_LEXICAL` from
      `edge_config`; migration for existing shards is R4.1's schema
      versioning — best-effort `DeleteVectorName` op if qdrant-edge
      applies it to loaded shards, else documented "inert data until
      reindex" (sparse data is small; correctness is unaffected because
      nothing queries it). Verify `EdgeShard::load` with a config
      *missing* a previously-existing sparse vector doesn't error —
      this exact behavior determines whether migration is trivial or
      needs the rebuild path; test it explicitly in a unit test with a
      v1-config-created shard reopened under v2 config.
- [ ] R1.3.4 — retune fusion defaults now that the weakest list is
      gone: with two channels the RRF constant interplay changes —
      re-measure on golden set; update `default_candidates` semantics
      if dense should now fetch more (it no longer shares the fusion
      budget)
- [ ] R1.3.5 — cleanup sweep: `SPARSE_VOCAB`/`token_id` usage audit in
      `tokenizer.rs` (keep the tokenizer — hashing dense uses it);
      `EngineStats.sparse_docs` field removal or repurpose (check
      frontend bindings first); test suite updates — sparse assertions
      in `vector/mod.rs` tests, `hashing.rs` contract tests

### Acceptance criteria

- Golden-set recall non-regression vs R0.4 baseline **with sparse
  removed** — this is the proof the channel was dead weight; if recall
  *drops*, the ticket is not done and the fusion weights are wrong,
  investigate before proceeding (that is a finding, not a failure of
  the deletion thesis — sparse tf without IDF cannot be carrying
  unique signal BM25 lacks; suspect measurement error first).
- `ragnarok inspect storage` shows sparse bytes gone for new corpora.
- No reference to the sparse lexical channel survives in user-facing
  docs/MCP descriptions.

---

## R1.4 — Weighted fusion + channel configuration surface

**Priority:** P1 · **Estimate:** 2–3 days · **Depends on:** R1.3

### Context

`reciprocal_rank_fusion` (`vector/mod.rs:66`) treats all input lists
equally; candidate counts are per-request `SearchRequest` fields with
serde defaults. After R1.3 there are exactly two channels and they are
not equally trustworthy per corpus — a code corpus wants BM25 heavier,
a paraphrase-heavy corpus wants dense heavier. Fusion weights belong
in config with per-request override, not hardcoded.

### Design

- weighted RRF: `score(id) = Σ_lists w_list / (k + rank)` —
  `w_dense + w_lexical = 1.0` normalized, default 0.5/0.5 measured
  against alternatives on the golden set (0.6/0.4 dense-leaning often
  wins on natural language; measure, don't copy folklore)
- config `[search]` (new section, strict-unknown-key rules per project
  custom): `dense_weight`, `lexical_weight`, `rrf_k`,
  `dense_candidates`, `lexical_candidates`, `rescore_factor`
  (currently the hardcoded `RESCORE_FACTOR=4`/`RESCORE_MIN=32` at
  `engine.rs:44`), all hot-irrelevant (read per query — no restart
  needed; they can live in `RuntimeConfig` instead — decide: search
  tuning is per-user-ish via request overrides, global defaults are
  admin-ish via runtime settings. Prefer runtime settings for
  consistency with chunker knobs.)
- request-level `channel_weights` optional field overriding config per
  query (eval harness R0.2.5 uses exactly this)

### Sub-tickets

- [ ] R1.4.1 — weighted RRF implementation + tie-break determinism
      preserved (the `id` secondary sort at `vector/mod.rs:79` must
      survive)
- [ ] R1.4.2 — config/runtime surface + validation (weights ∈ [0,1],
      sum > 0; normalization internal)
- [ ] R1.4.3 — golden-set sweep: weights grid {0.3..0.7}² × rrf_k
      {20, 60, 100} → pick defaults by measurement, record in evidence
- [ ] R1.4.4 — API/MCP/CLI passthrough documentation update

### Acceptance criteria

- Sweep report committed; chosen defaults justified by it.
- `w_lexical = 0` exactly reproduces dense-only ranking (test) — the
  weighting is mathematically honest, not a fudge factor.

---

## R1.5 — Scope-aware BM25 candidate pushdown

**Priority:** P2 · **Estimate:** 2–3 days · **Depends on:** R1.1

### Context

The BM25 channel is corpus-wide; scope enforcement happens at
enrichment. With deny-heavy or tiny-allow scopes the lexical fusion
slots fill with inaccessible candidates — not a leak (enrichment
re-checks), but a recall starvation vector: the fused list for a
user scoped to 2% of the corpus is effectively dense-only.

Options (pick one, or defer with evidence):
1. if ADR-1 chose shard-native BM25: the payload filter comes free —
   ticket becomes verification-only;
2. FTS5 path: over-fetch (`limit × starvation_factor`) then filter —
   cheap, approximate, starvation unbounded in theory;
3. FTS5 path: doc-id-set pushdown — chunks carry no doc_id column in
   FTS today; adding `doc_id UNINDEXED` + post-filter in SQL is just
   (2) with SQL doing the filtering — genuinely better when combined
   with over-fetch;
4. accept and document: dense carries scoped recall; lexical degrades
   gracefully for narrow scopes.

### Acceptance criteria

- Measurement on a deny-50%/allow-2% scope corpus recorded; whichever
  option ships, recall degradation for narrow scopes is quantified in
  the PR. If option 4: the limitation is written into AGENTS.md/search
  docs explicitly so future maintainers don't rediscover it.

---

## R1.6 — Retrieval regression gate in CI

**Priority:** P1 · **Estimate:** 1–2 days · **Depends on:** R0.2, R1.4

- [ ] wire `ragnarok eval` into the CI workflow (`.github/` — check
      existing workflows first): hashing-embedder corpus (small,
      deterministic), `PASS/FAIL` verdict vs the committed baseline
      JSON, tolerance zero for regressions beyond noise floor
- [ ] the gate must run the *current* code against the *committed*
      baseline — when a PR intentionally changes ranking (fusion
      retune), the baseline update is part of the PR with the eval
      delta report pasted in the description (process documented in
      CONTRIBUTING/AGENTS.md)
- [ ] runtime budget: harness must fit the CI job's memory cap
      (`systemd-run` 8 GiB pattern already documented for tests);
      corpus sized accordingly — measure and record the job time

### Acceptance criteria

- A deliberate ranking change in a scratch branch fails CI; reverting
  passes. Documented in the ticket close-out.

---

## Epic-level risks

- **FTS5 in WAL with big corpora**: FTS5 write amplification on
  incremental ingestion is known to be non-trivial in SQLite; the
  one-row-per-chunk insert pattern should be fine, but measure ingest
  throughput before/after R1.2.1 on the 40-thread corpus — a >20%
  ingest slowdown needs investigation, not acceptance.
- **Query-builder complexity creep** (R1.2.3): the builder is a
  dependency of the chat agent's effectiveness, so the temptation to
  add "just one more" heuristic is permanent. Rule: every heuristic
  must show a golden-set slice it improves; otherwise it doesn't ship.
- **Don't break `mode="lexical"`**: it is the no-model fast path and a
  genuinely useful product feature (deterministic, embedder-free).
  After this epic it should be *better* (OR fallback, phrases) — verify
  its tests in `engine.rs` (`lexical_mode_matches_keywords`,
  `lexical_and_semantics`) are extended, not just preserved.
