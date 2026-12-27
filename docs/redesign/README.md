# RAGnarök Retrieval Redesign — Ticket Series

**Status:** COMPLETE — S (storage transition), R0 (measurement
harness), R1 (BM25 hybrid), R2 (configurable multitoken
representation), R3 (email quote dedup through R3.8/mbox) and R4
(rollout) are implemented on `main` with epic closeouts in
`closeouts/`; R3 verification is in
`verification/R3-dedup-measurements.md` and closeout in
`closeouts/R3-email-dedup.md`; audit follow-ups #60–#70 are addressed
in `verification/R67-verification-gaps.md`; the series closeout report
is [`closeouts/SERIES.md`](closeouts/SERIES.md), pending maintainer
sign-off on #40. Implementation-facing
tickets live in **GitHub issues** (see below).
**Author:** analysis of `main` @ `f2f75df` (v2.0), revised by the
postgres pivot (`PG0-storage-architecture-decision.md` — decisions
D1–D6 ratified by the owner).
**Scope:** backend retrieval architecture. Frontend changes only where an
epic explicitly lists them.

## ⚠️ Plan of record: GitHub issues, not these files

This directory was written in two phases: the original R0–R4 series
(pre-pivot, SQLite-assuming) and the PG0 decision memo that pivoted the
storage architecture to **PostgreSQL + Qdrant server**. The ticket series
was then rewritten from scratch as junior-dev-implementable GitHub
issues — **those are authoritative**:

| Epic | Tracking issue | Tickets | Milestone |
|---|---|---|---|
| S — Storage transition (postgres+qdrant) | [#41](https://github.com/ulikoehler/RAGnarok/issues/41) | #1–#6, #8 (#7 cancelled — fresh-install only) | Epic S |
| R0 — Measurement harness | [#42](https://github.com/ulikoehler/RAGnarok/issues/42) | #9–#12 | Epic R0 |
| R1 — BM25 lexical channel | [#43](https://github.com/ulikoehler/RAGnarok/issues/43) | #13–#20 | Epic R1 |
| R2 — Configurable multitoken representation | [#44](https://github.com/ulikoehler/RAGnarok/issues/44) | #21–#27 | Epic R2 |
| R3 — Email quote deduplication | [#45](https://github.com/ulikoehler/RAGnarok/issues/45) | #28–#34 | Epic R3 |
| R4 — Rollout and migration | [#46](https://github.com/ulikoehler/RAGnarok/issues/46) | #35–#40 | Epic R4 |

Series total: ~93–139 dev-days (S7 cancelled per owner: fresh-install only). The documents in this directory remain
the **analysis and design background** — problem quantification, ADRs,
the R3 dedup design authority — but where they conflict with the GitHub
tickets, the tickets win. Each file carries a banner stating exactly
what of it survives the pivot.

This directory is the master plan for redesigning the indexing/retrieval
backend along three axes requested by the product owner:

- **(a)** replace the pseudo-sparse lexical channel with a proper
  **BM25 + dense-vector hybrid**,
- **(b)** turn the always-on ColBERT stage into a **configurable, dynamic
  multi-token representation** system,
- **(c)** implement **email quotation de-duplication** that preserves
  enough quoted context for inline replies to stay interpretable.

Each epic lives in its own file with tickets and sub-tickets:

| File | Epic | Tickets |
|---|---|---|
| [R0-measurement-harness.md](R0-measurement-harness.md) | Measurement & evaluation harness (foundation — do first) | R0.1–R0.4 |
| [R1-bm25-vector-hybrid.md](R1-bm25-vector-hybrid.md) | BM25 + dense hybrid retrieval | R1.1–R1.6 |
| [R2-multitoken-representation.md](R2-multitoken-representation.md) | Configurable multi-token (late-interaction) subsystem | R2.1–R2.7 |
| [R3-email-quote-dedup.md](R3-email-quote-dedup.md) | Email quotation de-duplication with inline-reply context | R3.1–R3.7 |
| [R4-migration-rollout.md](R4-migration-rollout.md) | Migration, rollout, config deprecation, docs | R4.1–R4.6 |

Cross-cutting: [breaking-changes.md](breaking-changes.md) is the
R4.2 master inventory of retired/changed user-visible surfaces — the
backbone of the R4.5 migration guide. [drill.md](drill.md) (R4.3) is
the executed fresh-install rehearsal; [rollback.md](rollback.md) (R4.4)
is the failure-mode catalog with operator recovery commands, backed by
`scripts/disaster-drill.py`. [closeouts/SERIES.md](closeouts/SERIES.md)
(R4.6) is the final grading report — start there for the as-built
verdict. [verification/R67-verification-gaps.md](verification/R67-verification-gaps.md)
closes the audit verification gaps (real-ONNX bge-m3 measurements,
chunk-level dedup audit, marker-inline corpus traffic, mbox drill,
real-tokenizer accounting); [spikes/R3-scope-dedup-semantics.md](spikes/R3-scope-dedup-semantics.md)
records the cross-scope dedup ownership decision (#69).

---

## 1. Problem statement, quantified

### 1.1 Where the bytes go today

Per indexed chunk (defaults: 256–512 whitespace-tokens, 15% overlap,
BGE-M3 1024d dense, `max_colbert_tokens = 64`):

| Representation | Bytes/chunk | Residency | Share |
|---|---|---|---|
| dense f32 originals | 1024 × 4 B = **4 KiB** | memmap (cached) | ~10% |
| dense int8 quant (HNSW scoring copy) | ~**1 KiB** | pinned RAM | ~2.5% |
| dense HNSW graph (m=16) | ~0.1–0.2 KiB | pinned RAM | <1% |
| **colbert multi-vector, unquantized f32** | 64 rows × 128 × 4 B = **32 KiB** | memmap (cold) | **~80%** |
| sparse lexical (hashing tf) | ~0.1–0.5 KiB | on-disk | ~1% |
| payload + WAL/segment overhead | ~0.2–0.5 KiB | — | ~1% |
| SQLite `chunks.text` + `chunks_fts` copy | 2 × ~2–4 KiB | db file | (outside shard) |

The ColBERT multi-vector store is **~4/5 of all vector-store bytes** and
scales linearly with corpus size: a 1 GiB corpus of body text
(~140 M whitespace-words ≈ ~350 k chunks at ~400 tokens) carries roughly
**11 GiB** of ColBERT rows alone — a sustained ~13–15× storage
amplification of the source text before SQLite. On a 100 GiB mail
archive the index crosses into terabytes. The owner's assessment is
correct.

### 1.2 The quality side is worse than the storage side

The current implementation does not even buy quality proportional to
its cost — verified against the code:

1. **Truncated coverage** — `extract_colbert` in
   `crates/ragnarok-inference/src/onnx.rs` keeps only the *first*
   `min(n, max_colbert_tokens)` token rows. Chunks are 256–512 tokens;
   with the default cap of 64, **75–87% of the tokens in a typical chunk
   never participate in MaxSim at all**. Late interaction is effectively
   a first-paragraph feature.
2. **Lossy dimensional resampling** — `resample_row` (`onnx.rs:400`)
   reduces the model's native token rows (1024d for BGE-M3) to 128d by
   *strided picking* (`row[i * len/128]` — every 8th dimension, not even
   averaged, untrained, unvalidated). This is not ColBERT's learned
   projection; it is a dimensionality massacre.
3. **No quantization** — the dense side gets int8; the multi-vector side
   (16× more bytes) gets nothing.
4. **The sparse channel is strictly dominated** — `HashingEmbedder`'s
   sparse vector is term frequency over a 30 k FNV vocab: no IDF, no
   document-length normalization, and hash collisions conflate unrelated
   terms. Meanwhile a real **BM25 index already exists** — SQLite FTS5
   (`chunks_fts`, used as a third RRF channel and as `mode="lexical"`).
   We store and maintain two lexical channels, one of which is a strictly
   worse approximation of the other.
5. **FTS5 duplicates chunk text** — `chunks_fts` is a content-bearing
   table (`text, chunk_id UNINDEXED`), so every chunk's text is stored
   twice in SQLite on top of the shard copies.
6. **Thread-blind email ingestion** — bodies are indexed verbatim,
   including the entire quoted chain. In a thread of length *n*, the
   original message text is embedded and stored **O(n) times** (and the
   chain total O(n²)). Inline replies lose nothing today only because
   nothing is stripped — any naive quote-stripper would destroy them.
   `Message-ID`/`In-Reply-To`/`References` headers are not captured at
   all, so no thread structure is recoverable from the index.

### 1.3 Targets

These are the numbers the epics are jointly engineered to hit, measured
by the R0 harness on the synthetic mail corpus (R0.3):

| Metric | Today (est.) | Target |
|---|---|---|
| Shard bytes per GiB of email body text | ~13–15 GiB | ~~≤ 2 GiB~~ **re-baselined — see below** |
| Share of quoted duplication in mail corpora | 0% deduped | ≥ 80% of quoted-paragraph bytes indexed once |
| Recall@10 on golden set (general corpus) | baseline TBD by R0.4 | **no regression** (≥ baseline − 1 pt) |
| Recall@10 on inline-reply queries | (unmeasurable today) | established and held |
| Rescore latency p50 added per search | baseline TBD | ≤ 1.5× baseline with adaptive multivec — **met** (1.21–1.29×, R2.7) |

**Amplification target re-baselined (R2.7 measurement, issue #27).**
The original "≤ 2 GiB vector+index per GiB of body text (≤ 0.35 GiB
multivec-off)" target was a pre-measurement estimate and is **not
achievable** under the shipped stack: qdrant retains the fp32 vector
matrix on disk even when int8-quantized (~5 KB per 1024d point), and
postgres holds chunk text + BM25 stats + indexes (~7.5 KB/chunk)
against ~1 KB of chunked text per chunk in the ci corpus. Measured
`derived.amplification_vs_text` on the ci corpus (hashing embedder,
R0.1-calibrated estimator): **13.3× multivec-off, 15.8× adaptive,
17.5× fixed-64** — the multivec marginal cost is +19 %/+32 % over the
dense+BM25 floor. The durable targets that survive measurement are
the *relative* ones: multivec adaptive ≤ +25 % store over multivec-off
(met: +19 %), rescore latency ≤ 1.5× p50 (met), and quality
non-regression (met — every arm beats the dense+BM25 baseline). Full
evidence: `closeouts/R2-multivec.md` §3. R4 rollout docs should quote
these numbers, not the original target.

The non-negotiable constraint: **quality regression is a release
blocker even when storage targets are met** — the harness is the gate,
not vibes.

---

## 2. Target architecture

### 2.1 Retrieval pipeline (after R1 + R2)

```text
Query
  ├─► dense embedding (embedder of record: onnx | remote | hashing)
  │     └─► HNSW top-k            ─┐
  ├─► BM25 query (FTS5 or shard-native — decided by R1.1 spike)
  │     └─► inverted-index top-k  ─┤
  │                                ├─► weighted RRF (per-channel weights,
  │                                │    weights live in [search] config)
  │                                ▼
  │                     fused candidate pool (limit × 4, min 32)
  │                                │
  │        ┌───────────────────────┘  (only when multivec enabled for
  │        ▼                          the request AND data exists)
  │   multi-token MaxSim rescore — rows read from the sidecar
  │   multivec store, int8-dequantized, adaptive row counts,
  │   blend weight from config/request
  │        │
  │        ▼
  │   cross-encoder rerank (unchanged, optional)
  │        ▼
  │   MMR diversification (unchanged)
  │        ▼
  │   literal-match boost (unchanged)
  │        ▼
  └─► SearchHits
```

Key structural changes versus today:

1. **Two retrieval channels, not three** — the hashing-sparse channel is
   deleted; BM25 is the lexical channel of record.
2. **Multi-token vectors leave the shard.** MaxSim scoring is already
   application-side today (`VectorEngine::colbert_scores` does a batched
   `retrieve` + local `maxsim`) — the shard's multi-vector type is used
   as a dumb blob store that we cannot compress. A purpose-built
   **sidecar store** (append-only segments, SQLite index, int8
   quantization, adaptive row counts) replaces it. See ADR-2.
3. **Everything about late interaction is configuration**, not
   architecture: rows-per-chunk budget, token selection strategy,
   quantization, rescore weight, per-doc-type enablement, global off
   switch.
4. **Email ingestion gains a quote-aware transform** in front of the
   chunker (same choke point as `preprocess.rs`), plus thread-identity
   metadata capture in the parser. Displayed/streamed bytes are
   unaffected — originals are re-read on demand — so the transform can
   be aggressive about what gets *embedded* without touching what gets
   *viewed*.

### 2.2 Ingest pipeline (after R3)

```text
parse (email)
  └─► capture message-id / in-reply-to / references   (R3.1)
  └─► quote segmentation: typed spans, depth structure (R3.2)
  └─► per-paragraph normalized hashing                 (R3.3.1)
  └─► embedding-text construction:
        new content
        + inline-reply context windows (bounded)       (R3.4)
        + orphan quotes only                           (R3.3.3)
  └─► preprocess::clean (html/opaque-blob strip — reordered, R3.5.1)
  └─► chunk → embed (dense [+ multivec per config]) → index
  └─► quote registry update (hash → owner doc)         (R3.3.2)
```

---

## 3. Architecture decision records (summary)

Each epic file contains the full text of its ADR including rejected
alternatives; the decisions themselves are:

- **ADR-1 (R1.1): BM25 implementation** — spike decides between
  upgraded SQLite FTS5 (incumbent) and qdrant-edge native BM25
  (`ScoringQuery::Text` / `bm25_embed`, v0.9.0). Default expectation:
  FTS5 wins on storage (no payload duplication) and maturity; shard-native
  wins on scope pushdown. Decision criteria and measurement protocol are
  fixed in R1.1 *before* the spike runs.
- **ADR-2 (R2.1): multi-token storage** — sidecar store, not a shard
  named-vector. Rationale: scoring is already local, quantization is
  impossible inside the shard's retrieve path (quantization there covers
  the *index*, originals are still stored f32), compression is the entire
  point, and schema independence makes multivec config changes a sidecar
  rebuild instead of shard surgery.
- **ADR-3 (R3.3): quote dedup granularity** — per normalized *paragraph*,
  not per quoted block and not per document; exact-hash first, no
  fuzzy matching in v1. Order-independent, orphan-safe (unregistered
  content is always indexed), self-healing on owner deletion via forced
  reindex of dependent docs.
- **ADR-4 (R4.1): migration strategy** — reindex-driven, no in-place
  shard surgery for the v1→v2 transition beyond best-effort
  `DeleteVectorName`; versioned store schema recorded in
  `runtime_settings`; configs deprecated over one release with warnings,
  never silently ignored (project rule: unknown keys must fail).

ADRs are **proposed**, not ratified: each has a dedicated ticket whose
done-condition is the owner's sign-off after reading the evidence
(spike measurements). If a spike contradicts the expectation, the ADR
changes before implementation continues — that is what the spikes are
for.

---

## 4. Ticket index

Priorities: **P0** foundation/blocker, **P1** core deliverable,
**P2** enhancement/follow-up. Estimates are ideal-dev-days for one
engineer, *rough* — they exist to sequence work, not to promise dates.
Dependencies reference ticket ids; epics otherwise run in parallel
tracks where noted.

### Epic R0 — Measurement & evaluation harness (all P0)

| Ticket | Title | Est. | Depends on |
|---|---|---|---|
| R0.1 | Storage amplification reporter (`inspect storage` + endpoint) | 2–3 | — |
| R0.2 | Golden-set evaluation harness (`ragnarok eval`) | 3–4 | — |
| R0.3 | Synthetic email-thread corpus generator | 3–4 | — |
| R0.4 | Baseline measurement report on current `main` | 1–2 | R0.1, R0.2, R0.3 |

### Epic R1 — BM25 + dense hybrid

| Ticket | Title | P | Est. | Depends on |
|---|---|---|---|---|
| R1.1 | ADR-1 spike: FTS5 vs shard-native BM25 | P0 | 2–3 | R0.2 |
| R1.2 | FTS5 upgrade (external content, tokenizer, query builder, tuning) | P0 | 4–5 | R1.1 |
| R1.3 | Retire the sparse-hashing channel end-to-end | P0 | 3–4 | R1.2, R4.1 |
| R1.4 | Weighted fusion + channel configuration surface | P1 | 2–3 | R1.3 |
| R1.5 | Scope-aware BM25 candidate pushdown | P2 | 2–3 | R1.1 |
| R1.6 | Retrieval regression gate in CI | P1 | 1–2 | R0.2, R1.4 |

### Epic R2 — Configurable multi-token representation

| Ticket | Title | P | Est. | Depends on |
|---|---|---|---|---|
| R2.1 | ADR-2: sidecar store design + qdrant-edge capability verification | P0 | 1–2 | — |
| R2.2 | Multivec sidecar store (format, int8, GC, mmap reader) | P0 | 5–8 | R2.1 |
| R2.3 | Embedder contract v2 (`Embedding{dense, multivec?}`) | P0 | 3–4 | R2.1 |
| R2.4 | Token-selection strategies + adaptive row budget | P1 | 3–4 | R2.2, R2.3 |
| R2.5 | Config surface, staleness detection, search wiring | P1 | 2–3 | R2.3 |
| R2.6 | Mode matrix measurement → default selection | P0 | 2–3 | R0.2, R2.4, R2.5 |
| R2.7 | Binary quantization experiment (optional) | P2 | 2–3 | R2.6 |

### Epic R3 — Email quotation dedup + inline context

| Ticket | Title | P | Est. | Depends on |
|---|---|---|---|---|
| R3.1 | Thread-identity headers (parser + metadata) | P0 | 1–2 | — |
| R3.2 | Quote segmentation engine (+golden fixtures) | P0 | 5–8 | R0.3 |
| R3.3 | Cross-document quote dedup + registry + owner-deletion healing | P0 | 5–8 | R3.2 |
| R3.4 | Inline-reply context preservation | P0 | 3–4 | R3.2 |
| R3.5 | Pipeline/chunker integration, config, metrics | P1 | 3–4 | R3.3, R3.4 |
| R3.6 | Verification: recall regression + storage re-measurement | P0 | 2–3 | R3.5, R0.2 |
| R3.7 | mbox splitting investigation/fix | P2 | 1–3 | — |

### Epic R4 — Migration, rollout, docs

| Ticket | Title | P | Est. | Depends on |
|---|---|---|---|---|
| R4.1 | Store schema versioning + boot migrations | P0 | 2–3 | — |
| R4.2 | Config deprecation window (`max_colbert_tokens`, `colbert_weight`) | P1 | 1 | R2.5 |
| R4.3 | Reindex-driven migration path + UI progress surface | P0 | 2–3 | R1.3, R2.5, R3.5 |
| R4.4 | UI updates (Embedding tab, search mode exposure) | P2 | 2–3 | R4.3 |
| R4.5 | Documentation: AGENTS.md, README, user-facing migration guide | P1 | 1–2 | R4.3 |
| R4.6 | Rollback strategy + one-release legacy reader | P1 | 1–2 | R4.1 |

**Suggested sequencing:** R0 first (it gates every measurement claim);
then R1 and R3 in parallel (independent codebases areas — store vs
crawler), R2 after R2.1 can start immediately but its measurement
(R2.6) wants R0 in place; R4.1 early because R1.3 depends on it;
R4.3/R4.5 close the series. R3 multiplies the win of R2 on mail
corpora — less unique text to embed, fewer rows to store.

**Rough effort roll-up** (ideal-dev-days, one engineer, excluding
review): R0 ≈ 9–13 · R1 ≈ 14–20 · R2 ≈ 18–27 · R3 ≈ 20–32 ·
R4 ≈ 9–14 — series total ≈ **70–106**. Two-thirds of the variance is
in the two deep-build tickets (R2.2 sidecar store, R3.2/R3.3
segmentation+dedup); they are also the highest-value tickets in the
series, which is the correct place for variance to live.

---

## 5. Cross-cutting design notes

### 5.1 The embedding contract change is deliberately staged

`EmbeddingTriple{dense, sparse, colbert}` dies in two steps so the
epics don't block each other: R1.3 stops *consuming* `sparse` (field
kept, always empty) while R2.3 replaces the type with
`Embedding{dense, multivec: Option<MultiVec>}`. Both steps are
mechanical but touch every embedder + tests — they are separate tickets
precisely so each stays small and reviewable.

### 5.2 Scope enforcement must never weaken

Every retrieval change re-verifies the current invariant: callers
narrow, never widen (`effective_search_scope` intersection), shard
filters push `doc_id` down where possible, enrichment re-checks
`perm.allows`, and streaming 404s out-of-scope ids. The BM25 channel is
currently post-filter-only at enrichment; R1.5 investigates pushdown
but **must not ship a regression in starvation behavior** — acceptance
includes a deny-scope-heavy test corpus measurement.

### 5.3 What deliberately does *not* change

- Dense retrieval (HNSW + int8, model registry, provisioning) — untouched.
- The cross-encoder reranker stage — untouched (it rescores text, not
  vectors; it benefits from every upstream improvement for free).
- MMR, PRF/HyDE, exact-match boost — untouched surfaces; the fusion
  rewrite must preserve their semantics.
- Read-only IMAP contract, remote-source non-copying rule, auth/scope
  model, audit log — orthogonal.

### 5.4 German-corpus reality check

The corpus evidence (German UI, German test strings) means the lexical
channel design must not be English-only: FTS5 `unicode61` folding is
language-neutral but compounds ("Wartungsvertrag") don't substring-match;
stemming is a config decision per language, not a default. R1.2.2 owns
this explicitly, and the R0.3 corpus generator must emit German as well
as English threads or the harness will lie to us.

### 5.5 Storage budget arithmetic (sanity check on targets)

After R1+R2 with `multivec=adaptive/int8` at ~16 rows avg/chunk:
128 B rows → ~2 KiB/chunk + dense ~5 KiB + BM25/FTS ~1× text —
≈ **1.5–2 GiB per GiB of corpus text**, dominated no longer by vectors
but by the text copies we intentionally keep (hit display, reranker).
With multivec off: ~0.3–0.5 GiB. Quote dedup then divides the *input*
side for mail corpora — the two multiplicative wins stack, which is why
the target in §1.3 is aggressive but arithmetic, not aspirational.
