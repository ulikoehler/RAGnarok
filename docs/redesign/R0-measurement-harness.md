# Epic R0 — Measurement & evaluation harness

> **STATUS — design background, superseded as plan of record.** This
> document predates the postgres pivot (`PG0-storage-architecture-decision.md`).
> The implementation-facing ticket series now lives in **GitHub issues**
> — epic R0: [#42](https://github.com/ulikoehler/RAGnarok/issues/42), tickets #9–#12. Where this document conflicts with the GitHub tickets, the
> tickets win. Most of this epic survives the pivot intact — only the storage
> reporter's measurement targets change (postgres+qdrant instead of
> sqlite files).

**Priority: P0 — this epic gates everything.** Every other epic's
acceptance criteria are numbers produced by this harness. Building the
redesign without it means arguing about recall and storage from
anecdote; the project has no measurement infrastructure today beyond
`benchmark` (which measures *embedding throughput*, not retrieval
quality or storage cost).

Nothing in this epic changes production behavior — it is additive
tooling (CLI subcommands, a stats endpoint extension, corpus
generators, fixture data). It can land incrementally and independently
of the redesign proper.

---

## R0.1 — Storage amplification reporter

**Priority:** P0 · **Estimate:** 2–3 days · **Depends on:** —

### Context

Nobody can currently answer "what does one GiB of source text cost me
on disk, broken down by representation?" The answer is needed (a) to
baseline the §1.3 targets in the redesign README, (b) per-source, so a
user can see that their IMAP source costs 14× while their PDF corpus
costs 4×, and (c) continuously, because multivec-mode changes (R2) and
quote dedup (R3) must show up as falling numbers.

Today the data exists but is scattered: the shard directory is opaque
segment files, SQLite page counts are queryable, `EngineStats` exposes
only *counts* (`dense_points`, `sparse_docs`, `colbert_docs` — all the
same number, which itself tells the story).

### Design

New read-only inspection surface in three places, same data source:

1. **`MetadataDb` extension** (`crates/ragnarok-store/src/metadata.rs`):
   - `PRAGMA page_count`/`page_size` for total db bytes,
   - per-table byte estimates via `dbstat` when available
     (`PRAGMA compile_options` check — `dbstat` is compiled into
     standard SQLite but must be verified, fallback: row counts × avg
     row length sampled),
   - `chunks` vs `chunks_fts` text duplication quantified explicitly:
     `SELECT SUM(LENGTH(text)) FROM chunks` vs the same on `chunks_fts`.
2. **Shard directory walker** (`crates/ragnarok-store/src/vector/mod.rs`
   or a new `inspect.rs`): qdrant-edge does not expose per-vector-name
   byte accounting through `shard.info()` (verify — if it does, use it),
   so walk `data/vectorstore/**` segment files. Segment file *naming*
   encodes the vector type in qdrant-edge's storage layout — part of
   this ticket is reverse-engineering that layout from the crate source
   and documenting it; if file-level attribution is impossible, report
   total shard bytes + derived per-chunk averages and document the
   limitation honestly rather than inventing numbers.
   **Fallback with full attribution:** create a *throwaway* shard,
   upsert N synthetic triples, measure growth per representation by
   ablation (dense-only, dense+sparse, all three) at harness-build time —
   a calibration constant shipped in the report. Marked clearly as
   modeled, not measured.
3. **Surfaces:**
   - CLI: `ragnarok inspect storage --data-dir ./data` — table of bytes
     per representation, per-source breakdown (JOIN chunks → documents
     → source), amplification ratio `shard_bytes / source_bytes`
     (source bytes = `SUM(documents.size)` per source),
   - REST: extend `GET /api/v1/system/stats` (or a new
     `GET /api/v1/stats/storage`, admin) with the same JSON,
   - metrics: `ragnarok_storage_bytes{kind="dense|colbert|sparse|fts|meta"}`
     gauges for Prometheus.

### Sub-tickets

- [ ] R0.1.1 — `dbstat` availability probe + per-table byte accounting in
      `MetadataDb` (with fallback estimator + unit tests on a seeded db)
- [ ] R0.1.2 — shard directory walker; investigate qdrant-edge 0.9
      segment layout from crate source; document what is attributable
      vs not; implement the ablation calibration if needed
- [ ] R0.1.3 — aggregation struct `StorageReport` in `ragnarok-core`
      (serde, so CLI/REST/metrics share it): per-representation bytes,
      per-source rows, amplification ratios, chunk/doc counts
- [ ] R0.1.4 — CLI surface (`src/main.rs` — follows existing subcommand
      conventions, human table + `--json`)
- [ ] R0.1.5 — REST endpoint + Prometheus gauges
      (`crates/ragnarok-server/src/metrics.rs` — hand-rolled exposition
      format already exists, follow it)

### Acceptance criteria

- On a seeded corpus (use the R0.3 generator): report shows colbert
  bytes within 15% of the analytically expected `rows × 128 × 4`
  (validates the walker/calibration against ground truth we control).
- Report on an empty data dir shows zeros, not errors.
- `--json` output is stable-schema (snapshot test in `tests/`).

### Test plan

Unit: seeded `MetadataDb` byte accounting matches `SUM(LENGTH)`.
Integration: index 100 synthetic docs, assert amplification ratio is
in the expected 5–20× band and colbert share > 50% (today's reality —
the number this epic exists to later *shrink*; the test gets updated
when the redesign lands, which is the point).

### Risks / open questions

- qdrant-edge file layout is an implementation detail of the crate —
  version-pin the reverse engineering note to 0.9.0 and re-verify on
  upgrades (add a comment at the walker site).

---

## R0.2 — Golden-set evaluation harness (`ragnarok eval`)

**Priority:** P0 · **Estimate:** 3–4 days · **Depends on:** —

### Context

"Recall regression" is the release gate for R1/R2/R3 (README §1.3) but
no recall measurement exists at all. This ticket builds the standard
IR-harness loop: corpus + golden queries → run searches → score
judgments → report metrics. It must run against a live data dir
(black-box, measures what users get) and support A/B comparison of two
data dirs or two configs.

### Design

**Golden set format** (JSON, versioned):

```json
{
  "version": 1,
  "name": "mail-corpus-v1",
  "queries": [
    {
      "id": "q001",
      "query": "Wartungsvertrag Laufzeit SHM-31",
      "relevant": [
        {"path_fragment": "thread-04/msg-012.eml", "grade": 2,
         "needle": "24 Monate"}
      ],
      "tags": ["de", "exact-term"]
    }
  ]
}
```

- `path_fragment` substring-matches the document path (corpora are
  generated, so paths are deterministic); `grade` 0–2 (2 = highly
  relevant) for nDCG; optional `needle` substring must appear in the
  hit's chunk text for the hit to count — guards against
  right-document-wrong-content false positives, which matter hugely for
  the inline-reply evaluation in R3.6.
- Tags enable sliced reporting (recall on `inline-reply` queries vs
  `exact-term` queries etc.).

**Runner:** `ragnarok eval --data-dir ./data --golden golden.json
 [--eval-name X] [--k 10] [--mode hybrid] [--search-overrides JSON]`
- executes every query through `SearchEngine::search_scoped` directly
  (in-process, not HTTP — a daemon is not required; follow how
  `ragnarok search` already boots the store read-only-ish),
- metrics: recall@k (k ∈ {1,5,10}), MRR@10, nDCG@10 with grades,
  latency p50/p95 per query,
- output: human table + machine JSON (`--out report.json`) including
  git hash, embedder name, config digest — reports must be comparable
  across commits, so they record the environment.
- A/B mode: `--baseline report-a.json` prints deltas per query + per
  tag slice, with a thresholded verdict line (`PASS`/`FAIL` at
  configurable tolerance) — this is the CI gate input (R1.6).

**Corpus ingestion path:** eval needs the corpus *indexed* first.
Follow the existing `digest`/`index` CLI commands; document the exact
invocation sequence in the harness README inside `tests/eval/`.

### Sub-tickets

- [ ] R0.2.1 — golden-set serde schema + loader + validation (unknown
      keys rejected, duplicate query ids rejected — same strictness
      culture as config parsing)
- [ ] R0.2.2 — metric implementations (recall@k, MRR, nDCG) as pure
      functions + unit tests with hand-computed examples
- [ ] R0.2.3 — eval runner wiring: boot embedder + store the way
      `ragnarok search` does, run queries, score, report
      (`src/main.rs` new subcommand)
- [ ] R0.2.4 — report serialization + A/B delta mode + PASS/FAIL verdict
- [ ] R0.2.5 — search-override pass-through: the eval must be able to
      tweak `SearchRequest` fields (`colbert_weight`, candidate counts,
      `mode`) without reindexing — this is what makes R2's mode-matrix
      measurement (R2.6) cheap. Overrides apply to the *request*, not
      the index.

### Acceptance criteria

- A golden set of 3 queries over a 5-doc toy corpus reproduces
  hand-computed recall/MRR/nDCG exactly (unit test).
- Running the harness twice on the same data dir produces identical
  metrics (determinism — the hashing embedder makes this tractable).
- A/B mode exits non-zero on regression beyond tolerance (CLI contract
  for CI).

### Risks / open questions

- ONNX-eval variant: hashing-embedder determinism makes CI stable, but
  recall numbers on hashing are meaningless as *semantic* quality
  proxies. Resolution: harness is embedder-agnostic; CI uses hashing
  for determinism, release-gating measurements (R2.6, R3.6) run ONNX.
  Document this explicitly in the harness README or someone will
  "optimize" hashing-recall numbers that mean nothing.

---

## R0.3 — Synthetic email-thread corpus generator

**Priority:** P0 · **Estimate:** 3–4 days · **Depends on:** —

### Context

Both the storage measurement (R0.4) and the entire R3 verification
strategy need a corpus that looks like real mail traffic: threaded
replies with nested quoting, inline answers, forwards, signatures,
mailing-list footers, multilingual attribution lines, HTML-only mails,
top-posts, and pathological cases. Real mail corpora are private; the
generator must synthesize one **deterministically** (seeded) so harness
runs are reproducible.

### Design

`ragnarok genmail --out corpus/ [--seed 42] [--threads 40] [--depth 8]
[--langs de,en,fr] [--inline-rate 0.4]` (final flags TBD in
implementation) writing `.eml` files + a `manifest.json` recording per
message: thread id, position, which paragraphs are new vs quoted,
which inline answers exist and what they answer — **the manifest is
the ground truth** both for golden-set generation and for R3's
segmentation unit tests.

Content generation: template-driven, not Markov noise — paragraphs are
drawn from a fixed pool of domain-flavored sentences (contracts,
support tickets, project planning; de/en/fr variants) with unique
"needle" sentences planted per thread (`needle-047: der Sensor SHM-31
braucht Firmware 2.3`) so relevance judgments are objective, not
vibes. Inline answers are generated as direct responses to a specific
quoted paragraph, and the manifest records *which* — R3.4's context
preservation is evaluated exactly on these.

Structure variants the generator must emit (each is a segmentation
test fixture for R3.2 too):

- plain-text replies, `>`-prefixed quoting, depths 1–4,
- inline/interleaved replies (answer paragraphs between quoted
  paragraphs),
- top-posting with full chain below (the O(n²) duplication case),
- Outlook style: `-----Original Message-----` /
  `-----Ursprüngliche Nachricht-----` + `From:/Von:` + `Sent:/Gesendet:`
  header blocks, `________________________________` separators,
- Gmail/Apple-style attribution: `On <date>, <name> wrote:` /
  `Am <date> schrieb <name>:` / `Le <date>, <name> a écrit :`,
- `---------- Forwarded message ----------` chains,
- signatures (`-- \n` delimiter and undelimited loose sign-offs),
  mailing-list footers,
- HTML-only multipart/alternative messages with `<blockquote>` quoting
  (exercises the html-strip boundary — expectation setting for R3.2.6),
- one pathological case: base64 blob leakage + giant URL, verifying
  `preprocess`/`strip_opaque_blobs` still composes with quote handling.

### Sub-tickets

- [ ] R0.3.1 — generator CLI + deterministic RNG (seeded; same seed →
      byte-identical corpus, test asserts hash stability)
- [ ] R0.3.2 — structure emitters per MUA style (list above), each with
      manifest ground truth
- [ ] R0.3.3 — golden-set generator: derive `golden.json` from the
      manifest — needle queries, exact-term queries, and the critical
      `inline-reply` query family ("what did they answer to X")
- [ ] R0.3.4 — scale knob validation: at 40 threads × depth 8 the corpus
      is large enough to show threading duplication effects in storage
      measurements (measure and record: ratio of total body bytes to
      unique-paragraph bytes — expect ~4–8× amplification, i.e. the
      corpus really is the O(n²) shape)

### Acceptance criteria

- Generated corpus parses cleanly through `EmailParser` for every file
  (fixture test in the crawler crate).
- Manifest ground truth validated: for a sample thread, hand-inspection
  of one `.eml` per MUA style matches the manifest.
- Golden set has ≥ 30 queries incl. ≥ 8 tagged `inline-reply`, in at
  least de+en.

### Risks / open questions

- Synthetic text is stylistically uniform — recall numbers on it are
  *comparative* (config A vs config B), not absolute quality claims.
  Mitigate by recording corpus provenance in every report and never
  publishing absolute numbers externally. A small real-mailspot check
  is R3.6.3 (opt-in, manual).

---

## R0.4 — Baseline measurement report

**Priority:** P0 · **Estimate:** 1–2 days · **Depends on:** R0.1, R0.2, R0.3

### Context

The redesign's before/after claims need a frozen "before". This ticket
is not code — it is the disciplined act of measuring current `main`
and committing the report.

### Sub-tickets

- [ ] R0.4.1 — index the R0.3 corpus (plus a small mixed pdf/text
      corpus for the non-mail slice) with current defaults, both
      hashing and (if hardware allows) ONNX bge-m3; record data-dir
      sizes via R0.1
- [ ] R0.4.2 — run the golden set; record recall@k/MRR/latency per
      backend; store `baseline-{hashing,onnx}.json` under
      `tests/eval/baselines/`
- [ ] R0.4.3 — write `docs/redesign/BASELINE.md`: numbers, environment
      (CPU/RAM/OS/commit), per-representation byte breakdown, the
      colbert share, threading-duplication measurement — this document
      is the anchor every later epic cites in its "evidence" section

### Acceptance criteria

- `BASELINE.md` exists, is reproducible by a documented command
  sequence, and every number in it traces to a committed report JSON.

---

## Epic-level risks

- **Harness gaming**: once metrics exist, later tickets will
  (unconsciously) optimize for them. Mitigation: the golden set is
  versioned; any edit to it in a redesign PR requires explicit
  justification in the PR description. Note this rule in `BASELINE.md`.
- **Scope creep**: the harness is tooling, not product — resist adding
  features (dashboards, trend DBs). JSON files + git are the trend DB.
