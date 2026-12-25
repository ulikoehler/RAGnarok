# Epic R2 — Configurable multi-token representation

> **STATUS — design background, superseded as plan of record.** This
> document predates the postgres pivot (`PG0-storage-architecture-decision.md`).
> The implementation-facing ticket series now lives in **GitHub issues**
> — epic R2: [#44](https://github.com/ulikoehler/RAGnarok/issues/44), tickets #21–#27. Where this document conflicts with the GitHub tickets, the
> tickets win. **The sidecar-store design (old R2.2) is dead** — qdrant
> server ≥1.19 does multivectors natively with turbo4 compression.
> What survives fully: the problem analysis, the configurability
> design (selection strategies, budgets, doc-type matrix), and the
> quality bars.

Turns the fixed, always-on, unquantized, first-64-tokens ColBERT stage
into a **configurable late-interaction subsystem**: adjustable row
budgets, token-selection strategies, quantization, per-doc-type
enablement, an honest off switch — with storage as a first-class
output metric rather than an accident.

**Current state recap** (verified facts the design is built on):
- `colbert` is a 128d multi-vector in the shard, MaxSim comparator,
  m=0 (no index), `Memory::Cold`, **no quantization**
  (`vector/mod.rs:114-141`). Scoring does not use the shard's
  comparator at all: `colbert_scores` does one batched `retrieve` and
  computes `maxsim` locally (`vector/mod.rs:346`). **The shard is
  already just a blob store for these rows** — the central observation
  behind ADR-2.
- ONNX rows come from `colbert_vecs`/`last_hidden_state` resampled
  1024d→128d by strided picking (`resample_row`, `onnx.rs:400`) and
  truncated to the first `max_colbert_tokens` (default 64) tokens
  (`extract_colbert`, `onnx.rs:509`).
- The rescore stage blends `rrf_norm * (1 - colbert_weight) + maxsim *
  colbert_weight` over `limit*4 min 32` fused candidates
  (`engine.rs`, `colbert_weight` default in `model.rs:872`).

---

## R2.1 — ADR-2: multi-token storage architecture

**Priority:** P0 · **Estimate:** 1–2 days · **Depends on:** —

### Decision to ratify

**Proposal: sidecar store.** Token vectors leave the shard entirely
and live in a purpose-built store under `data_dir/multivec/`.
Alternatives considered:

| Option | Verdict | Why |
|---|---|---|
| A. Keep shard multi-vector as-is | rejected | no compression possible; storage is the problem |
| B. Shard multi-vector + qdrant quantization config | rejected | qdrant-style quantization compresses the *index copy*; the retrievable originals stay f32 — since we score locally after retrieve, originals are what we store, so this saves nothing. Verify during this ticket (read the crate source, don't trust this summary) |
| C. Smuggle int8 into f32 rows / app-level quantization inside shard rows | rejected | hacky, fights the type system, still pays WAL/segment overhead per point, couples multivec lifetime to shard schema |
| D. **Sidecar store** | **proposed** | scoring is already application-side; full control over encoding (int8/binary/pq), row counts, compaction; shard schema shrinks to dense-only → simpler migrations; multivec rebuilds never touch the shard |

Before ratification, verify in the qdrant-edge 0.9.0 source:
- [ ] whether `EdgeVectorParams.quantization_config` on a multivector
      affects stored retrievable bytes (expectation: no)
- [ ] whether multi-vector storage has additional per-point overhead
      worth knowing about (row-count headers etc.)
- [ ] confirm `EdgeShard::load` tolerates a config *without* `colbert`
      on a shard that has colbert data (same test as R1.3.3 needs for
      `lexical` — do both in one shard-evolution test matrix)

### Deliverable

`docs/redesign/ADR-2-multivec-sidecar.md`: decision, evidence,
file-format sketch (handed to R2.2), migration interaction notes
(handed to R4.1). Owner sign-off gates R2.2.

---

## R2.2 — Multivec sidecar store

**Priority:** P0 · **Estimate:** 5–8 days · **Depends on:** R2.1

### Design (initial sketch — ADR-2 may amend)

```text
data_dir/multivec/
  segments/
    000001.mvq        append-only segment files
    000002.mvq
  (index lives in SQLite — table multivec_index)
```

**Segment layout** (little-endian, all offsets 64-bit):

```text
[header: magic "RGMV1\0\0\0" | flags]
record* :
  [chunk_uuid 16B][row_count u16][dim u16][qtype u8][reserved 3B]
  [scale0 f32 … scaleN f32]           per-row scales (int8 mode)
  [row0 int8×dim][row1 int8×dim]…     quantized rows, contiguous
```

**SQLite index** (`metadata.rs` migration, follows existing patterns):

```sql
CREATE TABLE multivec_index (
    chunk_id TEXT PRIMARY KEY,
    segment INTEGER NOT NULL,
    offset INTEGER NOT NULL,
    rows INTEGER NOT NULL,
    bytes INTEGER NOT NULL,
    live INTEGER NOT NULL DEFAULT 1
);
CREATE TABLE multivec_meta (k TEXT PRIMARY KEY, v TEXT NOT NULL);
-- meta: config hash, schema version, segment high-water mark
```

Why SQLite for the index: crash consistency rides the existing db
(WAL), deletes are transactional with chunk deletion, and the
alternative (per-segment index files) reinvents compaction bookkeeping
we get for free.

**Encoding — int8 per-row scalar quantization:**
`row_q[i] = round(row[i] / scale)` with `scale = max_abs/127` per row.
Rows are L2-normalized before quantization; scoring reconstructs as
`dot(q, d) ≈ scale_d * Σ q[i]·dq[i]` — int8×f32 dot in practice
(convert row to f32 once per scoring pass; rows are 128 B, conversion
is noise compared to the memory fetch). Accuracy expectation from the
literature: int8 MaxSim loses <1% recall versus f32 at 128d — **this is
an assumption to verify on the golden set in R2.6, not a fact**; the
store format leaves `qtype` extensible so f32 storage stays possible
for the measurement matrix.

**Writer/reader semantics:**
- writes: append records to the active segment, insert index rows in
  the same SQLite transaction as `replace_chunks` (consistency: vectors
  never reference chunks that don't exist; orphan records on crash are
  harmless garbage collected by compaction — document why)
- reads: `scores(ids, query_rows)` — resolve index rows, mmap-read
  records, dequantize + MaxSim batched; same call shape as today's
  `colbert_scores` so `engine.rs` swaps implementation, not logic
- deletes: `live=0` in the chunk-deletion tx (O(1)); no segment
  rewriting on the hot path
- compaction: when `dead_bytes/live_bytes` in a segment exceeds 50%,
  rewrite live records into a fresh segment and flip index rows
  transactionally, then delete the old file; runs in the same
  maintenance window as snapshot/flush — wire to `engine.snapshot()`
  initially, own scheduling later if needed
- memory: pure mmap/cold reads — no pinned RAM, consistent with the
  rescore-only access pattern (touched for ≤ 32–128 candidates/query)

**Concurrency:** single writer (the ingest pipeline — same as shard
WAL), readers take mmap snapshots; segment files are immutable once
sealed, so no read/write locking beyond the SQLite index lookup.

### Sub-tickets

- [ ] R2.2.1 — segment format + writer (append, fsync policy matching
      the shard's flush cadence) + property tests: random
      write/read round-trips, including partial-torn-tail recovery
      (truncated last record is ignored, never fatal — WAL-less
      append-only formats live and die by this)
- [ ] R2.2.2 — SQLite index + transactional integration with
      `index_document`/`delete_document` in `engine.rs` (dead-marking
      on delete incl. the `#att:` cascade)
- [ ] R2.2.3 — int8 quantize/dequantize + MaxSim scorer; unit tests:
      quantization error bounds (cosine drift < ε on random rows),
      scoring equivalence with f32 reference within tolerance
- [ ] R2.2.4 — mmap reader + batched `scores()` matching the
      `colbert_scores` signature; fallback behavior when a chunk has
      no record (multivec off at index time, or pre-migration doc):
      score contribution 0, exactly like today's missing-row path
- [ ] R2.2.5 — compaction: dead-ratio scan, rewrite, transactional
      flip, crash-in-the-middle safety (new segment is orphaned →
      re-scan next boot; old file deletion is last)
- [ ] R2.2.6 — `inspect storage` integration (R0.1): multivec bytes
      reported per segment, live/dead split

### Acceptance criteria

- Fuzz-ish property test: 10k random chunks written/deleted/compacted
  in random order, final state reads back exactly the live set.
- Kill −9 resilience: crash between segment append and index commit
  leaves either a fully-indexed record or ignorable garbage, never a
  half-readable record (test with truncated files).
- Storage measured on R0 corpus: int8 rows at 16 rows/chunk ≤
  `16 × (128 + 4) B + overhead` per chunk — compare against the
  32 KiB/chunk status quo in the PR evidence.

### Risks / open questions

- mmap of growing append files: re-map on segment seal only, never
  remap the active segment per query (reader uses the index length,
  not file metadata).
- Windows/locking nuances on delete-while-mmapped — compaction deletes
  old segments; this project targets Linux primarily but the codebase
  is portable Rust: gate file deletion behind "all readers use the new
  index" (SQLite tx ordering gives this; note the platform caveat in
  code).

---

## R2.3 — Embedder contract v2: `Embedding{dense, multivec?}`

**Priority:** P0 · **Estimate:** 3–4 days · **Depends on:** R2.1
(lands after R1.3's sparse-consumption removal; the two tickets
together are the contract migration)

### Context

`EmbeddingTriple` (`ragnarok-core/model.rs:170`) is the wrong shape for
the target world: sparse is dead (R1), colbert must become optional
and parameterized. New contract:

```rust
pub struct Embedding {
    pub dense: Vec<f32>,                 // dim = model, L2-normalized
    pub multivec: Option<MultiVec>,      // None = backend/config off
}
pub struct MultiVec {
    pub rows: Vec<Vec<f32>>,             // f32 at the embedder boundary —
}                                        // quantization is the store's job
```

Key design decisions embedded here:
- quantization happens **at the store boundary**, not in embedders —
  embedders stay pure inference; the sidecar owns encodings (testable
  independently, and the same embedder can feed different store configs)
- `Option` is per-embedding, not per-backend: a backend can decline
  per-text (e.g. empty text) and the *remote* backend declines always —
  document that remote users get hybrid-without-multivec unless the
  server is local, closing the gap created today where remote fakes
  colbert rows through the hashing embedder (see `remote.rs` docs —
  that hybrid glue gets *deleted*, replaced by an honest `None`)
- the trait surface (`embed`, `embed_query`, `embed_batch`,
  `dense_dim`, …) is unchanged otherwise

### What each backend does

- **hashing**: keeps producing multivec rows (deterministic pseudo
  rows — the entire store/rescore test suite depends on having *some*
  multivec-capable zero-dependency backend); honors the configured row
  budget/selection trivially since its "tokens" are whitespace words
- **onnx**: real token rows — extraction moves from "first N" to the
  selection strategies in R2.4; **the 1024d→128d resample is replaced
  by a configurable target dim** with `native` (1024, no resample) as
  an option — note this interacts with storage: native-dim rows are
  8× the bytes of 128d rows *even at int8*, so the mode matrix (R2.6)
  must decide whether native-dim quality even justifies existence as a
  supported config. Spike first, support only what measurement
  justifies.
- **remote**: `None`, always. Documented behavior change: hybrid +
  BM25 still work; late interaction is simply absent (it was pseudo
  before — nobody loses real capability, but the honest downgrade must
  be visible in `/inference` status).

### Sub-tickets

- [ ] R2.3.1 — core type change + mechanical propagation (all
      embedders, pool, engine, tests — expect the biggest diff of the
      epic; keep it behavior-preserving: same rows in, same scores out,
      verified by the existing test suite plus a store-level golden
      roundtrip)
- [ ] R2.3.2 — onnx extraction refactor: row extraction returns
      *token-aligned* rows with their token positions (needed for
      selection strategies — currently positions are implicit first-N);
      padding/attention-mask handling documented (real token count `n`
      already exists in the batch loop)
- [ ] R2.3.3 — `VectorEngine` shard schema drops `colbert` (migration
      test shared with R1.3.3/R2.1); `upsert` signature changes to the
      new type; dense-only shard
- [ ] R2.3.4 — rescore rewiring: `engine.rs` reads from the sidecar
      store trait object (`Arc<dyn MultiVecStore>`) instead of
      `vectors.colbert_scores`; missing-data behavior per R2.2.4
- [ ] R2.3.5 — fake-colbert deletion in remote embedder + `/inference`
      reporting of multivec capability per backend

### Acceptance criteria

- Full workspace test suite green with no test deleted (updated, yes —
  deleted, no: every behavioral test must have a v2 counterpart).
- Eval harness: dense+multivec pipeline on hashing backend reproduces
  baseline recall within noise (mechanical-change proof).

---

## R2.4 — Token-selection strategies + adaptive row budget

**Priority:** P1 · **Estimate:** 3–4 days · **Depends on:** R2.2, R2.3

### Context — the actual "dynamic" in the requirement

Today: first 64 tokens, period. A 512-token chunk gets 12.5% coverage,
biased to its head. The redesign makes row count and *which rows* a
function of the chunk and the corpus:

**Row budget modes** (`inference.multivec.rows`):
- `fixed N` — first-N, today's behavior, baseline for comparison
- `adaptive` — `rows = clamp(ceil(tokens × ratio), min, max)` with
  defaults ratio ≈ 0.1, min 8, max 64: coverage scales with chunk
  length instead of truncating it. This is the default candidate.

**Selection strategies** (`inference.multivec.selection`):
1. `first` — status quo
2. `uniform` — stride sampling: token positions spread evenly across
   the sequence; full-length coverage at any budget; trivially
   deterministic
3. `importance` — keep the highest-value tokens: scoring signal in
   priority order: (a) BGE-M3 `sparse_vecs` lexical-importance head
   when the model graph exposes it (it is literally a trained
   per-token importance weight — currently computed then thrown away
   by `extract_sparse`!), (b) corpus IDF rarity via the BM25 channel's
   statistics as fallback, (c) stopword/ POS-ish heuristics as last
   resort. Always include first/last rows regardless of score
   (positional anchors — cheap insurance, validate in eval)
4. (stretch, R2.4.4 only if time permits) attention-weight rollout —
   only if the ONNX graphs expose attention matrices cheaply;
   investigate-and-probably-reject, timeboxed

Query side mirrors the document side: query rows are few (queries are
short) so they're always all kept — no selection needed, document why.

### Sub-tickets

- [ ] R2.4.1 — selection strategy trait + `first`/`uniform` impls,
      wired through `OnnxEmbedder` extraction (needs R2.3.2's
      token-aligned positions)
- [ ] R2.4.2 — `importance` impl using sparse-head weights where
      available; fallback chain implemented and unit-tested per backend
      capability matrix
- [ ] R2.4.3 — adaptive budget function + config validation (ratio ∈
      (0, 0.5], min ≤ max, hard ceiling 128 rows/chunk regardless —
      protects the storage budget against pathological configs)
- [ ] R2.4.4 — (stretch) attention probe investigation, timeboxed half
      a day, documented either way

### Acceptance criteria

- Golden-set mode matrix (R2.6) includes each strategy × budget
  combination — no strategy ships as default without beating `first`
  on recall/byte.

---

## R2.5 — Config surface, staleness detection, search wiring

**Priority:** P1 · **Estimate:** 2–3 days · **Depends on:** R2.3

### Config schema

```toml
[inference.multivec]
mode = "adaptive"        # off | fixed | adaptive  (default adaptive)
dim = 128                # 128 | native — spike-validated set only
max_rows = 64            # ceiling per chunk
min_rows = 8
ratio = 0.1              # adaptive rows-per-token
selection = "uniform"    # first | uniform | importance
quantization = "int8"    # int8 | f32 (f32 exists for measurement)
rescore_weight = 0.5     # default blend weight — carries forward the
                         # current colbert_weight default (model.rs:872)
doc_types = []           # empty = all; else whitelist e.g. ["pdf","word"]
```

Validation follows project rules: unknown keys fail, invalid combos
(mode=off + doc_types set → warn) fail loudly at load. `off` means:
embedders produce `multivec: None`, no sidecar writes, rescore stage
skips entirely (zero cost, not just zero weight).

**Staleness detection:** multivec config is *not* part of the embedder
`name()` stamp (correctly — it's orthogonal to dense semantics), so
changing it currently wouldn't flag anything. Solution: persist a
`multivec_config_hash` (hash of the normalized config struct) in
`multivec_meta` and per-document `metadata["multivec"]` stamp at index
time (same pattern as `embedder`); mismatch surfaces as `staleMultivec`
count in `/inference` + the setup flow, feeding the existing
`only_stale`-style reindex machinery extended with a
`stale_multivec` filter (R4.3 wires the UX).

**Search wiring:**
- request field `colbert_weight` → renamed `multivec_weight` with the
  old name accepted as a deprecated serde alias for one release
  (R4.2 owns the deprecation messaging)
- weight 0 or mode off or missing data → stage skipped, exact same
  fused order as no-multivec baseline (test)
- candidate count `rescore_n` already derives from limit — expose
  through `[search]` per R1.4.2

### Sub-tickets

- [ ] R2.5.1 — config structs + validation + TOML round-trip tests
      (strict keys, per `config.rs` culture)
- [ ] R2.5.2 — staleness hash + per-doc stamp + `/inference` surface
- [ ] R2.5.3 — search wiring + alias + skip-path tests
- [ ] R2.5.4 — runtime-settings exposure where sensible (rescore
      weight hot-tunable; structural params restart-only — document
      which and why)

---

## R2.6 — Mode-matrix measurement → default selection

**Priority:** P0 · **Estimate:** 2–3 days · **Depends on:** R0.2, R2.4, R2.5

The evidence ticket — everything else in R2 is machinery, this decides
what users get. Matrix (each cell: golden-set recall@10, MRR, p50/p95
latency, bytes/chunk):

- mode: off / fixed-64 / adaptive
- selection: first / uniform / importance
- quantization: int8 / f32
- dim: 128 / native (if the R2.3 spike kept native viable)

32 cells nominal — prune obviously dominated rows early, full grid only
where competitive. Run on hashing for determinism *plus* ONNX bge-m3
for semantic validity (R0.2's documented two-backend rule).

### Acceptance criteria

- `docs/redesign/R2-EVIDENCE.md` committed with the matrix, the chosen
  defaults, and the reasoning; **owner sign-off on defaults**
- §1.3 targets verified or the epic is not done: ≤ 2 GiB shard+sidecar
  per GiB corpus in adaptive/int8 with no recall regression vs the
  R0.4 baseline

---

## R2.7 — Binary quantization experiment (optional)

**Priority:** P2 · **Estimate:** 2–3 days · **Depends on:** R2.6

16× further compression (128d → 16 B/row) with hamming-style scoring
— literature (e.g. PLAID/binarized ColBERT variants) suggests viability
with residual re-scoring, but scoring math changes (bitwise ops,
different normalization) and the win over int8-adaptive may not justify
it. Only pursue if R2.6 shows multivec bytes still dominate; otherwise
close as wontfix with reasoning recorded.

---

## Epic-level risks

- **Tokenizer-alignment drift**: `importance`/`uniform` selection needs
  real tokenizer positions, but chunking is whitespace-estimated — the
  two tokenizations are different objects. Design invariant: selection
  operates purely in the *model's* token space inside the embedder;
  the chunker never participates. Add a code comment at both sites —
  this confusion is an easy future bug.
- **The rescore pool coverage problem**: multivec can only rescore
  candidates that dense+BM25 fused in — late interaction is a rescore
  stage, not a retrieval channel (no HNSW on multivec). Documents whose
  relevance only shows in token-level signal never enter the pool.
  This is inherent to the architecture (and true today); the evidence
  report must state it so nobody mistakes adaptive rows for a recall
  ceiling fix. A true PLAID-style retrieval path is explicitly out of
  scope — note as a possible future epic.
- **Interaction with reranker**: cross-encoder rerank already provides
  token-level-ish quality at high cost-per-candidate; if R2.6 shows
  multivec adding ~nothing on top of rerank, consider recommending
  `mode = "off"` + rerank as the *default* and multivec as opt-in for
  no-rerank deployments. Keep an open mind — the matrix decides.
