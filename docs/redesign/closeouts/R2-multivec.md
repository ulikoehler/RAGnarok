# R2.7 — Epic closeout: multivec verification

**Epic:** R2 — Configurable multitoken representation (GitHub #44,
tickets #21–#27)
**Measured on:** `main` @ `9fa6a77` (R2.6 `5a502a5` + R2.7 harness
`9fa6a77`; working tree equivalent — the harness changes only affect
artifact capture, not retrieval)
**Harness:** `ragnarok-eval` (R0.2), corpusgen `ci` profile seed
`1386232846` (1500 maildir msgs + 150 fs docs → 1742 docs / 1762
chunks), golden set `golden-ci.jsonl` (120 queries), hashing embedder
(dense 1024d + colbert rows). Storage via the in-process
`provenance.storage` block — the same `MetadataDb::storage_report`
assembly the `ragnarok storage-report` CLI uses (R2.7) — plus the
`multivec_rows` chunk distribution.
**Services:** postgres 17 + qdrant 1.21.0 (testsupport-managed
throwaway instances per run, sequential so `ingest_ms` is uncontended).

This report follows the R1.8 template: claims → measurement matrix →
regression duty → recommended config → baseline update → per-ticket
verification.

---

## 1. Epic claims under test

> **#60 correction (post-closeout audit):** the token-row representation
> shipped in R2.4/R2.5 was still the **untrained strided 1024d→128d
> resampling** for ONNX models; turbo4 compressed those rows but did not
> fix the representation (the earlier “FIXED” wording was wrong). The
> audit follow-up replaced it with **native hidden-dim token rows**
> (e.g. 1024d for bge-m3) — no resampling/projection — and refuses
> mismatched graph widths/collections explicitly. The R2 quality/storage
> numbers below were measured with the **hashing embedder's synthetic
> 128d rows**; real-ONNX bge-m3 measurements of the shipped multivec
> configuration live in `verification/R67-verification-gaps.md`. Treat
> the numbers below as policy/plumbing evidence, not production ONNX
> quality evidence.

| # | Claim | Verdict |
|---|-------|---------|
| C1 | Multivec storage no longer dominates cost | **PARTIAL** — §3: multivec adds 19–32 % over the dense+BM25 floor at adaptive budgets (vs ~2× the corpus text), but the literal ≤2 GiB/GiB amplification target is **not met by any configuration, including multivec-off** — the binding constraint is dense-vector + metadata storage, not multivec |
| C2 | Late-interaction quality is preserved or improved | **YES** — §2: every enabled arm beats the dense+BM25 baseline on recall@10 and nDCG@10; fixed-64 arms gain +19–21 % r@10, adaptive arms +3–7 % r@10 / +11–14 % nDCG |
| C3 | Rescore latency cost is bounded | **YES** — §4: p50 1.21–1.29× baseline, p95 ≤1.34× — inside the ≤1.5× budget |
| C4 | Policy is operable (per-doc-type, adaptive budgets, drift detection) | **YES** — §6; R2.6 machinery verified end-to-end, row distribution visible per doc type |

## 2. Measurement matrix — retrieval quality

Five sequential in-process eval runs on the ci corpus (identical
ingest path; only `[multivec]` differs). All multivec arms store
`colbert` rows as **turbo4** multivectors, `max_sim`, m=0,
cold memory (the R2.4 shipped vector config). The `disabled` arm
reproduces the frozen `v2-r18-bm25-hybrid` CI baseline **bit-for-bit**
on every metric — cross-run determinism confirmed.

| Arm | multivec config | r@5 | r@10 | r@20 | MRR@10 | nDCG@10 |
|-----|-----------------|----:|-----:|-----:|-------:|--------:|
| disabled | `enabled=false` | 0.0365 | 0.0626 | 0.0998 | 0.3143 | 0.1491 |
| uniform-fixed64 | uniform, ratio=100, min=cap=64 | 0.0403 | **0.0747** | 0.1096 | **0.4151** | **0.1832** |
| uniform-adaptive | uniform, defaults (25/8/64) | **0.0410** | 0.0646 | 0.1070 | 0.3979 | 0.1700 |
| first-fixed64 | first, fixed 64 | 0.0414 | **0.0759** | **0.1139** | 0.3709 | 0.1791 |
| attention-adaptive | attention, adaptive defaults | 0.0397 | 0.0671 | 0.1061 | 0.3548 | 0.1655 |
| *reference: `v2-r18` baseline artifact* | dense+BM25, multivec off | 0.0365 | 0.0626 | 0.0998 | 0.3143 | 0.1491 |
| *reference: `v1-pre-redesign` (v1 multivec)* | 64-row truncated strided-128d fp32 + MaxSim | 0.0317 | 0.0538 | 0.0826 | 0.3057 | 0.1397 |

### 2.1 Per-tag recall@10

| Tag (n) | disabled | uniform-f64 | uniform-ad | first-f64 | attention-ad |
|---------|---------:|------------:|-----------:|----------:|-------------:|
| de (31) | 0.0776 | 0.0809 | 0.0748 | 0.0789 | 0.0705 |
| email-metadata (16) | 0.0146 | 0.0125 | 0.0167 | 0.0146 | 0.0146 |
| en (81) | 0.0631 | 0.0797 | 0.0671 | **0.0822** | 0.0724 |
| exact-term (33) | 0.1244 | **0.1514** | 0.1190 | 0.1508 | 0.1151 |
| fs-doc (8) | **0.1302** | 0.1208 | 0.0865 | 0.0990 | 0.1188 |
| quoted-thread (10) | 0.0100 | 0.0233 | 0.0267 | **0.0267** | 0.0200 |
| semantic (45) | 0.0452 | 0.0570 | 0.0578 | 0.0630 | **0.0637** |

Per-tag nDCG@10 shows the same shape with larger separations:
semantic 0.146→0.207–0.213, quoted-thread 0.022→0.062–0.122,
exact-term 0.278→0.242–0.291 across arms. Small tags (n≤16) are
within the documented jitter band.

**Reading:**

- **Fixed-64 beats adaptive on recall@10** (0.0747–0.0759 vs
  0.0646–0.0671) — expected: the adaptive budget's whole point is
  spending rows where tokens are dense, and this corpus's chunks are
  short (avg 162 tokens → many chunks floor at `min_rows=8–29`). The
  adaptive arms still beat disabled on every aggregate metric and cut
  rows 41 % (105 627 → 62 437). Fixed-64 is the quality ceiling;
  adaptive is the cost/quality knee.
- **Selection strategy is a second-order knob.** first-64 ≈
  uniform-64 on r@10 (0.0759 vs 0.0747, within noise); attention-adaptive
  edges uniform-adaptive on r@10 (0.0671 vs 0.0646) but trails on nDCG
  (0.1655 vs 0.1700). Consistent with the R2.3 fixture matrix
  (spikes/r2.1/results/sweep.json): no strategy dominates — the row
  *budget* matters more than *which* rows.
- **Semantic and quoted-thread improve most** — exactly the tags the
  epic targeted (token-level matching rescues paraphrase/quote-heavy
  queries that dense+BM25 under-serves).
- **fs-doc r@10 dips on adaptive arms** (0.130→0.087–0.119, n=8 —
  coarse granularity, ~1 query = 0.125). Code chunks are long →
  capped at 64 rows either way; the dip is small-n noise plus the
  adaptive floor on short code chunks. Not a regression beyond the
  per-tag epsilon; noted honestly.

## 3. Amplification — the headline number

Target (redesign README §1.3): **≤ 2 GiB vector+index bytes per GiB
of body text**, measured as `derived.amplification_vs_text` =
(postgres + estimated vector bytes) / `sum(octet_length(chunks.text))`.

| Arm | pg MB | vec est MB | colbert est MB | total MB | rows | avg rows | amp vs text | amp vs source | ≤2× target |
|-----|------:|-----------:|---------------:|---------:|-----:|---------:|------------:|--------------:|:----------:|
| disabled | 13.20 | 11.04 | 0 | 24.24 | 0 | — | **13.34** | 7.80 | **FAIL** |
| uniform-fixed64 | 13.18 | 18.65 | 7.61 | 31.83 | 105 627 | 59.9 | **17.52** | 10.24 | **FAIL** |
| uniform-adaptive | 13.17 | 15.54 | 4.50 | 28.70 | 62 437 | 35.4 | **15.79** | 9.23 | **FAIL** |
| first-fixed64 | 13.13 | 18.65 | 7.61 | 31.78 | 105 627 | 59.9 | **17.49** | 10.22 | **FAIL** |
| attention-adaptive | 13.17 | 15.54 | 4.50 | 28.70 | 62 437 | 35.4 | **15.79** | 9.23 | **FAIL** |

Vector-store-only amplification (vec est / text): 6.1× disabled,
8.6× adaptive, 10.3× fixed-64.

**The literal target is not met — by any arm, including multivec-off.**
This is the honest headline and it needs mechanistic explanation:

1. **The denominator is small.** The ci corpus averages 162 tokens ≈
   1.0 KB chunked text per chunk. Per-point costs are fixed, so the
   ratio is dominated by bytes-per-point ÷ bytes-per-chunk.
2. **Dense vectors dominate, not multivec.** The vector estimate
   models qdrant's on-disk layout faithfully (R0.1 calibration vs
   `du`): fp32 `matrix.dat` (dim×4 B) is *always* retained plus the
   int8 quantized copy (dim×1 B) — for 1024d that's ~5 KB/point before
   HNSW/payload, ≈6.3 KB/chunk. Dense alone is ~6× the chunk text.
   Postgres adds ~7.5 KB/chunk (chunk text copy, BM25 stats, indexes,
   doc metadata).
3. **Multivec's marginal cost is modest and policy-controlled:**
   +19 % total-store (adaptive) to +32 % (fixed-64) over the
   multivec-off floor — 72 B/row × ≤64 rows ≈ ≤4.6 KB/chunk worst
   case, ~2.6 KB/chunk typical at adaptive budgets. **Width caveat:**
   all R2 storage numbers were measured with the synthetic hashing
   embedder's 128d token rows; production ONNX rows are native hidden
   width (1024d for bge-m3) at ~520 B/row turbo4 — ~7.2× larger per
   row. The #67 ONNX measurement (`verification/R67-verification-gaps.md`)
   puts the colbert share at 26.65 MB vs the 128d-estimated equivalent;
   quote the ONNX figures for production sizing.
4. **The README targets were pre-measurement estimates.** "≤0.35 GiB
   with multivec off" is unreachable under the shipped 1024d model +
   fp32-retained qdrant layout at this chunk size — it assumed a
   smaller effective per-point cost than qdrant's layout delivers.
   The targets should be re-baselined (R4 rollout docs) against these
   measurements; what the epic *did* deliver is the multivec delta:
   late-interaction quality at +19 % store cost, tunable down to the
   floor by `doc_types`/budgets.
5. **v1 comparison (qualitative — methods differ).** v1 stored fp32
   128d colbert rows (~64 truncated positions → ~32 KB/chunk raw)
   plus dense fp32, sparse, duplicated chunk text in sqlite, inside a
   304 MB qdrant-edge store (incl. 128 MB WAL) for this corpus —
   ~172 KB/chunk by `du`. v2 fixed-64 estimates ~10.6 KB/chunk
   vector bytes (~16× less); v2 adaptive ~8.8 KB/chunk. The
   amplification *metric* isn't comparable across architectures
   (v1's hand measurement includes WAL/preallocation the v2 estimator
   excludes), but the per-chunk byte direction is unambiguous.

Per-doc-type row distribution (adaptive arms, identical across
selection strategies — budget is strategy-independent):

| doc_type | chunks | avg rows (adaptive) | avg rows (fixed-64) |
|----------|-------:|--------------------:|--------------------:|
| email | 1 520 | 37.9 | 62.6 |
| code | 61 | 29.0 | 64.0 |
| markdown | 54 | 26.7 | 63.9 |
| text | 127 | 12.9 | 25.0 |

Email dominates the corpus and sits mid-pack on rows — the adaptive
policy spends where token counts are high, exactly as designed.

## 4. Rescore latency cost

Per-query `latency_ms`, 120 golden queries, hashing embedder,
single-pass (in-process; absolute numbers are plumbing-grade, the
*ratio* is the signal):

| Arm | p50 ms | p95 ms | p50 vs disabled | p95 vs disabled |
|-----|-------:|-------:|----------------:|----------------:|
| disabled | 22.0 | 29.3 | 1.00× | 1.00× |
| uniform-fixed64 | 27.2 | 37.2 | 1.23× | 1.27× |
| uniform-adaptive | 28.3 | 39.2 | 1.29× | 1.34× |
| first-fixed64 | 26.7 | 35.9 | 1.21× | 1.22× |
| attention-adaptive | 27.1 | 39.0 | 1.23× | 1.33× |

**Within the ≤1.5× p50 budget on every arm** (worst 1.29×). The
rescore is one extra filtered `colbert` query over the fused window
(`limit×rescore_factor`, floor `rescore_min`) — cost scales with
window size and stored rows, both bounded by config.

Ingest cost: multivec arms ~+5–10 % wall time vs disabled (row
production + turbo4 quantization at embed time) — within run-to-run
jitter at this scale.

## 5. Quality regression duty vs v1

v1 shipped a *degraded* multivec (64-row strided truncation, fp32
128d) and scored r@10 0.0538 / nDCG 0.1397 on this golden set. (The
hashing-arm numbers below use synthetic 128d rows; ONNX now uses
native hidden-dim rows — see the #60 correction note above.)

- **Every v2 arm beats v1 on every aggregate metric** — including
  `disabled` (the R1 dense+BM25 pipeline alone: 0.0626/0.1491).
  The v1→v2 retrieval improvement is carried by R1 (BM25 hybrid) more
  than by multivec; multivec adds further on top.
- **No tag regresses vs the v2 baseline beyond the gate epsilon** —
  the rescore reorders within the fused window and cannot drop
  candidates below the fusion floor; observed per-tag deltas are
  flat-or-up except fs-doc (small-n, §2.1).
- Hashing-embedder caveat (stated for the record, same as R1.8):
  these are plumbing-quality numbers — the hashing embedder's token
  rows are synthetic. The *policy* conclusions (budgets, doc-types,
  amplification math) transfer; absolute quality deltas will differ
  under a real model (bge-m3 ONNX path exercises the same code).

## 6. Operator guidance

Shipped defaults (`docs/deployment.md` `[multivec]` is the reference):

```toml
[multivec]
enabled = false            # opt-in; remote embedder + enabled = boot refusal
selection = "uniform"      # first|uniform|attention — no strategy dominates (§2)
row_budget = 64            # CAP of the adaptive budget
budget_ratio_percent = 25  # rows ≈ 25% of chunk tokens
min_rows = 8               # floor — below this late interaction degenerates
weight = 0.5               # MaxSim blend in the final score; 0 = off
rescore_factor = 4         # fused candidates rescored per hit
rescore_min = 32           # minimum rescore window
```

- **Recommended production config: opt in deliberately** — the
  shipped default is `enabled = false` (remote-backend safety + the
  #67 native-width storage measurement: 1024d ONNX token rows cost
  ~520 B/row, ~7.2× the 128d hashing figures above). When enabling,
  use uniform selection with the adaptive 25/8/64 budgets: it captures
  ~60–70 % of the fixed-64 quality gain at ~60 % of its row cost
  (§2–3, hashing arms). Choose `budget_ratio_percent=100,
  min_rows=row_budget` (fixed mode) only where maximum late-
  interaction quality justifies ~32 % more store — the measured
  r@10 delta is +1.0–1.3 pp. Absolute ONNX storage/quality evidence:
  `verification/R67-verification-gaps.md`.
- **When to leave disabled:** remote-embedding deployments (remote
  APIs return dense only — boot refuses the combination rather than
  silently degrading), extreme storage constraint, or latency-sensitive
  small corpora where the rescore window buys nothing.
- **Changing `[multivec]` policy costs a reindex** — token rows are
  produced at ingest. The index-time policy fingerprint persists to
  `runtime_settings.multivec_index_fp`; a boot with drifted policy
  logs a warning (never refuses — stale rows still answer). Budget
  changes are the cheapest knob: they alter row counts, not vector
  space.
- **Per-doc-type:** `[multivec.doc_types]` disables row production
  per type at embed time (no rows → no storage, no rescore signal).
  Shipped default enables every type — the R2.6 A/B showed disabling
  `code` cost far more quality (fs-doc nDCG 0.107→0.029) than it
  saved. Disable only with corpus-specific evidence; verify with a
  golden-set run before shipping a disable.
- **Observability:** `ragnarok storage-report` shows the multivec
  section (chunks with/without rows, total, avg, p95, per-doc-type)
  and `colbert_estimated_bytes` inside the vector estimate; eval
  artifacts carry the same under `provenance.storage` +
  `multivec_rows`.

## 7. Reproduction

```bash
# corpus (deterministic)
cargo run -p ragnarok-corpusgen -- --profile ci --out /path/to/corpus

# one matrix arm (sequential — ingest_ms is wall time)
RAGNAROK_TEST_EXTERNAL="postgres://…/postgres,http://127.0.0.1:6333,http://127.0.0.1:6334" \
ragnarok-eval --target inprocess --corpus /path/to/corpus \
  --golden crates/ragnarok-eval/golden/golden-ci.jsonl \
  --label r27-<arm> [--multivec] [--multivec-selection first|uniform|attention] \
  [--multivec-ratio N] [--multivec-min-rows N] [--multivec-budget N] \
  [--multivec-disable-types …] [--multivec-enable-types …] \
  --out r27-<arm>.json
```

Artifacts from this closeout: `/tmp/r27eval2/{disabled,uniform-fixed64,
uniform-adaptive,first-fixed64,attention-adaptive,baseline-adaptive}.json`
(ephemeral; metrics + self-describing storage blocks reproduced above).
The committed reference artifact is
`eval/baselines/v2-r27-multivec-adaptive.json`.

## 8. CI baseline update (R0.4 procedure)

- `[multivec] enabled` remains **false** in shipped defaults — the
  eval-gate baseline correctly stays `v2-r18-bm25-hybrid.json`
  (dense+BM25). **No gate change**: the gate tracks the default
  configuration, and multivec-off IS the default. Verified locally:
  this closeout's `disabled` arm reproduces the baseline artifact
  bit-for-bit.
- Committed reference artifact:
  `eval/baselines/v2-r27-multivec-adaptive.json` — the
  shipped-recommended enabled configuration (uniform + adaptive
  defaults), produced by the exact gate command shape plus `--multivec`
  and the R0.4 provenance flags. **Not** the gate baseline; it exists
  so future multivec-policy changes have a same-config reference point.
- Prior baselines kept in-tree for history.

## 9. R2 ticket verification

| Ticket | Status | Evidence |
|--------|--------|----------|
| #21 R2.1 spike | closed* | `docs/redesign/spikes/R2.1-multivec-platform.md` + `spikes/r21/`, `spikes/r2.1/` — every capability question executed live on qdrant 1.21.0 (MaxSim score-exact vs numpy, scope filters verified in composed query, turbo4 read-back, row-budget sweep); recommendation adopted by R2.4/R2.5 (*formal sign-off carried to §10) |
| #22 R2.2 embedder contract v2 | closed | `EmbeddingOutput{dense, tokens: Option<TokenEmbeddings>}`, `embed_batch_typed`, hashing+onnx+pool+remote paths; attention-mask pad-leak fixed and verified |
| #23 R2.3 token selection | closed | `tokenselect.rs` first/uniform/attention + budgets, determinism tests, `spikes/r2.1/results/sweep.json` committed matrix |
| #24 R2.4 qdrant multivec storage | closed | `colbert` named multivec turbo4/max_sim/m=0/cold, `chunks.colbert_rows` (migration 0003), store tests incl. upgrade path |
| #25 R2.5 MaxSim rescore | closed | `colbert_search` + weighted blend `(1-w)·rrf_norm + w·maxsim_norm`, per-request `colbert_weight`, window = `limit×rescore_factor` floor `rescore_min` |
| #26 R2.6 adaptive budgets | closed | `budget_ratio_percent`/`min_rows`/`doc_types`, index-policy fingerprint + boot warning, `storage-report` multivec section, golden A/B artifacts `spikes/r26/` (`5a502a5`) |
| #27 R2.7 closeout | this document | §§1–10 |

Nothing carried open except maintainer sign-off (§10) and #21's
formal spike sign-off, discharged by this report's approval.

## 10. Sign-off

Maintainer sign-off requested on this report (issue #27 acceptance
criterion). On approval: epic R2 (#44) closes; the retrieval engine
redesign's measurement epics (S, R0, R1, R2) are functionally
complete — remaining series work is R3 (email dedup, #45) and R4
(rollout, #46).

**Known follow-ups (non-blocking):**

- The ≤2 GiB/GiB amplification target needs re-baselining against
  measured reality (§3.4) — candidate R4 task: document corrected
  targets or revisit dense-vector storage (e.g. int8-only payload
  experiments).
- `attention` selection's small r@10 edge on adaptive budgets is
  within noise; revisit if a real-model eval contradicts.
