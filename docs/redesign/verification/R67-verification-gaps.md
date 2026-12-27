# Verification gap closure (#67)

**Ticket:** GitHub #67 (audit follow-up across R0/R2/R3; companion to #60–#70)
**Date:** 2026-12-27
**Scope:** production-path evidence for the claims that previously rested
only on hashing-embedder plumbing tests or pre-chunk audit plans.

---

## 1. Production ONNX bge-m3 quality measurements

**Setup:** `ragnarok-eval --target inprocess` with the real ONNX
embedder (`--onnx-model bge-m3-int8`, `--onnx-provider cpu`; the
provisioned `~/.local/share/ragnarok/models/bge-m3-int8` graph —
`model_quantized.onnx` + `tokenizer.json`, 570 MB), ci-profile corpus
(1500 maildir messages + 150 fs docs; deterministic seed), golden set
`golden-ci.jsonl` (120 queries), email dedup ON (default), and the
shipped multivec configuration (`--multivec`: uniform selection,
adaptive budget 25/8/64, native 1024d token rows per #60).

```bash
cargo run -q -p ragnarok-corpusgen -- --profile ci --out /tmp/r67corpus
RAGNAROK_TEST_EXTERNAL=postgres://…,http://127.0.0.1:6333,http://127.0.0.1:6334 \
cargo run -q -p ragnarok-eval --bin ragnarok-eval -- \
  --target inprocess --corpus /tmp/r67corpus \
  --golden crates/ragnarok-eval/golden/golden-ci.jsonl \
  --label r67-onnx-bge-m3-int8-multivec \
  --onnx-model bge-m3-int8 --onnx-provider cpu --onnx-workers 1 \
  --multivec --out docs/redesign/verification/r67-onnx-bge-m3-int8-multivec.json
```

Control arm (identical but `--multivec` omitted):

```bash
RAGNAROK_TEST_EXTERNAL=postgres://…,http://127.0.0.1:6333,http://127.0.0.1:6334 \
cargo run -q -p ragnarok-eval --bin ragnarok-eval -- \
  --target inprocess --corpus /tmp/r67corpus \
  --golden crates/ragnarok-eval/golden/golden-ci.jsonl \
  --label r67-onnx-bge-m3-int8-multivec-off \
  --onnx-model bge-m3-int8 --onnx-provider cpu --onnx-workers 1 \
  --out docs/redesign/verification/r67-onnx-bge-m3-int8-multivec-off.json
```

**Result (real bge-m3-int8 ONNX, native 1024d token rows + multivec
rescore; artifact committed alongside this document):**

| Metric | multivec ON | multivec OFF (control) | Δ |
|---|---:|---:|---:|
| recall@5 | 0.0361 | 0.0340 | +0.0021 |
| recall@10 | 0.0639 | 0.0617 | +0.0022 |
| recall@20 | 0.1107 | 0.1252 | **−0.0145** |
| MRR@10 | 0.3136 | 0.2993 | +0.0143 |
| nDCG@10 | 0.1700 | 0.1658 | +0.0042 |

The control arm is the **same corpus (ci profile, seed 1386232846),
same golden set, same ONNX bge-m3-int8 CPU pipeline with
`--multivec` omitted** — artifact
`r67-onnx-bge-m3-int8-multivec-off.json` (ingest 640.2 s vs 766.1 s
with row production). Reading: the shipped multivec policy buys a
small top-rank precision gain (MRR +0.014, nDCG +0.004, r@5/r@10
+~0.002) but **regresses recall@20 by ~1.5 pp** — the MaxSim blend
re-orders the fused window and demotes some relevant documents out
of the top-20 on this corpus. Per-tag r@10 (on vs off): de +0.010,
fs-doc +0.006, exact-term +0.005, semantic +0.003, en ~flat,
email-metadata −0.002, quoted-thread −0.003. Net: multivec is **not a
clear production-ONNX win at shipped defaults** — consistent with
`[multivec] enabled = false` remaining the default; enabling is a
deliberate per-deployment trade (late-interaction top-rank precision
vs recall@20 and ~520 B/row storage), not a free upgrade.

Per-tag recall@10: `exact-term` 0.124 (n=33), `semantic` 0.051
(n=45), `quoted-thread` 0.013 (n=10), `fs-doc` 0.084 (n=8),
`de` 0.089 (n=31), `en` 0.061 (n=81), `email-metadata` 0.029 (n=16).

**Ingest / index shape:** 1742 documents → 1762 chunks in 766.1 s on
CPU (~2.3 chunks/s with one ONNX session; the bge-m3-int8 graph is
570 MB). Multivec produced rows for every chunk: **51,244 rows**, avg
29.08 rows/chunk (email 28.97, code 46.82, markdown 41.07, text
16.80), p95 64 — the shipped adaptive 25/8/64 policy.

**Storage (native 1024d token rows, #60):** postgres 20.35 MB; dense
vector estimate 11.04 MB; **colbert token-row estimate 26.65 MB**
(51,244 × 520 B/row turbo4 — native width is ~7.2× the legacy 128d
72 B/row estimate); vector estimate 37.69 MB; **total 58.03 MB**
(amplification 31.8× vs chunk text / 18.6× vs source; vector
21,389 B/chunk). The committed artifact
(`r67-onnx-bge-m3-int8-multivec.json`) carries the full per-query
results and this storage block; the `colbert_estimated_bytes`/derived
figures in the artifact were recomputed for 1024d rows after the run
used the pre-fix 128d estimate constant (raw `total_rows` and all
quality metrics are untouched). This is the honest cost of native
hidden-dim rows: it is why `[multivec]` remains **default off** and why
the 128d synthetic hashing numbers in the R2 closeout must not be
quoted as ONNX storage. The previous strided-128d path had no
production-ONNX quality measurement in the repo (the R2 closeout numbers
were hashing-only), so this run is the replacement baseline for the
native representation.

Note: the CPU-only provider was used because this host's AMD iGPU
Vulkan driver fails enumeration (`VK_ERROR_INITIALIZATION_FAILED`) and
the WebGPU EP stalls on this graph; `inference.provider = auto` boots
to CPU on such hosts. Quality numbers are for the production ONNX
graph/output contract (not the hashing stand-in); the artifact records
the full per-query results, per-tag metrics, `multivec_rows`, and the
storage report.

## 2. Dedup exactness against final chunk embedding input

`crates/ragnarok-corpusgen/tests/dedup_chunk_audit.rs` runs the full
email transform — dedup mask → inline context → chunker — over all
1500 ci-corpus emails and audits the **final `Chunk::embed_source()`**
values (not paragraph plans) with three exact, position-aware checks:

1. **Chunk fidelity (token-exact).** Each chunk's embed token stream
   is merged back into a document stream — removing the chunker's
   trailing-word overlap carry between same-page neighbours — and
   compared token-for-token against the expected stream built from the
   transformed blocks' `embed_text`. Result: **0 mismatches across
   1500 docs / 1520 chunks** — no embed content is dropped, reordered,
   duplicated or misaligned by hard-splitting, mixed-block assembly,
   offsets or overlap (#61/#63 at chunk level).
2. **Paragraph mask exactness (line level).** Pipeline paragraphs are
   re-derived with the public `quotes` API *before* inline excerpts
   attach, and every paragraph's fate is verified against the masked
   `embed_text`: each deduped (registry-skipped) paragraph must be
   whitespace-only on every covered line, every other paragraph's
   lines must be byte-identical to display text, and every masked
   line must be covered by a deduped span or be quote-marker
   scaffolding. Result: **0 violations** — under-masking (leaks) and
   over-masking (own-content loss) are both excluded exactly, not just
   at fragment edges.
3. **Truth accounting (hash-resolved).** Every truth fragment resolves
   to pipeline paragraphs by `dedup_v1` hash: an own fragment counts
   as lost only when *all* its pipeline occurrences are masked; a
   deduped quote fragment counts as leaked when any non-own pipeline
   occurrence stays embedded. Result: **5734 own fragments checked —
   0 lost; 13026 deduped quote fragments checked — 0 leaked;
   0 unmapped** (every truth fragment reached the pipeline).
- **Marker-based inline replies:** 113 `inline_marker` docs → **77**
  bounded `» ` excerpts at corpus scale (R3.5 exercised on the real
  corpus, not only unit fixtures); bare `inline` (133 docs) remains
  the documented undetectable limitation.

`crates/ragnarok-crawler/src/chunker.rs` and `inline.rs` carry the
regression tests for #61/#63 (hard-split/mixed-block alignment,
multiple interleaved excerpts in reverse-line order, byte-identical
text/embed insertion, German/nested/truncated fixtures).

## 3. Marker-based inline-reply corpus traffic

`ragnarok-corpusgen` now emits a third reply style:
`QuoteStyle::InlineMarker` (`style = "inline_marker"` in
`corpus-truth.json`) — interleaved own answers with `>`-prefixed quoted
paragraphs, ~10 % of replies (same RNG draw as the previous style
split; doc paths and own text unchanged). Detection/audit results on
the ci corpus:

- `dedup_audit.rs`: 1500/1500 documents aligned; quoted bytes deduped
  **96.0 %** overall; `inline_marker` **100 %** (492/492 fragments),
  `gt`/`outlook` 100 %, bare `inline` 0 % (documented limitation);
  own bytes masked **0**.
- `quote_segmentation.rs` asserts `inline_marker` quoted-paragraph
  registry hit rate ≥ 0.95 alongside `gt`/`outlook` (bare `inline`
  remains reported-only).
- `dedup_chunk_audit.rs`: 113 marker-inline docs / 77 excerpts (§2).

## 4. Fresh-install drill includes `.mbox` input

`scripts/fresh-install-drill.py` now writes
`corpus/docs/ZZ-DRILL-MBOX.mbox` (two messages, first carrying a unique
marker token) under the filesystem source and asserts in the battery
that the `.mbox` manifest and `#msg:{1,2}` child documents are ingested
and that the child message is searchable. Re-run on 2026-12-27:

- **42/42 checks passed in 140.2 s** (247 documents, including the
  mbox manifest + 2 children; `only_stale` reindex 18.2 s; existing
  failure-injection checks unchanged). `docs/redesign/drill.md` records
  the run; the crawler pipeline tests continue to cover mbox
  edge-cases directly.

## 5. Token-savings: estimate vs real tokenizer accounting

`crates/ragnarok-corpusgen/tests/dedup_measurement.rs` now reports two
clearly separated bases for the same dedup on/off run:

- **Whitespace-word estimate** (`token_count`, chunker heuristic):
  271,341 → 78,940 embed tokens = **70.9 % fewer** (off: 270,680).
- **Real bge-m3 subword tokenizer** (`tokenizer.json` via
  `ragnarok_inference::SubwordCounter`, special tokens included,
  truncation 8192): 427,681 → 131,857 embed tokens = **69.2 % fewer**
  (off: 426,702) — ~2.4× the word count in absolute tokens, same
  direction/magnitude.

The test prints the estimate always and labels it as an ESTIMATE when no
`tokenizer.json` is available (`RAGNAROK_TOKENIZER_JSON` or a
provisioned model dir); with a tokenizer present it asserts the real
token reduction too. `Embedder::count_tokens` exposes the same real
accounting for ONNX backends (`None` for synthetic hashing/remote).

## 6. Open items carried forward

- **Bare marker-less inline replies** remain undetectable (safe-side
  under-dedup); the corpus now includes detectable `inline_marker`
  traffic, and the limitation is documented in `quotes.rs` and
  `closeouts/R3-email-dedup.md`.
- **ONNX quality measurements** use the provisioned bge-m3-int8 int8
  graph on CPU; the fp32 `bge-m3` export should show slightly better
  absolute quality at ~4× cost — rerun the same command with
  `--onnx-model bge-m3` when that model is provisioned. The committed
  control arm is multivec-off only; a fp32 control pair would tighten
  the ON-vs-OFF comparison further.
- `inference.max_colbert_tokens` and `[crawler]` chunking knobs still
  carry no staleness stamp (see `breaking-changes.md` known gaps).
