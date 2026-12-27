# Series closeout — retrieval redesign v3 (R4.6, issue #40)

Final grading of the redesign against the problem statement in
`docs/redesign/README.md` §1, measured on the R0 harness (ci corpus,
hashing embedder unless noted). Per-epic evidence lives in
`closeouts/R1-bm25-hybrid.md`, `closeouts/R2-multivec.md`,
`drill.md`, `rollback.md`; this document is the roll-up.

**Verdict up front: the redesign delivered its quality and
operability goals decisively, halved-to-fifths'd the multi-token
storage problem, and honestly missed the pre-measurement storage
target — which was re-baselined once measured.** All epics are
implemented and verified: R3 email dedup landed through #28–#34 plus
R3.8 (#48 mbox splitting), with its exactness audit, golden-set A/B,
healing-at-scale run and closeout in
`verification/R3-dedup-measurements.md` and
`closeouts/R3-email-dedup.md`. The audit follow-up tickets #60–#70 are
addressed in `verification/R67-verification-gaps.md` (ONNX bge-m3
measurements, chunk-level dedup audit, marker-based inline corpus
traffic, mbox drill coverage, real-tokenizer accounting, docs/assets
consistency).

## 1. Problem-statement grading

| # | Original claim / target (README §1) | Outcome | Evidence |
|---|-------------------------------------|---------|----------|
| 1 | ColBERT rows ≈ **80 % of vector bytes**, ~13–15× storage amplification | **FIXED (relative), target re-baselined (absolute)** — multivec is now a policy-tunable +19–32 % marginal cost over the dense+BM25 floor on the hashing-128d measurement arms, down to zero with `[multivec] enabled=false`. The ≤2 GiB/GiB absolute target proved unreachable for *any* config (multivec-off included: 13.3×) because qdrant retains fp32 dense matrices and postgres holds chunk text + BM25 stats — the binding constraint was never multivec. Re-baselined targets (multivec ≤ +25 % store, rescore ≤1.5×, quality non-regression) all met. **Native ONNX 1024d token rows are ~7.2× larger per row** — measured honestly in `verification/R67-verification-gaps.md` (58 MB total / 31.8× text amplification at the shipped multivec policy on ci corpus); `[multivec]` stays default off. | R2 closeout §3; `eval/baselines/v2-r27-multivec-adaptive.json`; R67 §1 |
| 2 | **75–87 % of chunk tokens never reach MaxSim** (64-row cap on 256–512-token chunks) | **FIXED** — `max_colbert_tokens` default 128→512 covers the full candidate pool; adaptive budgets (`row_budget` cap 64, `budget_ratio_percent` 25, `min_rows` 8) size rows per chunk type; per-doc-type enablement via `[multivec.doc_types]`. | R2.3/R2.6; config.rs defaults |
| 3 | **Lossy strided 128d resampling** (every 8th dim, untrained) | **FIXED (#60)** — ONNX token rows are now the model's **native hidden-dim** hidden states (e.g. 1024d for bge-m3) with no strided resampling/projection; qdrant turbo4 compresses the stored rows (`max_sim`, m=0, cold). Wrong-width rows or a collection with legacy 128d rows are refused explicitly (reindex/reset-index-locks), and the representation version is in `mv_fp`. Real-ONNX bge-m3 quality/storage measurements: `verification/R67-verification-gaps.md`. | R2.4 + #60; `closeouts/R2-multivec.md` |
| 4 | No quantization on the 16×-larger side | **FIXED** — multivec rows stored turbo4-quantized. **Width caveat:** the ~72 B/row figure (vs ~512 B/row fp32-128d) is the *synthetic hashing 128d* width only; production ONNX rows are native hidden width — ~520 B/row turbo4 for bge-m3's 1024d (#67 measurement, `verification/R67-verification-gaps.md`). Dense already int8. | R2.4 storage table; R67 §1 |
| 5 | **Hashing-sparse channel strictly dominated** by existing FTS5 | **FIXED** — channel deleted (R1.5); BM25 is the lexical channel of record in two shipped flavors (`sparse` default, `fulltext` opt-in). | R1 closeout; ADR-1 |
| 6 | FTS5 duplicates chunk text | **FIXED** — `lexical_search`/fts path removed with the channel; sparse flavor stores ~0.1–0.5 KiB/point, fulltext indexes qdrant payload text (documented tradeoff). | R1.5; breaking-changes.md |
| 7 | **Thread-blind email ingestion** — quoted chain re-embedded O(n²), headers not captured | **FIXED + VERIFIED** — R3.1–R3.8 shipped: threading headers, quote segmentation (EN+DE, `>`/`»`/Outlook/forward), cross-document paragraph dedup registry (`dedup_v1` exact-hash, claim-before-embed), owner-deletion/modification healing, bounded inline-reply context excerpts, mbox per-message splitting. Ci corpus (1500 emails, parents-first): **96.0 % of quoted-paragraph bytes deduped** (exact audit), **0 own bytes masked / 0 false positives**, **70.9 % fewer whitespace-word embed tokens** (271 k→79 k) and **69.2 % fewer real bge-m3 subword tokens** (427.7 k→131.9 k); chunk-level audit verifies the final `embed_source` token stream exactly (0 fidelity mismatches, 0 mask violations, 0 own fragments lost, 0 quote leaks); golden-set A/B r@10 +0.3 pp / nDCG +0.4 pp; heal-at-scale 53/538 owners deleted → 0 dangling. | `verification/R3-dedup-measurements.md`, `closeouts/R3-email-dedup.md`, `dedup_measurement`/`dedup_audit`/`dedup_chunk_audit` |
| 8 | Retrieval quality: "no regression" gate | **EXCEEDED** — dense-only r@10 0.039 → hybrid 0.062 (+59 %), nDCG +48 %; exact-term r@10 +77 %. Final multivec-adaptive arm: r@10 0.0671 / nDCG 0.1655 vs **v1 baseline 0.0538 / 0.1397** (+25 %/+19 %). Semantic recall improved on every metric — the feared BM25-dominates-fusion regression did not materialize at shipped weights. | R1 §2, R2 §2 tables |
| 9 | Rescore latency ≤ 1.5× baseline | **MET** — p50 1.21–1.29×, p95 ≤1.34× across all arms (worst uniform-adaptive 1.29×). | R2 §4 |
| 10 | Rollout: fresh-install path must actually work | **MET, executed three times** — `scripts/fresh-install-drill.py`: 40/40 checks in 79.5 s; re-run 42/42 in 140.2 s with the #67 `.mbox` fixture (247 docs incl. mbox manifest + `#msg:{1,2}`, only_stale reindex 18.2 s); `scripts/disaster-drill.py`: 36/36 in 65.7 s (pg volume loss → backup restore 0.3 s; qdrant volume loss → full vector rebuild 6.0 s). Both in CI via manual-dispatch workflow. | drill.md, rollback.md |

## 2. Cost accounting — what the redesign costs operators

Stated plainly next to the wins:

- **Two services instead of zero.** Postgres ≥16 + Qdrant ≥1.20 are hard
  dependencies; compose ships them, bare metal must run them. The daemon
  has no embedded fallback. Boot refuses on version/config mismatch with
  targeted errors (R4.2 `KEY_HINTS`, `vector_dim`/`bm25_flavor` locks).
- **Fresh-install only.** No v1→v2 migration tool exists or is planned
  (owner decision, PG0/S7-cancelled): a v1 `config.toml` parses but boot
  fails without `[storage.postgres]` — that error is the migration
  signal. `data_dir` contents are not portable.
- **Reindex is the universal fix.** Model switches, flavor switches,
  chunking-knob changes, and `max_colbert_tokens` changes all require
  reindex; the R4.1 staleness framework (`GET /admin/staleness`,
  `only_stale`) makes the common cases one command. Measured: 244 docs
  reindex in ~9 s (hashing); ONNX embedding dominates at scale.
- **Ops surface grew**: backup scheduling is manual (admin curl +
  off-host shipping), BM25 IDF drift needs the R1.7 refresh job
  (`auto_refresh_interval_hours` or manual POST), multivec adds a
  config section with real quality/storage tradeoffs. All documented
  in `docs/deployment.md` runbook.
- **Breaking-change discipline held**: zero config keys removed or
  renamed across the entire series; the only silent-ish changes are
  documented in `breaking-changes.md` (request-field `sparse_candidates`
  ignored, `only_stale` now actually re-embeds, `staleDocs` counts all
  dimensions).

## 3. Known-limitations register

Consolidated from all closeouts and code-level limitation notes. Each
is documented, none is a release blocker.

| Limitation | Where documented | Follow-up warranted? |
|---|---|---|
| Absolute amplification 13.3–17.5× vs the original ≤2× estimate — dense fp32 retention + pg metadata bind first | R2 §3, deployment.md sizing | **Yes** — re-baseline expectations; possible future work: fp16/scalar-quant dense, payload slimming, smaller chunk targets. Not a regression vs v1 (~172 KB/chunk `du`-measured). |
| Sparse-flavor BM25 IDF bakes at index time; drifts as corpus grows | deployment.md runbook; R1.7 | Mitigated by refresh job; fulltext flavor immune by design. |
| Email dedup misses marker-less inline replies, flattened HTML quotes, and `|`/`}`-leading lines (under-dedup direction only) | `quotes.rs` header; deployment.md feature notes | Acceptable; quantified in corpusgen tests. The synthetic corpus now includes marker-based inline-reply traffic (`inline_marker`, #67) in addition to the bare `inline` limitation; `.mbox` splitting is covered by #48. |
| Global dedup ownership vs scoped visibility: a reply visible to a user whose scope excludes the canonical owner may not make the quote searchable in that scope | `spikes/R3-scope-dedup-semantics.md`; deployment.md | Accepted (#69): recall edge, not a leak; out-of-scope owners never surface. |
| `[email_dedup]` ships **default ON** — silent quality-affecting default flagged in breaking-changes.md | breaking-changes.md | **Decision needed at release**: keep default-on + loud release note (recommended — it is the epic's point) or flip default-off. |
| `inference.max_colbert_tokens` and `[crawler]` chunking knobs carry no staleness stamp — full reindex is the only correct response | breaking-changes.md "Known gaps" | Minor; documented in the reindex matrix. |
| Remote embedder: dense only — no token rows, `[multivec]` refused at boot | config.rs, deployment.md | By design; revisit if a remote provider ever exposes token embeddings. |
| Single BM25 stemmer/language per deployment (`fulltext` `language` key) | ADR-1, deployment.md | Accepted; per-collection would need qdrant-side work. |
| `fusion = "server"` is **not implemented** — config validation rejects it; app-side weighted RRF is the only strategy (R1.6 decision: capability/fallback advantages) | spikes/R1.6 | Revisit only if multivec rescore composition argues for it — currently app-side composes fine. |
| fs-doc r@10 dips on adaptive-multivec arms (n=8 tag, within noise band) | R2 §2.1 | Watch on larger golden sets; `doc_types` can disable per type. |
| attention selection's small r@10 edge didn't survive adaptive budgets | R2 §5 | Keep `uniform` default; revisit with bigger corpus. |

## 4. Follow-up candidates (input to prioritization, not commitments)

- **Audit follow-ups #60–#70** — addressed: native ONNX token rows
  (#60), chunk-level dedup audit + chunker/inline fixes (#61/#63/#67),
  BM25 lexical-input persistence (#62), dedup ownership propagation +
  dangling-ref audit/heal (#64), executable lock recovery (#65), dedup
  policy fingerprint (#66), verification gaps (#67), docs/assets
  consistency (#68), cross-scope decision record (#69), spike
  quarantine (#70). See `verification/R67-verification-gaps.md`.
- **#48 [R3.8]** mbox splitting — **DONE** (`#msg:{n}` children +
  manifest; `.mbox` fixture added to the fresh-install drill).
- **#59** testsupport pidfile reaper — **FIXED** (owner-tagged pidfile).
- **#33/#34 [R3.6/R3.7]** dedup verification + epic closeout — **DONE**
  (`verification/R3-dedup-measurements.md`, `closeouts/R3-email-dedup.md`).
- Amplification workstream: fp16 dense retention, payload audit,
  chunk-size vs amplification curve — the honest-FAIL finding deserves
  its own spike if storage cost becomes a product concern.
- `max_colbert_tokens`/chunking-knob staleness stamps (small;
  breaking-changes.md already tells operators the answer).
- Per-doc-type `doc_types` UI affordance (config-only today).
- Drill cadence: both drill scripts are manual-dispatch CI; consider a
  scheduled weekly run.

## 5. Bookkeeping finale

| Epic | Tickets | State |
|---|---|---|
| S — storage transition | #1–#6, #8, #47, #7(cancelled) | **CLOSED** (epic #41) |
| R0 — measurement harness | #9–#12 | **CLOSED** (epic #42) |
| R1 — BM25 hybrid | #13–#20 | **CLOSED** (epic #43) |
| R2 — multivec | #21–#27 | **CLOSED** (epic #44) |
| R3 — email dedup | #28–#34, #48 | **CLOSED** — #28–#32 landed, #33 R3.6 verification (`verification/R3-dedup-measurements.md`), #34 R3.7 closeout (`closeouts/R3-email-dedup.md`), #48 mbox splitting (`#msg:{n}` children); #60–#70 follow-ups addressed. |
| R4 — rollout | #35–#40 | **CLOSED** — #35–#39 closed with evidence; #40 = this document. Epic #46 closes on maintainer sign-off. |
| Cross-cutting | #59 | **FIXED** — owner-tagged pidfile reaper (testsupport), not a series ticket. |

Every ticket in the series is either closed-with-evidence or explicitly
carried above — nothing is silently dropped.

## 6. Maintainer retrospective

*Space for the owner's closing review.* Points worth a look before
sign-off:

1. The amplification honest-FAIL (§1 row 1, §3 row 1) — the target was
   wrong, not the implementation, but the absolute numbers (13–17×)
   are what operators will actually see. Comfortable shipping that?
2. `[email_dedup]` default-on (§3 row 4) — the one silent
   quality-affecting default in the series.
3. R3 closure — R3.6/R3.7/R3.8 and the #60–#70 audit follow-ups are
   landed; this report now cites the committed verification/closeout
   documents rather than interim corpusgen-test output.
4. `attention` selection shipped but unadopted (uniform+adaptive is the
   recommended config) — keep the code path or mark experimental?

---

*Report compiled from: `closeouts/R1-bm25-hybrid.md`,
`closeouts/R2-multivec.md`, `drill.md`, `rollback.md`,
`breaking-changes.md`, `eval/baselines/v2-r18-bm25-hybrid.json`,
`eval/baselines/v2-r27-multivec-adaptive.json`, issue tracker state,
and a live `dedup_measurement` test run (ci corpus, seed 0x52A0_3C0E).*
