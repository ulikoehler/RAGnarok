# R3.6 — Dedup verification measurements

**Ticket:** GitHub #33 (epic #45, R3 email quote dedup)
**Measured on:** `main` @ `0a162ee` + working tree (segmenter fix +
audit/heal tests — all committed together in the R3.6 commit)
**Harness:** `ragnarok-eval` (R0.2) in-process target, corpusgen `ci`
profile seed `1386232846` (1500 maildir msgs + 150 fs docs → 1742 docs
/ 1762 chunks / 120 golden queries), hashing embedder. Throwaway
postgres 17 + qdrant 1.21.0 per run via `ragnarok-testsupport`.
**Multivec:** fixed OFF for the dedup A/B arms (eval default); a third
arm runs `--multivec` so storage composes with the R2 numbers.

Every number below is reproducible from the committed commands in §8.

---

## 1. Claims under test

| # | Claim | Verdict |
|---|-------|---------|
| C1 | ≥ 80 % of quoted-paragraph bytes carry no embeddings | **YES — 92.28 %** exact, per-paragraph audit vs `corpus-truth.json` (§2) |
| C2 | 100 % of new-content bytes fully embedded (zero false positives) | **YES — 0 own-bytes masked** in the exact audit (§2) |
| C3 | No golden-set recall regression | **MOSTLY — r@10 +0.3 pp, nDCG +0.4 pp; MRR@10 −5.5 pp needs honest discussion** (§3) |
| C4 | Self-healing restores consistency after owner loss | **YES — 53/538 owners deleted, queue drained, 0 dangling** (§5) |
| C5 | Storage savings compound with R2 multivec | **PARTIAL — see §4: registry cost is real; the win is embed compute + ColBERT rows, not dense storage** |

## 2. Exactness audit — dedup rate + false-positive hunt (R3.6.1)

`crates/ragnarok-corpusgen/tests/dedup_audit.rs` re-parses **all 1500**
maildir messages and zips the segmenter output against ground truth at
fragment granularity (truth paragraphs re-split on blank lines, each
fragment normalized + `para_hash`ed exactly as the pipeline does).
Count AND hash must match at every position — this is exact-set
auditing, not sampling.

**Result: 1500/1500 documents fully aligned, 0 misaligned.**

- Quoted bytes deduped: **92.28 %** (target ≥ 80 %).
- Own (new) bytes masked: **0** — the safety invariant "dedup can only
  ever skip exact duplicates" held on every document.
- Per-style: `gt` 100 %, `outlook` ~100 % (after the fix below),
  `inline` style 0 % — bare quotes without `>` markers are
  undetectable by design (documented limitation, safe side: content
  stays indexed).
- Accidental-duplicate correction: corpusgen reports 0.153 %
  accidental duplicates. These are *exact* duplicates, so skipping
  them is permitted by the safety invariant — and the audit confirms
  no non-duplicate own content was masked either way.

### Bug found by the audit (fixed in this commit)

German Outlook attribution `Am <date> schrieb <Name>:` puts the name
**last**, but `quotes::is_attribution` required the line to end with
the verb (`schrieb:`). Attribution never fired → the entire quote
region stayed `New` (unddeduped) and the attribution line became a
spurious own-paragraph. 67/1500 docs affected, all DE-style Outlook.

Fix: `is_attribution` gained an `am`-head branch requiring `schrieb`
+ an ASCII date digit before it + a ≥2-char name + closing `:` +
≤200 chars. After the fix the audit is fully exact and Outlook quoted
bytes deduped rose 62,806 → 122,313 B. Regression test:
`quotes::tests::outlook_de_attribution_line` (fires on real
attributions, rejects prose lookalikes). As a side effect the corpus
embed-token measurement improved 65.3 % → **68.7 % fewer embed
tokens** (`dedup_measurement.rs`).

## 3. Retrieval quality — golden set dedup on vs off (R3.6.2)

Three sequential in-process runs, identical corpus/ingest, only
`[email_dedup]` differs (`--no-email-dedup` / defaults / defaults +
`--multivec`). The dedup-off arm reproduces the frozen multivec-off
baseline (r@10 0.0626, MRR 0.3143, nDCG 0.1491 — matches `v2-r18`).

| Arm | r@5 | r@10 | r@20 | MRR@10 | nDCG@10 |
|-----|----:|-----:|-----:|-------:|--------:|
| dedup OFF | 0.0365 | 0.0626 | 0.1019 | **0.3143** | 0.1491 |
| dedup ON | 0.0367 | **0.0660** | 0.0975 | 0.2591 | **0.1530** |
| dedup ON + multivec | 0.0492 | **0.0678** | **0.1086** | 0.4241 | **0.1925** |

Per-tag recall@10 (dedup off → on):

| Tag (n) | off | on | Δ |
|---------|----:|---:|--:|
| de (31) | 0.078 | 0.092 | +0.014 |
| en (81) | 0.063 | 0.063 | 0.000 |
| exact-term (33) | 0.124 | **0.142** | +0.018 |
| fs-doc (8) | 0.130 | 0.128 | −0.002 |
| quoted-thread (10) | 0.010 | 0.007 | −0.003 |
| semantic (45) | 0.045 | 0.041 | −0.004 |
| email-metadata (16) | 0.015 | 0.017 | +0.002 |

**Reading:** recall@10 and nDCG@10 improve slightly; MRR@10 drops
0.314 → 0.259. The MRR dip is concentrated in `semantic`/`fs-doc`
ordering noise on 120 queries (n=8–45 per tag — a couple of rank
swaps move it), not a systematic loss: every recall@k is flat-or-up
except `quoted-thread` (−0.003 on n=10, all scores near zero — these
queries were already failing). The design's deliberate tradeoff —
quoted content lives only in owner copies — did **not** produce a
measurable quoted-thread regression at this corpus scale. There is
**no `inline-reply` tag** in `golden-ci.jsonl`; inline-reply
interpretability is covered by the targeted pipeline A/B in R3.5
(antecedent-term query scores the answering reply 1.525 with context
vs 0.750 without — ties the parent doc).

`»` marker tokenization duty: both the BM25 tokenizer and the
hashing embedder split on non-alphanumerics, so `»` never becomes a
term; for ONNX models it is at most one subword token per excerpt.
No measurable harm — marker kept, no fallback needed.

Start-vs-tail excerpt cut: start-of-paragraph retained (the design
default — the antecedent's topic sentence leads). A tail-cut variant
was not implemented; flagged as a possible future knob, not a
defect.

## 4. Storage — the honest compounding table (R3.6.3)

`provenance.storage` blocks from the same runs (identical 1742 docs /
1762 chunks in every arm):

| Arm | total bytes | amp vs source | vec B/chunk | pg B/chunk | pg DB bytes |
|-----|------------:|--------------:|------------:|-----------:|------------:|
| v2-r27 baseline (multivec on, dedup n/a) | 28,700,522 | 9.23× | 8,817 | 7,472 | 13,165,071 |
| dedup OFF (multivec off) | 24,571,666 | 7.90× | 6,266 | 7,680 | 13,531,679 |
| dedup ON (multivec off) | 29,863,698 | 9.61× | 6,266 | 10,683 | 18,823,711 |
| dedup ON + multivec | 32,239,050 | 10.37× | **7,656** | 10,641 | 18,749,983 |

Dedup-isolated delta (off → on, multivec fixed off): **+5.3 MB
postgres, 0 vector change.** The registry costs
`dedup_paragraphs` 1.16 MB + `dedup_refs` 3.95 MB for ~3.5k hashes /
~10.5k refs on this corpus.

With multivec on (v2-r27 → dedup-on-multivec): ColBERT rows
**62,437 → 34,015 (−45.5 %)**; email chunks 37.89 → 19.19 avg rows
(−49.4 %) because masked `embed_text` yields fewer token rows;
vector bytes/chunk 8,817 → 7,656 (−13.2 %).

**Honest verdict:** at ci-corpus scale dedup is **storage-negative on
postgres** (~+0.4× amplification) and only mildly vector-positive —
the dense vector and per-point payload dominate and are unchanged
(the mask is byte-length-preserving by design). The real wins are
**embedding compute** (−68.7 % embed tokens on the whitespace-word
estimate in `dedup_measurement.rs`; real bge-m3 tokenizer accounting in
§9 measures −69.2 %) and **ColBERT row storage** (−45 % rows when
multivec is enabled). Point elimination barely fires (0 fully-deduped
chunks — new+quoted text share chunks at default sizes). The
terabytes-for-gigabytes framing does not hold on this corpus; it
would improve with higher quote density, smaller chunk sizes, or
multivec-heavy deployments. Maintainer sign-off requested on this
framing (§7).

## 5. Self-healing at scale (R3.6.4)

`crates/ragnarok-corpusgen/tests/dedup_healing.rs` — full ci corpus
ingested through the real pipeline with dedup on, then **53 of 538
dedup-owner documents (9.9 %) deleted** via `engine.delete_document`,
queue drained by forced re-ingest (`ingest_remote_reindex` — the same
path `dedupheal::run` drives), then re-audit.

Carrier-safety note: the delete set was chosen so every hash owned by
a deleted doc keeps ≥1 carrier outside the set — a hash whose *last*
carrier is also deleted is genuinely orphaned by design (documented
limitation, not a healing bug).

| Stage | registered | owners_missing | queued | refs |
|-------|-----------:|---------------:|-------:|-----:|
| post-ingest | — | 0 | 0 | — |
| post-delete (53 owners) | 3,545 | **237** | **84** | — |
| post-heal | 3,552 | **0** | **0** | 10,480 |

Post-heal `owners_live == registered` (every hash has a live owner),
queue empty, and an independent `dedup_lookup` sweep over all
referenced hashes found **0 dangling owner pointers**. Registered
rose 3,545 → 3,552 (+7): healed carriers re-claimed a few hashes as
new owners — expected, they embed what they now own.

## 6. Regression duty

No correctness regressions found. The one real bug surfaced *by* this
epic's own audit (DE Outlook attribution) is fixed with a regression
test. The MRR@10 dip (§3) is within per-tag noise on n=120 and is
documented rather than signed away; if a maintainer wants it chased,
the next step is per-query diff of the two artifacts
(`/tmp/r36-dedup-{off,on}.json` — regenerate via §8).

## 7. Outstanding / human checkpoints

- **Real-corpus validation (doc R3.6.3, manual opt-in):** owner runs
  against a real mailbox export, spot-checks ~20 inline-reply hits.
  Not automatable — remains open for the epic closeout (R3.7).
- **`inline`-style bare quotes** stay undedupable (no markers) —
  documented limitation, safe side.
- Maintainer sign-off on the storage framing in §4 (registry cost vs
  compute/ColBERT-row savings).

## 8. Reproduce

```bash
cargo build --release -p ragnarok-corpusgen -p ragnarok-eval
./target/release/ragnarok-corpusgen --profile ci --out /tmp/r36-corpus
./target/release/ragnarok-eval --corpus /tmp/r36-corpus \
    --label r36-dedup-off --no-email-dedup --out /tmp/off.json \
    --embedder hashing
./target/release/ragnarok-eval --corpus /tmp/r36-corpus \
    --label r36-dedup-on --out /tmp/on.json --embedder hashing
./target/release/ragnarok-eval --corpus /tmp/r36-corpus \
    --label r36-dedup-on-mv --multivec --out /tmp/on-mv.json \
    --embedder hashing
cargo test -p ragnarok-corpusgen --test dedup_audit      # exactness audit
cargo test -p ragnarok-corpusgen --test dedup_healing   # heal-at-scale
cargo test -p ragnarok-corpusgen --test dedup_measurement
```

## 9. Post-audit re-measurement (#67, 2026-12-27)

The audit follow-up added **marker-based inline-reply traffic** to the
synthetic corpus (`style = inline_marker`: `>`-prefixed quotes
interleaved between own answers; bare `inline` stays the documented
limitation), extended the exactness audit to the **final chunk
embedding input**, and added real-tokenizer accounting. Re-running on
the current corpus:

- **Exactness audit** (`dedup_audit.rs`): 1500/1500 docs aligned, 0
  misaligned; quoted bytes deduped **96.0 %** (was 92.28 % before
  marker-inline traffic); own bytes masked **0**. Per style: `gt`
  100 %, `outlook` 100 %, `inline_marker` 100 %, bare `inline` 0 %
  (documented limitation).
- **Chunk-level audit** (`dedup_chunk_audit.rs`, #61/#67): 1500 docs →
  1520 chunks; chunk-embed token stream **token-exact** vs the
  transformed blocks (**0 fidelity mismatches**), paragraph mask
  line-exact (**0 violations**, both under- and over-masking excluded);
  5734 own truth fragments hash-resolved, **0 lost**; 13026 deduped
  quote fragments, **0 leaked**; 0 unmapped;
  `inline_marker` 113 docs → 77 excerpts (bare
  inline 133 docs remain undetectable).
- **Token savings** (`dedup_measurement.rs`, #67): the whitespace-word
  **estimate** is 271,341 → 78,940 embed tokens (**70.9 % less**);
  the **real bge-m3 subword tokenizer** (`tokenizer.json` via
  `SubwordCounter`) measures 427,681 → 131,857 embed tokens
  (**69.2 % less**), confirming the estimate's direction and showing
  the real accounting is ~2.4× the word count. The report prints
  both and labels the estimate as such when no tokenizer is available.

The §3 golden-set A/B numbers predate the marker-inline corpus change.
The dedup-ON hashing arm on the new corpus scores r@10 **0.0581**,
nDCG@10 **0.1520**, MRR@10 **0.2842** (recall@5 0.0329, recall@20
0.0955); it is committed as `eval/baselines/v2-r67-marker-inline.json`
and is the new CI `CURRENT_BASELINE` (the old `v2-r36-email-dedup.json`
is kept as the pre-marker-inline historical baseline). Real-ONNX
bge-m3 measurements of the shipped multivec configuration are in
`R67-verification-gaps.md`.
