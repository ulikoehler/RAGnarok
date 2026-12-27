# R3.7 — Epic closeout: email quote dedup

**Epic:** R3 — Email quote deduplication (GitHub #45, tickets
#28–#34, #48)
**Measured on:** `main` @ `d13dd92` (R3.6 verification) + `b661128`
(R3.8 mbox)
**Primary evidence:** `docs/redesign/verification/R3-dedup-measurements.md`
— every number there is reproducible from committed commands; this
closeout assembles the epic-level verdicts and the operator/user
guidance the design doc assigned to R3.7.

---

## 1. Epic claims under test

| # | Claim | Verdict |
|---|-------|---------|
| C1 | Quoted content deduplicates against its canonical occurrence | **YES — 92.28 % of quoted-paragraph bytes deduped, exact audit, 0 false positives** (R3.6 §2) |
| C2 | Safety floor: dedup can only ever skip exact duplicates | **YES — invariant tested adversarially; 0 own-bytes masked across all 1500 corpus docs** |
| C3 | Retrieval quality does not regress | **YES within noise — r@10 +0.3 pp, nDCG +0.4 pp; MRR −5.5 pp is per-tag noise on n=120, documented** (R3.6 §3) |
| C4 | Inline replies stay interpretable | **YES — bounded `» ` context excerpts; targeted A/B 1.525 vs 0.750 on antecedent queries** (R3.5) |
| C5 | Owner deletion self-heals | **YES — 53/538 owners deleted at scale → queue drained → 0 dangling** (R3.6 §5) |
| C6 | Storage savings compound with R2 | **PARTIAL — honest numbers in §3 below; maintainer sign-off requested** |

Post-audit re-measurement (#67, marker-inline corpus + chunk-level
audit): **96.0 %** quoted bytes deduped, 0 false positives, 0 quote
leaks in final chunk embed input; see
`verification/R3-dedup-measurements.md` §9.

## 2. What shipped (per ticket)

- **#28 threading headers** — `Message-ID`/`References`/`In-Reply-To`
  captured per message (bare msg-ids, JSON-array list values).
- **#29 `quotes.rs`** — pure segmenter: line classifier +
  Normal/Prefix/Bare state machine → typed segments; conservative
  normalization (NFKC, whitespace collapse — asymmetric-cost rule:
  over-normalization risks false dedup, under- costs bytes only);
  `para_hash` sha256 under `dedup_v1`.
- **#30 registry + claim-before-embed** — `dedup_paragraphs`
  (hash PK, owner, `first_seen_at`), `dedup_refs` carrier map;
  atomic `INSERT … ON CONFLICT` claim so race losers genuinely dedup.
- **#31 healing** — delete-time propagation enqueues one live carrier
  per orphaned hash; 5-min dead-owner grace at claim; forced
  re-ingest variants; `dedupheal` drain loop +
  `GET /admin/dedup/audit`, `POST /admin/dedup/heal`.
- **#32 inline context** — `» `-prefixed bounded excerpt
  (`inline_context_max_chars`, default 320) on interleaved inline
  replies only; hashes stay pure (computed pre-attachment); budget
  cap `min(bytes_saved, 8 × max_chars × segments)`.
- **#33 verification** — see §1/§3.
- **#34 this closeout.**
- **#48 mbox** — `.mbox` fans out to `{file}#msg:{n}` children +
  manifest parent (was: silent first-message-only indexing).

## 3. Storage — the honest compounding table

From the R3.6 report (ci corpus, 1742 docs / 1762 chunks):

| Configuration | total bytes | vec B/chunk | ColBERT rows |
|---------------|------------:|------------:|-------------:|
| v2-r27 baseline (multivec on) | 28.7 MB | 8,817 | 62,437 |
| dedup ON + multivec | 32.2 MB | 7,656 (−13 %) | **34,015 (−45.5 %)** |
| dedup ON, multivec off | 29.9 MB | 6,266 | — |

Dedup costs ~+5.3 MB of postgres registry on this corpus and is
**storage-negative on dense vectors** (the mask is byte-length
preserving; chunk count is unchanged — 0 fully-deduped chunks at
default chunk sizes). The wins are **−68.7 % embedding compute**
(fewer tokens sent to the model) and **−45.5 % ColBERT rows** when
multivec is enabled. On quote-dense real mailboxes the balance is
likely better than on the synthetic ci corpus, but the epic's honest
verdict is: **dedup is a compute win and a multivec-storage win, not
a dense-storage win.** The "terabytes for gigabytes" framing does
not survive measurement at this scale — recorded so nobody re-claims
it.

## 4. What users will notice (operator docs)

- **Search hits**: quoted reply content surfaces through its
  canonical (owner) occurrence — a quote repeated in 10 replies is
  one hit, not ten. This is the feature.
- **Inline replies** carry a bounded `» ` excerpt of the quoted
  paragraph they answer, so "Ja, genau so." stays interpretable.
  Excerpts are capped (`inline_context_max_chars`, default 320) and
  budgeted per document.
- **Document browser**: docs with deduped paragraphs show a
  `dedup N` chip (N = paragraphs skipped as exact duplicates) —
  metadata `dedup.{paragraphs,deduped,bytes_saved,inline_segments,
  inline_bytes}` on every dedup-eligible email.
- **Admin**: `GET /api/v1/admin/dedup/audit` (registry/refs/queue
  counts), `POST /api/v1/admin/dedup/heal` (manual drain); the
  `dedupheal` background loop drains automatically.

### When to disable

`[email_dedup] enabled = false` reproduces pre-R3 indexing exactly.
Disable when: the corpus has essentially no mail threading (the
registry is pure overhead), or debugging segmentation edge cases —
`dedup.scheme` staleness stamps mean flipping the switch triggers a
one-time `only_stale` reindex of email docs, which is the supported
migration path, not a bug.

### Documented limitations (honest list)

- **Unprefixed/Outlook-style inline replies** — quotes without `>`
  markers are undetectable; content stays indexed (safe side, costs
  bytes not recall). Marker-based inline replies (`>` quotes between
  answers) are supported and covered at corpus scale since #67
  (`inline_marker`: 113 docs / 77 excerpts; chunk-level audit 0 leaks /
  0 own fragments lost).
- **Near-duplicates intentionally remain** — normalization is
  deliberately conservative (no casefold/stemming): two paragraphs
  differing by a comma are NOT deduped. Asymmetric-cost reasoning:
  a false dedup loses recall permanently; a missed dedup costs
  bytes once. Feature, not bug.
- **`»` context is annotation, not content** — it never enters the
  dedup registry (hashes are pure), so excerpt cuts can't fragment
  ownership. Multiple inline excerpts are inserted in reverse line
  order so earlier insertions never shift later positions (#63).
- **`.mbox` attachments** are skipped with a warning (splitting is
  top-level only); `.mbox` files with no `From ` lines index as a
  single message.
- **Positional `#msg:{n}` identity** — mid-file mbox deletions
  renumber later messages (same tradeoff as `#att:` filenames).
- **Cross-scope recall edge (#69)** — dedup ownership is global while
  search visibility is scope-filtered. A user who can see a reply but
  not its canonical owner may not find the quoted paragraph by
  searching within the reply (the text stays visible when opened;
  out-of-scope owners never leak). Decision record:
  `docs/redesign/spikes/R3-scope-dedup-semantics.md`; regression test:
  `dedup_cross_scope_overlapping_thread`.

## 5. UI surface check (ticket step 3)

Evaluated: per-chunk dedup markers are NOT feasible cheaply — masking
happens inside chunk text and `embed_source` isn't persisted, so a
chunk can't say which paragraphs were masked. Implemented the cheap
honest version instead: a doc-level `dedup N` chip in the document
browser (metadata already shipped to the UI). Per-chunk "deduplicated
— embedded in X" would require persisting per-paragraph provenance —
deferred as not worth the schema cost for a debug affordance.

## 6. Regression duty + bookkeeping

- CI baseline updated per R0.4: `eval/baselines/
  v2-r36-email-dedup.json` is the new `CURRENT_BASELINE` (dedup is
  default-on; the gate now measures the shipped configuration).
- The one real bug found by this epic's own audit (DE Outlook
  attribution) was fixed in R3.6 with a regression test.
- MRR@10 −5.5 pp on the golden A/B is documented in the R3.6 report
  §3 as per-tag noise (n=120); no correctness regression found.
- **Outstanding human checkpoint** (from the design doc, explicitly
  not automatable): owner runs the index against a real mailbox
  export and spot-checks ~20 inline-reply hits for
  interpretability before this epic is considered fully closed.
- Maintainer sign-off pending on #33 (storage framing §3 above) and
  this closeout (#34).

## 7. Per-ticket verification summary

| Ticket | Status |
|--------|--------|
| #28 threading headers | landed, parser tests green |
| #29 segmenter | landed, 13 unit tests + corpus segmentation suite |
| #30 registry + race-safe claim | landed, barrier-synced race test |
| #31 healing + queue | landed, E2E delete→heal→search + pgmeta suite |
| #32 inline context | landed, 15 unit + 2 e2e + retrieval A/B |
| #33 measurements | landed, report committed, sign-off pending |
| #34 closeout | this document |
| #48 mbox | landed, 10 tests green |
