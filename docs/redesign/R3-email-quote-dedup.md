# Epic R3 — Email quotation de-duplication with inline-reply context

> **STATUS — design background, superseded as plan of record.** This
> document predates the postgres pivot (`PG0-storage-architecture-decision.md`).
> The implementation-facing ticket series now lives in **GitHub issues**
> — epic R3: [#45](https://github.com/ulikoehler/RAGnarok/issues/45), tickets #28–#34. Where this document conflicts with the GitHub tickets, the
> tickets win. **~95% unaffected by the pivot** — the epic is crawler-side;
> registry tables simply become postgres tables. This document remains
> the design authority for R3.

The largest quality×storage lever for mail corpora. Today every reply
re-indexes its entire quoted chain: in a thread of depth *n* the root
message's text is embedded and stored *n* times, total chain volume is
O(n²). This epic indexes each unique passage (approximately) once per
corpus — while preserving enough quoted context around inline replies
that search hits and RAG answers remain interpretable.

**Current state recap:**
- `EmailParser` (`parsers/email.rs`) extracts subject/from/to/date +
  body text. **No `Message-ID`/`In-Reply-To`/`References` capture** —
  verified: the headers are simply never read. Bodies are pushed as
  single blocks and chunked verbatim.
- Both ingestion paths (`.eml`/maildir files via `parse_with`, IMAP via
  blob-fetch-then-same-parser) funnel through `index_parsed`
  (`pipeline.rs:361`), and `preprocess::clean` already runs per block
  there — one choke point, which this epic extends rather than
  bypasses.
- Originals are **never** needed for indexing fidelity: streaming/view
  re-reads the source (fs/remote/blob). This is the license to
  transform embedding text aggressively — the user-visible document is
  unaffected. Only search-hit *snippets* show transformed text, and for
  inline replies the transformed form is the more readable one anyway.

**Terminology used throughout:**
- *segment* — a contiguous typed span of a message body (new text,
  quoted text at depth d, quote header, signature, …)
- *paragraph* — blank-line-separated unit inside a segment after line
  unwrapping; the dedup granularity (ADR-3)
- *orphan quote* — a quoted paragraph whose hash is not in the
  registry (its parent message isn't indexed — different mailbox,
  missing history, first contact with a thread)

---

## R3.1 — Thread-identity headers

**Priority:** P0 · **Estimate:** 1–2 days · **Depends on:** —

### Work

- [ ] R3.1.1 — extend `EmailParser::parse` to capture into
      `doc.metadata`: `message_id` (bracket-stripped, lowercased),
      `in_reply_to`, `references` (full list, space-separated as they
      arrive), plus `thread_root` = first `References` entry else
      `in_reply_to` else own `message_id`. mail-parser 0.11 exposes all
      three — verify accessor names in the crate API during
      implementation.
- [ ] R3.1.2 — subject normalization fallback: `thread_key` =
      `thread_root` when present, else `subj:` + normalized subject
      (strip `^(re|aw|wg|fwd|fw|rv)\s*:\s*` repeatedly, trim, lowercase)
      — cross-MUA threading when headers are missing (mails through
      some ticketing systems lose References)
- [ ] R3.1.3 — verify propagation through **both** ingestion paths:
      fs/maildir path goes through the same parser so it's free; IMAP
      path parses blobs through the same parser too — confirm with a
      test rather than assuming (the imap pipeline test harness with
      scripted sockets already exists per AGENTS.md)
- [ ] R3.1.4 — metadata survives into `documents.metadata_json` (it
      does automatically — parsed metadata is copied into the record)
      and is queryable; no scope-predicate additions in v1 (an
      `emailThread` predicate is a natural later addition — note it in
      the scope docs as a follow-up idea, don't build it)

### Acceptance criteria

- Fixture mail with full headers yields all metadata keys; a reply
  chain of 3 shares one `thread_root`.
- Mails without any threading headers still index exactly as before
  (no hard dependency introduced).

---

## R3.2 — Quote segmentation engine

**Priority:** P0 · **Estimate:** 5–8 days · **Depends on:** R0.3
(corpus + ground truth to test against)

This is the epic's correctness core and deserves the largest share of
implementation care. Over-splitting (marking new text as quoted) loses
recall; under-splitting only costs storage. **When uncertain, classify
as new** — the asymmetry is deliberate and must be documented in the
module header.

### Design

New module `crates/ragnarok-crawler/src/quotes.rs`, pure functions,
fully unit-tested, no I/O:

```rust
pub enum SegmentKind {
    New,                    // sender's own words
    QuoteHeader,            // attribution line / original-message header
    Quoted { depth: u8 },   // quoted content at nesting depth
    ForwardHeader,          // "---------- Forwarded message -------"
    Signature,              // "-- "-delimited or detected sign-off
    ListFooter,             // mailing-list boilerplate
}

pub struct Segment {
    pub kind: SegmentKind,
    pub text: String,          // raw text of the span (prefixes intact)
    pub line_range: (u32, u32),
}

pub fn segment_body(text: &str, cfg: &QuoteConfig) -> Vec<Segment>
```

**Line-level signals** (composed, not either/or):

1. *Prefix depth*: count of leading quote markers per line —
   `[ \t]*(>|»|│|\||})[ \t]?` repeated; depth = marker count. Covers
   Gmail/Thunderbird/plaintext culture. `}` appears in some MUAs;
   keep the charset configurable-in-code, documented.
2. *Attribution headers* — single lines matching (case-insensitive,
   trimmed): ends with `wrote:` / `schrieb:` / `a écrit\s?:` /
   `escribió:` / `scrisse:` / `schreef:` / `escreveu:` — the family
   `^(on|am|le|el|il|op|em)\b.{5,120}` + tail verb. Plus literal
   separators: `-----original message-----`, `-----ursprüngliche
   nachricht-----` (and `weitergeleitete` variants), dashes/underscores
   rules (`_{10,}`, `-{10,}` only when followed by a header block —
   a bare dashes line is NOT enough, it's common in plaintext art).
3. *Outlook header blocks*: consecutive lines `^(From|Von|De)\s*:`
   + `^(Sent|Gesendet|Enviado)\s*:` (+ optionally `To/An/Cc/Subject`)
   — two or more consecutive header-ish lines inside the body mark a
   quote region start.
4. *Forward markers*: `-{5,}\s*forwarded message\s*-{5,}` /
   `weitergeleitete nachricht` + following `From:/Subject:` block.
   Forwarded content is depth+1 but **not deduped away when the
   original isn't in corpus** — forwards are how threads escape into
   new threads; treat as normal quoting, the orphan rule handles the
   rest.
5. *Signature*: exact `-- ` line (RFC-3676) → rest (bounded, ≤ 15
   lines) is signature; heuristic sign-offs without delimiter
   (`Sent from my …`, `Von meinem …`, `Get Outlook for …` family —
   small curated list, conservative).
6. *List footers*: `_{5,}` followed by unsubscribe/mailman boilerplate
   lines — conservative; only the exact tail region.

**State machine** (the part that makes or breaks it):

```text
state = (prefix_depth, region_depth)
for each line:
    d = prefix depth of line
    if line is attribution/separator header:
        region_depth += 1; emit QuoteHeader; enter quoted region
    if in quoted region:
        # Outlook-style regions have NO prefixes — everything until the
        # next boundary belongs to the quote:
        if prefix style region:  effective = max(d, region entry depth)
        else:                    effective = region_depth (unless a NEW
                                 depth-0 attribution boundary hits)
    else:
        effective = d
```

The subtle part — **region exits**. In prefix-style quoting, a run of
depth-0 non-blank lines after quoted lines means the sender is writing
again (inline reply or bottom-post). In Outlook regions there is no
such signal: everything after the header block is quoted until another
nested header appears or the body ends. Inline replies *in Outlook
mails* are therefore only detectable when the replier typed inside the
prefix-quoted part OR when heuristics apply (blank line + short
sentence + blank line inside a large quoted region — **too speculative
for v1: Outlook inline replies keep full context, meaning they are
treated as new-only-above-the-first-quote and the rest stays quoted.
Document this limitation; the R0.3 corpus captures it as tagged
cases so the recall cost is measured, not imagined**.)

**Paragraph reconstruction** (`unwrap`):
within each maximal run of same-depth quoted lines: split paragraphs
on blank lines, join wrapped lines inside paragraphs with single
spaces (format=flowed unaware — fixed-width wrapping is the common
case; joining ALL non-blank consecutive lines is correct for wrapped
text and harmless for genuinely short lines since they were part of
the same logical paragraph more often than not — validate against
corpus ground truth). Emit normalized paragraphs with their raw
spans: `Vec<Para{depth, normalized, raw}>`.

### Sub-tickets

- [ ] R3.2.1 — line classifier (prefix depth, attribution families,
      literal separators, header blocks) with per-signal unit tests —
      include the tricky negatives: a `>` inside a diff or code paste
      is depth-prefixed but… actually *is* treated as quoted — accept
      and document; a line ending in `wrote:` as part of prose must
      not trigger (require line START anchor + short length bound)
- [ ] R3.2.2 — region state machine + segment emission
- [ ] R3.2.3 — paragraph unwrap/normalization (`normalize_para`) —
      collapse whitespace, strip zero-width/nbsp, trim; hashing-ready
      canonical form
- [ ] R3.2.4 — signature + list-footer detection (conservative,
      config-gated)
- [ ] R3.2.5 — golden fixture suite: the R0.3 corpus manifest IS the
      expected segmentation — test the segmenter against every
      generated message variant, per MUA style, en+de+fr at minimum;
      target: ≥ 95% paragraph-level classification agreement, 100% on
      prefix-style threads
- [ ] R3.2.6 — HTML-only mails: v1 segments the post-`html_to_text`
      output (blockquote structure already flattened — measurable
      quality loss on gmail-html threads); **spike sub-task**: assess
      extracting `<blockquote>`/`.gmail_quote` structure *before*
      stripping — if cheap, do it (big quality win for html-only
      corpus); if not, document as known limitation with numbers

### Acceptance criteria

- Corpus agreement targets above met; disagreements triaged — every
  systematic miss either fixed or documented-limitation'd.
- Pathological inputs can't hang or blow up: 1 MB single-line body,
  10k alternating blank lines, all-`>` body, nested depth 20 (depth
  counter saturates at 255 — trivial, but test it).

---

## R3.3 — Cross-document quote dedup + registry

**Priority:** P0 · **Estimate:** 5–8 days · **Depends on:** R3.2

### Design (ADR-3 — full text inline here)

**Granularity: per normalized paragraph, exact hash, corpus-wide.**

```sql
CREATE TABLE quote_registry (
    para_hash TEXT PRIMARY KEY,    -- hex sha-256 of normalized paragraph
    owner_doc TEXT NOT NULL,       -- document id that indexed it
    first_seen INTEGER NOT NULL
);
CREATE TABLE quote_refs (
    doc_id TEXT NOT NULL,          -- document that quotes (skips) this hash
    para_hash TEXT NOT NULL,
    PRIMARY KEY (doc_id, para_hash)
);
CREATE INDEX idx_quote_refs_hash ON quote_refs(para_hash);
```

**Ingest-time algorithm** (runs in `index_parsed` for
`doc_type == Email`, after R3.5.1's ordering decision):

```text
paragraphs = unwrap(segment_body(body))
embed_units = []
for para in paragraphs:
    h = sha256(para.normalized)
    if para is New:
        embed_units.push(para)                  # new content always indexed
        registry.register(h, this_doc)          # future replies dedup against it
    else:  # quoted at any depth
        if h in registry:
            refs.insert(this_doc, h)            # known content — skip embedding
            stats.deduped_bytes += len
        else:
            embed_units.push(para)              # ORPHAN: index it — completeness
            registry.register(h, this_doc)      #    beats purity
```

Properties this design is chosen for:

- **Order-independent completeness**: every unique paragraph is
  embedded at least once regardless of ingestion order — whichever
  copy arrives first becomes canonical owner. (Order does affect
  *which* doc owns it, never *whether* it's indexed.)
- **Depth-independent matching**: normalization strips all depth
  prefixes, so the same passage matches at depth 0/1/2/… — a reply's
  depth-1 quote of the parent matches the parent's depth-0 original,
  and the grandchild's depth-2 copy matches both.
- **Inline-reply-safe**: interleaved new text is `New`, always kept —
  dedup never touches it; its readability is R3.4's job.
- **Thread-agnostic**: hashing needs no threading headers at all —
  works across mboxes, forwards, missing-headers cases. Thread
  metadata (R3.1) is enrichment, not a correctness dependency.

Rejected alternatives (for the ADR record): per-block hashing (one
inserted comment line defeats it — paragraphs degrade gracefully);
fuzzy/similarity matching (near-dup detection — real gains exist at
the margins but complexity + false-positive risk high; possible v2,
noted); thread-tree reconstruction dedup (requires complete threads +
reliable headers — fragile exactly where real corpora are messy);
content-only-addressed chunking (major chunker redesign — benefit
doesn't justify).

**Owner deletion healing** (R3.3.4 — the sharp edge):
when the document owning hash H is deleted, other docs that skipped H
now lack that content in the index — silent recall loss. Mechanism:

```text
on delete_document(doc):
    orphaned = registry rows owned by doc
    for h in orphaned:
        candidates = refs.docs_for(h) minus deleted docs
        if candidates: mark the first one needs_reindex
        else: drop the registry row (content genuinely gone)
    reindex propagation: needs_reindex docs re-ingest → orphan rule
    re-indexes their copies → new owner emerges → refs repaired
```

Implementation: `needs_reindex` can ride the existing per-document
reindex endpoint machinery (`POST /documents/{id}/reindex` logic
invoked internally — queue in a small table, drain in a background
task; do NOT piggyback on user-visible job state). Eventual
consistency is fine — a few minutes' hole beats complexity; document
the window.

Interaction with **unchanged-hash skip**: reindex must bypass the
content-hash skip fast path (the source bytes didn't change — the
*index* did), following how `POST /documents/{id}/reindex` already
forces re-parse.

### Sub-tickets

- [ ] R3.3.1 — `normalize_para` + hashing + per-paragraph decomposition
      (done with R3.2.3 but hash-stability tested across MUA re-wrap
      variants: same paragraph wrapped at 72 vs 100 cols must hash
      equal — that's the unwrap test)
- [ ] R3.3.2 — registry + refs tables, transactional integration in
      `index_parsed`/`replace_chunks` — registry updates commit with
      the document or not at all
- [ ] R3.3.3 — embedding-text construction (embed_units assembly +
      orphan rule) + dedup stats counters
- [ ] R3.3.4 — owner-deletion healing + reindex-propagation queue +
      the unchanged-hash bypass + eventual-consistency tests
- [ ] R3.3.5 — cascading interactions audit: attachment children
      (`#att:` paths — quoted text inside attachments is NOT deduped,
      different content type, document why), `reindex` admin job (mass
      reindex with dedup active — ordering effects: a mass reindex in
      path-sorted order re-parents ownership deterministically; test
      idempotence: two consecutive mass reindexes produce identical
      registry state)

### Acceptance criteria

- On the R0.3 corpus: ≥ 80% of quoted-paragraph bytes skipped at
  embedding time (measured by the stats counters) with **zero**
  unique-paragraph loss — every manifest paragraph is findable via
  search (automated completeness assertion over the manifest).
- Owner-deletion test: delete the root message of a depth-8 thread;
  within the healing window all previously-deduped content is
  searchable again (test drives the propagation queue synchronously).
- Determinism: same corpus ingested twice in the same order →
  identical registry.

---

## R3.4 — Inline-reply context preservation

**Priority:** P0 · **Estimate:** 3–4 days · **Depends on:** R3.2

### The problem in one paragraph

Inline replies answer *specific quoted paragraphs* with often
content-free words: "Ja, genau so." / "agreed, +1" / "Nein — siehe
unten." Stripped of the quote, the chunk is uninterpretable for
embedding and useless as a search hit; worse, the *answer's* semantic
content lives entirely in what it answers. This is the user's
explicit requirement: dedup must "give some of the context" for
inline answers.

### Design

**Detection**: a `New` segment is *inline* when it occurs after the
first quoted material in the body (anything that isn't pure top-post
structure). Consecutive inline new+quote alternation = interleaved
reply pattern.

**Context attachment**: for each inline new segment, select the
nearest preceding quoted paragraph (same message, depth-normalized)
and prepend a bounded excerpt:

```text
» <context excerpt, up to inline_context_tokens words, ellipsis-cut at
   word boundary, prefix-stripped>
<the reply text verbatim>
```

- `inline_context_tokens` default 64 (config `[crawler.email]`); the
  excerpt is cut from the *start* of the quoted paragraph (usually the
  part being answered — measure; alternative tail-cut evaluated in
  R3.6 — keep both behind an internal enum during development, pick by
  eval, expose nothing in config)
- one context block per inline segment, even when consecutive segments
  answer the same quoted paragraph (chunk packing will naturally
  dedupe visually — do not over-engineer cross-segment context
  sharing)
- the marker `» ` is chosen because it is already quote culture in
  plain text, tokenizes as a separate token in any sane tokenizer, and
  reads correctly in hit snippets. **Validate tokenization impact on
  the embedding model in the R3.6 eval — if `»` measurably hurts, the
  fallback is no marker at all (context lines simply precede).**
- hashing interaction (important subtlety): paragraph hashes are
  computed on the **pure** new/quoted text BEFORE context attachment —
  context is annotation, not content; otherwise the same answer with
  different context-excerpt cuts would fragment the registry. Document
  in code.

**Budget safety**: total context bytes per document capped at
`min(quote_bytes_saved, 8 × inline_context_tokens × max_inline_segments)`
— loose cap, real purpose: pathological alternating structures (500
one-line inline replies) don't re-inflate the document beyond a
bounded fraction of what dedup saved. Counter telemetry per doc.

### Sub-tickets

- [ ] R3.4.1 — inline detection + alternation-pattern unit tests.
      Truth table to implement as a test matrix: (a) all new text
      before the first quote = top-post — no context needed, it reads
      standalone; (b) new text strictly *between* quoted segments =
      inline — gets context; (c) trailing new text after the final
      quote = bottom-post — no context (the whole chain naturally
      precedes it in the same or neighbouring chunks); (d) mixed
      patterns (starts top-post, goes inline) — only the interleaved
      segments get context. Only case (b) receives context.
- [ ] R3.4.2 — excerpt selection + cutting (word-boundary ellipsis,
      multi-paragraph preceding quotes: nearest wins)
- [ ] R3.4.3 — assembly format + embedding/hit-display eval of marker
      choice (`» ` vs none) on the `inline-reply` golden slice
- [ ] R3.4.4 — budget cap + counters

### Acceptance criteria

- Every `inline-reply`-tagged golden query hits with the *answering*
  chunk (not just the source-of-the-question chunk) AND the hit text
  contains enough context for a human to interpret the answer —
  operationalized: needle context phrase from the manifest appears in
  the same or adjacent chunk text.
- Pure top-post threads carry zero context overhead (no regression
  into re-inflation).

---

## R3.5 — Pipeline/chunker integration, config, metrics

**Priority:** P1 · **Estimate:** 3–4 days · **Depends on:** R3.3, R3.4

### R3.5.1 — Preprocessing order

Current single choke point: `preprocess::clean` per block in
`index_parsed`. New order for email docs, decided deliberately:

```text
raw body
  → quote segmentation (on raw — markup artifacts don't exist in
    plain bodies; HTML-only mails already passed html_to_text at parse)
  → per-paragraph preprocess::clean (opaque blobs stripped BEFORE
    hashing — a pasted base64 image inside a quote must not fragment
    dedup across copies where one MUA inlined it and another didn't)
  → normalization + hashing
  → embed-unit assembly (+ inline context)
  → chunker (unchanged — it receives ordinary blocks)
```

The chunker itself needs **no** changes — input transformation is
upstream. Verify page/line_range bookkeeping survives: email blocks
are page-0, line ranges recomputed on transformed text (they index
into embedding text — hit display uses the same text, consistent).

### R3.5.2 — Config

```toml
[crawler.email]
quote_mode = "dedup"     # off | dedup  (default dedup — off is the escape hatch)
inline_context_tokens = 64
strip_signatures = true
strip_list_footers = true
max_depth = 8            # nesting beyond flattens to depth 8
```

`quote_mode = "off"` must reproduce v1 behavior exactly (byte-identical
embedding input — tested: it's the rollback story). Runtime toggle
exposure per existing `RuntimeConfig` culture; changing it affects new
ingests only, staleness/reindex story is R4.3.

### R3.5.3 — Metrics & observability

- per-document metadata: `quote_dedup_bytes`, `inline_segments`,
  `thread_key` presence
- telemetry counters → `EngineStats`-adjacent: total deduped bytes,
  registry size, orphan rate (orphan quotes / all quotes — high orphan
  rates signal cross-mailbox threads; interesting ops signal, surfaced
  in stats endpoint)
- `inspect storage` (R0.1) gains the dedup ratio per mail source

### Sub-tickets

- [ ] R3.5.1 — ordering implementation + regression tests that
      `preprocess` behaviors (base64 stripping, html stripping) still
      compose correctly inside quoted material
- [ ] R3.5.2 — config surface + strict validation + off-mode byte
      equivalence test
- [ ] R3.5.3 — counters/metadata/stats surfacing
- [ ] R3.5.4 — chunker-boundary tests: inline-context assembly across
      chunk boundaries (an answer and its context must land in the
      same chunk — worst case the excerpt repeats; acceptable,
      verified by test not assumed)

---

## R3.6 — Verification: recall regression + storage re-measurement

**Priority:** P0 · **Estimate:** 2–3 days · **Depends on:** R3.5, R0.2

- [ ] R3.6.1 — golden-set regression run: full corpus recall@10 vs
      R0.4 baseline — overall no regression; slice analysis per tag:
      `inline-reply` recall is the headline number (target: ≥ baseline
      of the untransformed index — note the baseline itself must be
      measured on v1 ingestion for a fair A/B)
- [ ] R3.6.2 — storage re-measurement: dedup ratio per corpus
      (target ≥ 80% quoted bytes skipped), end-to-end amplification
      factor — feed numbers into `BASELINE.md` as the first "after"
      column
- [ ] R3.6.3 — real-corpus validation (manual, opt-in): owner runs
      against a real mailbox export; spot-check 20 inline-reply hits
      for interpretability; findings recorded in the PR. Not automatable
      — explicitly a human checkpoint before closing the epic.

---

## R3.7 — mbox splitting investigation

**Priority:** P2 · **Estimate:** 1–3 days · **Depends on:** —

`.mbox` is registered as an email extension but `MessageParser::parse`
treats input as ONE message — a concatenated mbox either yields the
first message or corrupt semantics (verify what actually happens).
Real mbox handling needs `From `-line splitting into per-message
documents (deterministic paths `{file}#msg:{n}` mirroring the `#att:`
pattern). Investigate, implement if small, otherwise explicitly reject
the extension with a documented error instead of silently misindexing
— honest behavior beats wrong behavior. Independent of quote dedup
but discovered because of it; small enough to fit anywhere in the
series.

---

## Epic-level risks

- **False-positive quote detection in non-mail content**: segmentation
  runs only for `DocType::Email` — but mails carry pasted code, diffs,
  meeting notes with `>` bullets. Every over-classification loses
  recall. Mitigations: conservative classifier + the orphan rule (even
  misfired content stays indexed unless it's *byte-identical* to
  something already registered — false-positive classification alone
  never drops unique content; only exact-duplicate content is ever
  skipped. This invariant — **dedup can only ever skip exact
  duplicates** — is the safety floor of the whole epic: write it in
  the module header and test it adversarially).
- **Line-unwrap joining errors** merge two distinct paragraphs into
  one hash — effect: near-miss dedup failures, not correctness loss
  (both copies indexed — costs bytes, not recall). Acceptable failure
  direction by design.
- **Registry growth**: one row per unique paragraph — at 40 B/row
  average a 1 M-paragraph corpus is trivially small. Non-issue, but
  state it.
- **Interaction with R2**: less unique text → fewer chunks → fewer
  multivec rows: the epics multiply. But ordering matters for
  measurement — R3.6 must run with multivec mode fixed (default) so
  the storage deltas attribute cleanly.
