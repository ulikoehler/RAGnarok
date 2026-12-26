# Golden query sets

Versioned JSONL query sets consumed by `ragnarok-eval` (R0.2). Each line:

```json
{"query": "invoice INV-2024-0044 payment status",
 "relevant": [{"doc": "maildir/.Archive/cur/abc.M123.4.host:2,S", "grade": 3}],
 "tags": ["exact-term", "en"]}
```

- `doc` is a **corpus-relative path** exactly as it appears in
  `corpus-truth.json` (`maildir/…` or `docs/…`). The harness resolves it
  against indexed document paths — maildir keys match on the `uniq`
  stem embedded in the `maildir://` vpath, fs keys on path suffix.
- `grade`: 3 = entity in the document's own paragraphs, 2 = only via
  quoted material, 1 = tangential. Grades feed nDCG; recall/MRR count
  grade ≥ 1.
- `tags` drive the per-tag breakdown. Current vocabulary: `exact-term`,
  `semantic`, `de`, `en` (the issue's "german"/"english" slices),
  `email-metadata`, `quoted-thread`, `fs-doc`, `negative-control`.
  Queries with `relevant: []` are negative controls — excluded from
  metric means, kept for inspection.

## `golden-ci.jsonl`

120 queries authored against the **ci-profile corpus**
(`ragnarok-corpusgen --profile ci`, default seed). Relevance was resolved
deterministically from `corpus-truth.json` (own-paragraph entity
mentions → grade 3, quote-only → grade 2) plus parsed RFC-5322 headers
for the email-metadata queries — assisted authoring, then reviewed.

**This file is reviewed data, not code.** Changes to queries,
relevance judgments, or grades require review by at least two people —
they move every metric the redesign is measured against. Regenerate the
underlying corpus with the same seed before touching relevance; a new
seed invalidates every `doc` path.
