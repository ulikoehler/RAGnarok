# R3 design decision — cross-scope paragraph dedup ownership (#69)

**Status:** decided — **global corpus-wide ownership is intentional**
**Scope:** R3.3 registry (`dedup_paragraphs` / `dedup_refs`), scoped
search (`Permitted` / `effective_search_scope`)
**Decision date:** 2026-12-27

## Question

Paragraph dedup ownership is **global across the corpus**, while search
visibility is **scope-filtered per user**. If user A can access a reply
but not the first/owner document in a thread, the reply's quoted
paragraph is masked out of its embedding input because the inaccessible
owner embeds it. The content is still visible when the reply is opened
and in stored chunk text, but it is **not searchable within A's
scope** via the reply. Is that acceptable, or should ownership be
partitioned/permission-aware?

## Decision

**Keep ownership global across the corpus; do not partition by scope,
source, or permissions.** This is a recall/visibility edge, **not** a
data leak: all API surfaces still enforce scope on hits, document
streaming and chunks (out-of-scope ids answer 404 with no existence
leak).

Why global:

1. **The safety invariant is exact content identity, not visibility.**
   Dedup only skips byte-identical normalized paragraphs; ownership is a
   content-addressed property of the corpus. Partitioning would make the
   same paragraph ownable in several domains without improving
   correctness.
2. **Grants are mutable and non-hierarchical.** `grants` map users to
   filters with allow/deny modes; deny wins and admins bypass.
   Permission-aware ownership would have to re-own/re-embed paragraphs
   whenever a grant, filter, or user changes — every ACL edit would
   become an index migration. Source partitioning fails for the same
   reason: grants routinely span multiple sources.
3. **Scope-partitioned domains multiply storage.** Each partition would
   re-embed the same quoted paragraph, re-introducing the amplification
   R3 exists to remove; there is no stable partition key for a document
   reachable through overlapping filters.
4. **No confidentiality regression.** Masking removes vectors, not
   text: the reply's stored chunk text still contains the quote for
   authorized viewers. Search results, chunk listing, streaming and
   chat tools all apply the same effective scope, so an inaccessible
   owner can never surface through another document's vectors.

## Accepted tradeoff (documented for operators/users)

A user whose scope includes a reply but excludes the canonical owner may
not find the quoted paragraph by searching inside that reply; they can
still read it when the reply is opened (stored text is intact) and its
inline `» ` excerpt remains searchable where R3.5 attached one. A user
whose scope includes the owner (or both documents) finds it normally.
Operators who consider this recall gap unacceptable for a specific
deployment can disable dedup (`[email_dedup] enabled = false`) and
reindex stale email docs — at the cost of the R3 storage/compute
savings.

## Healing scope

Healing considers **document existence only** — not grants or scopes.
When an owner is deleted or modified away, the registry propagates
re-embedding to a live carrier document regardless of which users can
see it, so corpus completeness is independent of ACL state. Recomputing
carriers from grants would be unstable (grants change) and unnecessary
for the no-leak guarantee.

## Verification

`crates/ragnarok-server/src/lib.rs` —
`dedup_cross_scope_overlapping_thread` covers an overlapping-thread
fixture with restrictive path grants:

- user allowed only the reply path cannot search the quoted phrase
  through the reply and never receives the owner in hits/streams
  (owner stream/chunks answer 404);
- the reply's stored chunk text still contains the quote;
- the reply's new content remains searchable;
- a user allowed the owner path finds the quoted paragraph;
- admin sees both scopes' allowed results.

## Follow-ups (not commitments)

- If measurements show a material recall loss for restricted users, a
  future option is a permission-aware "re-embed on scope miss" fallback
  or per-scope domain sharding — both require a real storage/ACL design
  and are deliberately out of scope for R3.
- The R3.6 verification report (`R3-dedup-measurements.md`) measures
  dedup on a single global scope; cross-scope recall is carried as a
  documented limitation, not a defect.
