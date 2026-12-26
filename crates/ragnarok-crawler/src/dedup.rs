//! R3.3 cross-document email quote dedup — pure planning half.
//!
//! [`collect`] extracts every dedup-relevant paragraph from an email
//! document's text blocks (via [`crate::quotes`]); the pipeline claims
//! the hashes in the `dedup_paragraphs` registry (atomic, before
//! embedding) and [`apply`]
//! applies the safety-invariant rules:
//!
//! * sender's own text (`is_new`) is ALWAYS embedded and claimed;
//! * quoted paragraphs are dedup-eligible only when they pass the
//!   `[crawler.email_dedup]` gates (depth / size);
//! * an eligible paragraph whose hash is already registered to a
//!   DIFFERENT document is skipped — its lines are masked out of
//!   `embed_text` and a `dedup_refs` row is written;
//! * everything else (unregistered = orphan, own-doc, ineligible) is
//!   embedded and claimed — completeness always beats purity.
//!
//! Masking preserves byte length exactly (deduped chars become
//! same-width spaces, newlines kept) so the chunker can slice
//! `embed_text` at the same offsets as `text`.

use crate::quotes;
use ragnarok_core::config::EmailDedupConfig;
use ragnarok_core::model::TextBlock;
use std::collections::{BTreeMap, BTreeSet, HashSet};

/// Registry scheme tag stored on `dedup_paragraphs.scheme` rows and
/// `documents.metadata["dedup.scheme"]` — shared with the R4.1
/// staleness probe via `ragnarok_core::config::EMAIL_DEDUP_SCHEME`.
pub const SCHEME: &str = ragnarok_core::config::EMAIL_DEDUP_SCHEME;

/// One dedup-relevant paragraph lifted out of a text block.
struct Hit {
    /// Index into the `blocks` slice the paragraph came from.
    block: usize,
    /// `dedup_v1` content hash (see [`quotes::para_hash`]).
    hash: String,
    /// Inclusive `(start, end)` line span in `blocks[block].text`.
    lines: (u32, u32),
    /// Sender's own text — never deduped.
    is_new: bool,
    /// Quote depth (0 for signature/list-footer material).
    depth: u8,
    /// Normalized length — the `max_paragraph_chars` gate measures the
    /// paragraph's canonical size, not its raw wrap.
    chars: usize,
}

/// Outcome of [`apply`]: masked embed texts plus the registry writes
/// the document commits with its chunk rows.
#[derive(Debug, Default)]
pub struct DedupPlan {
    /// Hashes this document embeds — `dedup_paragraphs` claims.
    pub claims: Vec<String>,
    /// Hashes this document skipped — `dedup_refs` rows.
    pub refs: Vec<String>,
    /// Observability counters for document metadata.
    pub paragraphs: usize,
    pub deduped: usize,
    pub deduped_bytes: usize,
}

/// Unique paragraph hashes across all blocks — the registry lookup
/// set. Kept separate from [`apply`] so the pipeline can query the DB
/// before mutating blocks.
pub fn hashes(blocks: &[TextBlock]) -> Vec<String> {
    let mut out: BTreeSet<String> = BTreeSet::new();
    for hit in collect(blocks) {
        out.insert(hit.hash);
    }
    out.into_iter().collect()
}

/// Extract dedup-relevant paragraphs from every block of an email
/// document. Non-email docs never reach this — the caller gates on
/// `DocType::Email`.
fn collect(blocks: &[TextBlock]) -> Vec<Hit> {
    let mut hits = Vec::new();
    for (bi, block) in blocks.iter().enumerate() {
        if block.text.is_empty() {
            continue;
        }
        let segs = quotes::segment_body(&block.text);
        for p in quotes::paragraphs(&segs) {
            hits.push(Hit {
                block: bi,
                hash: p.hash,
                lines: p.line_range,
                is_new: p.is_new,
                depth: p.depth,
                chars: p.normalized.chars().count(),
            });
        }
    }
    hits
}

/// Whether a paragraph is eligible for registry dedup under `cfg`.
/// `is_new` paragraphs never are (always embedded). Signature/
/// list-footer material (`!is_new`, depth 0) is always eligible —
/// boilerplate dedup is the point; `min_quote_depth` only gates real
/// `>`-style quote regions.
fn eligible(hit: &Hit, cfg: &EmailDedupConfig) -> bool {
    if hit.is_new {
        return false;
    }
    if cfg.max_paragraph_chars > 0 && hit.chars > cfg.max_paragraph_chars {
        return false;
    }
    hit.depth == 0 || hit.depth >= cfg.min_quote_depth
}

/// Full planning entry point. `skipped` is the set of hashes owned by
/// OTHER documents — produced by the atomic `claim_dedup` registry
/// call BEFORE embedding (issue #30 race semantics: the loser of a
/// concurrent claim dedups rather than double-embedding). Mutates
/// `blocks` in place: blocks that lost paragraphs get `embed_text`
/// set to the byte-length-preserving masked text.
pub fn apply(
    blocks: &mut [TextBlock],
    skipped: &HashSet<String>,
    cfg: &EmailDedupConfig,
) -> DedupPlan {
    let hits = collect(blocks);
    let mut plan = DedupPlan {
        paragraphs: hits.len(),
        ..DedupPlan::default()
    };
    let mut claims: BTreeSet<String> = BTreeSet::new();
    let mut refs: BTreeSet<String> = BTreeSet::new();
    let mut seen: HashSet<&str> = HashSet::new();
    // block -> inclusive line spans to mask
    let mut spans: BTreeMap<usize, Vec<(u32, u32)>> = BTreeMap::new();

    for hit in &hits {
        let owned_by_other = skipped.contains(&hit.hash);
        if eligible(hit, cfg) && owned_by_other {
            plan.deduped += 1;
            plan.deduped_bytes += hit.chars;
            spans.entry(hit.block).or_default().push(hit.lines);
            refs.insert(hit.hash.clone());
            continue;
        }
        // embedded: new text, ineligible quote, orphan, or own content
        if seen.insert(hit.hash.as_str()) {
            claims.insert(hit.hash.clone());
        }
    }
    plan.claims = claims.into_iter().collect();
    plan.refs = refs.into_iter().collect();

    for (bi, block_spans) in spans {
        if let Some(block) = blocks.get_mut(bi) {
            let mut spans = block_spans;
            expand_marker_lines(&block.text, &mut spans);
            block.embed_text = Some(mask_lines(&block.text, &spans));
        }
    }
    plan
}

/// Quote-marker-only lines (`>`, `>> `, `| ` — prefix with nothing
/// after it) belong to no paragraph's line span, but they are quote
/// scaffolding, not content: absorb them into adjacent masked spans
/// so a fully-deduplicated region leaves NO residue in embed text.
fn expand_marker_lines(text: &str, spans: &mut Vec<(u32, u32)>) {
    let lines: Vec<&str> = text.split_inclusive('\n').collect();
    let marker_only = |i: usize| -> bool {
        let line = lines[i];
        let content = line.strip_suffix('\n').unwrap_or(line);
        let (depth, rest) = quotes::strip_prefix(content);
        depth > 0 && rest.trim().is_empty()
    };
    for sp in spans.iter_mut() {
        while sp.1 + 1 < lines.len() as u32 && marker_only(sp.1 as usize + 1) {
            sp.1 += 1;
        }
        while sp.0 > 0 && marker_only(sp.0 as usize - 1) {
            sp.0 -= 1;
        }
    }
    // expansion can make spans overlap — merge
    spans.sort_unstable();
    let mut merged: Vec<(u32, u32)> = Vec::with_capacity(spans.len());
    for &(s, e) in spans.iter() {
        if let Some(last) = merged.last_mut() {
            if s <= last.1 + 1 {
                last.1 = last.1.max(e);
                continue;
            }
        }
        merged.push((s, e));
    }
    *spans = merged;
}

/// Blank the given inclusive line spans out of `text`, preserving
/// byte length exactly: every non-`\n` char in a masked line becomes
/// spaces of the same UTF-8 width. Result is always valid UTF-8 and
/// `out.len() == text.len()`.
pub fn mask_lines(text: &str, spans: &[(u32, u32)]) -> String {
    if spans.is_empty() {
        return text.to_string();
    }
    let masked: BTreeSet<u32> = spans.iter().flat_map(|(s, e)| *s..=*e).collect();
    let mut out = String::with_capacity(text.len());
    for (i, line) in text.split_inclusive('\n').enumerate() {
        let has_nl = line.ends_with('\n');
        let content = if has_nl {
            &line[..line.len() - 1]
        } else {
            line
        };
        // '\r' of a CRLF pair is part of the content and gets masked
        // with the line — the '\n' itself is always preserved.
        if masked.contains(&(i as u32)) {
            for ch in content.chars() {
                out.extend(std::iter::repeat_n(' ', ch.len_utf8()));
            }
            if has_nl {
                out.push('\n');
            }
        } else {
            out.push_str(line);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn blk(text: &str) -> TextBlock {
        TextBlock::plain(text)
    }

    fn cfg() -> EmailDedupConfig {
        EmailDedupConfig::default()
    }

    #[test]
    fn mask_lines_preserves_byte_length_and_newlines() {
        let text = "hello wörld\nsecond line\nthird";
        let masked = mask_lines(text, &[(0, 0)]);
        assert_eq!(masked.len(), text.len());
        assert!(masked.starts_with("            \n")); // 12 bytes → 12 spaces
        assert!(masked.contains("second line"));
        assert!(masked.ends_with("third"));
    }

    #[test]
    fn mask_lines_multibyte_chars() {
        // 'é' is 2 bytes — masked region must stay valid UTF-8
        let text = "café au lait\nnext";
        let masked = mask_lines(text, &[(0, 0)]);
        assert_eq!(masked.len(), text.len());
        assert!(masked.is_char_boundary(masked.len()));
        assert_eq!(masked.lines().next().unwrap().trim(), "");
    }

    #[test]
    fn apply_new_text_always_claims() {
        let mut blocks = vec![blk("Brand new paragraph about quokkas.\n\nMore new words.")];
        let plan = apply(&mut blocks, &HashSet::new(), &cfg());
        assert_eq!(plan.deduped, 0);
        assert_eq!(plan.refs.len(), 0);
        assert!(!plan.claims.is_empty());
        assert!(blocks[0].embed_text.is_none());
    }

    #[test]
    fn apply_quoted_registered_is_skipped() {
        // seed the registry with the parent's paragraph hash
        let parent = "The deployment finished at noon yesterday.";
        let parent_norm = quotes::normalize_para(parent);
        let h = quotes::para_hash(&parent_norm);
        let mut existing = HashSet::new();
        existing.insert(h.clone());

        let reply_body = format!("Ack.\n\n> {parent}\n>\n> trailing quote line here.");
        let mut blocks = vec![blk(&reply_body)];
        let plan = apply(&mut blocks, &existing, &cfg());
        assert!(plan.deduped >= 1);
        assert!(plan.refs.contains(&h));
        // masked embed text still has the same byte length
        let et = blocks[0].embed_text.as_ref().unwrap();
        assert_eq!(et.len(), reply_body.len());
        assert!(!et.contains("deployment finished"));
        assert!(et.contains("Ack."));
    }

    #[test]
    fn apply_orphan_quote_is_indexed() {
        // quoted text never registered → orphan rule: embed + claim
        let mut blocks = vec![blk(
            "> Some orphaned quote nobody owns.\n>\n> Second orphan line.",
        )];
        let plan = apply(&mut blocks, &HashSet::new(), &cfg());
        assert_eq!(plan.deduped, 0);
        assert!(!plan.claims.is_empty());
        assert!(blocks[0].embed_text.is_none());
    }

    #[test]
    fn apply_own_hash_is_reembedded() {
        // re-index: registry says WE own the hash → embed again
        let para = "Our own earlier paragraph text.";
        let _h = quotes::para_hash(&quotes::normalize_para(para));
        // self-owned hashes never appear in `skipped` — own content
        // always re-embeds (crash-retry / re-index safety)
        let existing = HashSet::new();
        let mut blocks = vec![blk(&format!("> {para}"))];
        let plan = apply(&mut blocks, &existing, &cfg());
        assert_eq!(plan.deduped, 0);
        assert!(blocks[0].embed_text.is_none());
    }

    #[test]
    fn min_quote_depth_gates_real_quotes() {
        let para = "Depth one quoted material for gating.";
        let h = quotes::para_hash(&quotes::normalize_para(para));
        let mut existing = HashSet::new();
        existing.insert(h);
        // min_quote_depth = 2 → depth-1 quotes are ineligible
        let c = EmailDedupConfig {
            enabled: true,
            min_quote_depth: 2,
            max_paragraph_chars: 0,
            ..EmailDedupConfig::default()
        };
        let mut blocks = vec![blk(&format!("> {para}"))];
        let plan = apply(&mut blocks, &existing, &c);
        assert_eq!(plan.deduped, 0);
        assert!(blocks[0].embed_text.is_none());
        // depth-2 quote IS eligible
        let mut blocks = vec![blk(&format!(">> {para}"))];
        let plan = apply(&mut blocks, &existing, &c);
        assert_eq!(plan.deduped, 1);
    }

    #[test]
    fn max_paragraph_chars_bypasses_dedup() {
        let para = "x".repeat(500);
        let h = quotes::para_hash(&quotes::normalize_para(&para));
        let mut existing = HashSet::new();
        existing.insert(h);
        let c = EmailDedupConfig {
            enabled: true,
            min_quote_depth: 1,
            max_paragraph_chars: 100,
            ..EmailDedupConfig::default()
        };
        let mut blocks = vec![blk(&format!("> {para}"))];
        let plan = apply(&mut blocks, &existing, &c);
        assert_eq!(plan.deduped, 0);
    }
}
