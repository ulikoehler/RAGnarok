//! R3.5 — inline-reply bounded context excerpts (issue #32, design
//! doc `docs/redesign/R3-email-quote-dedup.md` §R3.4).
//!
//! Inline replies answer specific quoted paragraphs with often
//! content-free words ("Ja, genau so."). Once dedup masks the quote
//! out of the embedding input the answer is uninterpretable, so each
//! *inline* new segment gets a bounded `» `-prefixed excerpt of its
//! nearest preceding quoted paragraph prepended — in BOTH the stored
//! chunk text (display) and the embed input.
//!
//! Detection truth table (only case (b) receives context):
//!   (a) new text before the first quote        → top-post, standalone
//!   (b) new text strictly between quoted segs  → inline, gets context
//!   (c) new text after the final quote         → bottom-post, chain
//!                                               precedes it naturally
//!   (d) mixed                                  → only interleaved segs
//!
//! Hashing interaction: paragraph hashes were already computed on the
//! PURE text by [`crate::dedup`] before this transform runs — context
//! is annotation, not content, so excerpt cuts can never fragment the
//! dedup registry.
//!
//! Budget: total inserted context per document is capped at
//! `min(deduped_chars_saved, 8 × inline_context_max_chars × inline
//! segments)` — a loose bound whose real purpose is keeping
//! pathological alternating structures from re-inflating the document
//! beyond a bounded fraction of what dedup saved.

use ragnarok_core::config::EmailDedupConfig;
use ragnarok_core::model::TextBlock;

use crate::quotes::{self, SegmentKind};

/// Word-wrap width for excerpt lines — keeps `» ` lines readable in
/// hit snippets and roughly matches plain-text quote culture.
const EXCERPT_WRAP: usize = 72;

/// Per-document outcome — surfaced as `dedup.inline_*` metadata.
#[derive(Debug, Default)]
pub struct InlineStats {
    /// Inline segments that received an excerpt.
    pub segments: usize,
    /// Total bytes inserted (excerpt lines + `» ` prefixes + blanks).
    pub bytes: usize,
}

/// One pending insertion: `(line_index, text)` — `text` is inserted
/// before `line_index` and always ends with `\n`.
struct Insert {
    line: usize,
    text: String,
}

/// Attach bounded context excerpts to inline new segments across
/// `blocks`. `saved_chars` is the document's dedup byte saving
/// (`DedupPlan::deduped_bytes`) — the budget cap's first term; `0`
/// means nothing was masked, so quotes still carry their own context
/// and no excerpts are needed. Mutates `text` AND `embed_text` (when
/// present) with byte-identical insertions so the chunker's
/// same-offset embed slicing stays aligned.
pub fn attach(blocks: &mut [TextBlock], saved_chars: usize, cfg: &EmailDedupConfig) -> InlineStats {
    let mut stats = InlineStats::default();
    if !cfg.inline_context || cfg.inline_context_max_chars == 0 {
        return stats;
    }

    // Pass 1: collect candidate insertions per block.
    let mut per_block: Vec<Vec<Insert>> = Vec::with_capacity(blocks.len());
    let mut inline_count = 0usize;
    for block in blocks.iter() {
        let segs = quotes::segment_body(&block.text);
        // quoted_after[i] = any Quoted segment strictly after i
        let mut quoted_after = vec![false; segs.len()];
        let mut seen = false;
        for i in (0..segs.len()).rev() {
            quoted_after[i] = seen;
            if matches!(segs[i].kind, SegmentKind::Quoted { .. }) {
                seen = true;
            }
        }
        let mut inserts = Vec::new();
        // nearest preceding quoted paragraph (raw is already
        // prefix-stripped and wrap-reassembled by quotes::paragraphs)
        let mut antecedent: Option<quotes::Paragraph> = None;
        for (i, seg) in segs.iter().enumerate() {
            match seg.kind {
                SegmentKind::Quoted { .. } => {
                    if let Some(p) = quotes::paragraphs(std::slice::from_ref(seg)).last() {
                        antecedent = Some(p.clone());
                    }
                }
                SegmentKind::New if quoted_after[i] => {
                    if let Some(p) = &antecedent {
                        inline_count += 1;
                        inserts.push(Insert {
                            line: seg.line_range.0 as usize,
                            text: format_excerpt(&p.raw, cfg.inline_context_max_chars),
                        });
                    }
                }
                _ => {}
            }
        }
        per_block.push(inserts);
    }
    if inline_count == 0 {
        return stats;
    }

    // Pass 2: budget. cap = min(chars saved by dedup,
    // 8 × max_chars × inline segments); excerpts apply in document
    // order while they fit whole. Insertions are applied in REVERSE
    // line order per block so earlier insertions never shift the line
    // indices of later ones (#63 — multiple inline answers).
    let cap = saved_chars.min(8 * cfg.inline_context_max_chars * inline_count);
    let mut remaining = cap;
    for (block, inserts) in blocks.iter_mut().zip(per_block) {
        let mut accepted: Vec<Insert> = Vec::new();
        for ins in inserts {
            if ins.text.len() > remaining {
                continue;
            }
            remaining -= ins.text.len();
            stats.segments += 1;
            stats.bytes += ins.text.len();
            accepted.push(ins);
        }
        for ins in accepted.into_iter().rev() {
            insert_lines(&mut block.text, ins.line, &ins.text);
            if let Some(embed) = &mut block.embed_text {
                insert_lines(embed, ins.line, &ins.text);
            }
        }
    }
    stats
}

/// Build the insertion text for one excerpt: the paragraph's first
/// `max_chars` chars cut at a word boundary (ellipsis when truncated),
/// word-wrapped at [`EXCERPT_WRAP`] with a `» ` prefix per line, and a
/// trailing blank line separating context from the reply.
fn format_excerpt(raw: &str, max_chars: usize) -> String {
    // byte index of the (max_chars+1)-th char, or end of string
    let cut = raw
        .char_indices()
        .nth(max_chars)
        .map(|(i, _)| i)
        .unwrap_or(raw.len());
    let truncated = cut < raw.len();
    let mut end = cut;
    if truncated {
        // back off to the last whitespace at/before the cut so the
        // excerpt never ends mid-word
        if let Some(sp) = raw[..cut].rfind(char::is_whitespace) {
            end = sp;
        }
    }
    let body = raw[..end].trim_end();
    let body = if truncated {
        format!("{body}…")
    } else {
        body.to_string()
    };

    let mut out = String::new();
    for line in wrap_words(&body, EXCERPT_WRAP) {
        out.push_str("» ");
        out.push_str(&line);
        out.push('\n');
    }
    out.push('\n');
    out
}

/// Greedy word wrap at `width` chars; a single over-long word stays
/// on its own line rather than being split.
fn wrap_words(text: &str, width: usize) -> Vec<String> {
    let mut lines = Vec::new();
    let mut cur = String::new();
    for word in text.split_whitespace() {
        if !cur.is_empty() && cur.chars().count() + 1 + word.chars().count() > width {
            lines.push(std::mem::take(&mut cur));
        }
        if !cur.is_empty() {
            cur.push(' ');
        }
        cur.push_str(word);
    }
    if !cur.is_empty() {
        lines.push(cur);
    }
    lines
}

/// Insert `text` (always `\n`-terminated) before line `line` of `s`.
/// Line indices are identical between a block's `text` and masked
/// `embed_text` (masking preserves every `\n`), so applying the same
/// insertion to both keeps their byte offsets aligned.
fn insert_lines(s: &mut String, line: usize, text: &str) {
    let mut offset = 0usize;
    for (i, l) in s.split_inclusive('\n').enumerate() {
        if i == line {
            break;
        }
        offset += l.len();
    }
    s.insert_str(offset, text);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg() -> EmailDedupConfig {
        EmailDedupConfig {
            inline_context: true,
            inline_context_max_chars: 120,
            ..EmailDedupConfig::default()
        }
    }

    fn blk(text: &str) -> TextBlock {
        TextBlock::plain(text)
    }

    #[test]
    fn excerpt_cuts_at_word_boundary_with_ellipsis() {
        let raw = "alpha beta gamma delta epsilon zeta eta theta";
        let out = format_excerpt(raw, 20);
        assert_eq!(out, "» alpha beta gamma…\n\n");
    }

    #[test]
    fn excerpt_short_paragraph_has_no_ellipsis() {
        let out = format_excerpt("short answer here", 120);
        assert_eq!(out, "» short answer here\n\n");
    }

    #[test]
    fn top_post_gets_no_context() {
        // (a) all new text before the first quote
        let body = "Top post answer.\n\nOn Mon, A wrote:\n> quoted line one\n> quoted line two\n";
        let mut blocks = vec![blk(body)];
        let stats = attach(&mut blocks, 1000, &cfg());
        assert_eq!(stats.segments, 0);
        assert_eq!(blocks[0].text, body);
    }

    #[test]
    fn inline_reply_gets_bounded_excerpt() {
        // (b) new text strictly between quoted segments
        let body = "intro\n\n> first quoted para\n\nJa, genau so.\n\n> second quoted para\n";
        let mut blocks = vec![blk(body)];
        let stats = attach(&mut blocks, 1000, &cfg());
        assert_eq!(stats.segments, 1);
        let text = &blocks[0].text;
        assert!(text.contains("» first quoted para"));
        let pos_ctx = text.find("» first quoted para").unwrap();
        let pos_reply = text.find("Ja, genau so.").unwrap();
        assert!(pos_ctx < pos_reply);
        // blank line separates context from reply
        assert!(text[pos_ctx..pos_reply].contains("\n\n"));
    }

    #[test]
    fn bottom_post_gets_no_context() {
        // (c) trailing new text after the final quote
        let body = "> quoted one\n\n> quoted two\n\nThanks, closing remark.\n";
        let mut blocks = vec![blk(body)];
        let stats = attach(&mut blocks, 1000, &cfg());
        assert_eq!(stats.segments, 0);
    }

    #[test]
    fn mixed_pattern_only_interleaved_gets_context() {
        // (d) top-post intro, inline middle, bottom-post tail
        let body = "Top-level comment.\n\n> quote A\n\nInline answer A.\n\n> quote B\n\nInline answer B.\n\n> quote C\n\nBottom remark.\n";
        let mut blocks = vec![blk(body)];
        let stats = attach(&mut blocks, 1000, &cfg());
        assert_eq!(stats.segments, 2);
        let text = &blocks[0].text;
        assert!(text.contains("» quote A"));
        assert!(text.contains("» quote B"));
        assert!(!text.contains("» Top-level"));
        assert!(!text.contains("» Bottom"));
    }

    #[test]
    fn nearest_preceding_paragraph_wins() {
        // multi-paragraph quoted region: the LAST paragraph is nearest
        let body = "> para one distant\n>\n> para two nearest\n\nReply here.\n\n> later quote\n";
        let mut blocks = vec![blk(body)];
        let stats = attach(&mut blocks, 1000, &cfg());
        assert_eq!(stats.segments, 1);
        assert!(blocks[0].text.contains("» para two nearest"));
        assert!(!blocks[0].text.contains("» para one distant"));
    }

    #[test]
    fn embed_text_gets_identical_insertion() {
        let body = "> quoted context\n\nJa.\n\n> more quote\n";
        let mut b = blk(body);
        // simulate dedup masking: embed_text same length, quote masked
        let masked = body.replace("quoted context", &" ".repeat("quoted context".len()));
        assert_eq!(masked.len(), body.len());
        b.embed_text = Some(masked);
        let mut blocks = vec![b];
        let stats = attach(&mut blocks, 1000, &cfg());
        assert_eq!(stats.segments, 1);
        let blk = &blocks[0];
        // text and embed_text stay byte-identical in length and both
        // carry the context excerpt
        assert_eq!(blk.text.len(), blk.embed_text.as_ref().unwrap().len());
        assert!(blk
            .embed_text
            .as_ref()
            .unwrap()
            .contains("» quoted context"));
        // offsets still aligned: embed excerpt sits at same byte pos
        let t = blk.text.find("» quoted context").unwrap();
        let e = blk
            .embed_text
            .as_ref()
            .unwrap()
            .find("» quoted context")
            .unwrap();
        assert_eq!(t, e);
    }

    #[test]
    fn budget_cap_bounds_total_context() {
        // saved_chars tiny → cap = min(saved, 8*max*count) = saved
        let body = "> q1\n\nA1.\n\n> q2\n\nA2.\n\n> q3\n\nA3.\n";
        let mut blocks = vec![blk(body)];
        let stats = attach(&mut blocks, 10, &cfg()); // cap = 10 bytes
        assert!(stats.bytes <= 10);
        assert!(stats.segments < 3);
    }

    #[test]
    fn zero_saved_means_no_context() {
        // nothing deduped → quotes remain embedded → no excerpts needed
        let body = "> quoted\n\nAnswer.\n\n> more\n";
        let mut blocks = vec![blk(body)];
        let stats = attach(&mut blocks, 0, &cfg());
        assert_eq!(stats.segments, 0);
    }

    #[test]
    fn disabled_config_is_noop() {
        let body = "> quoted\n\nAnswer.\n\n> more\n";
        let mut blocks = vec![blk(body)];
        let mut c = cfg();
        c.inline_context = false;
        let stats = attach(&mut blocks, 1000, &c);
        assert_eq!(stats.segments, 0);
    }

    /// Full pure transform → chunking: dedup masks the quotes, inline
    /// attach adds the excerpt, and the resulting CHUNK's `embed_text`
    /// (the actual embedding input — not persisted, so verified here)
    /// carries context + answer while staying free of deduped quotes.
    #[test]
    fn chunk_embed_input_carries_excerpt_not_deduped_quote() {
        use ragnarok_core::{DocType, DocumentId, ParsedDocument};
        use std::collections::HashSet;

        // parent registers both paragraph hashes (its own new text —
        // hashes are is_new-agnostic, matching how the registry works)
        let mut parent = ParsedDocument::new("p.eml", DocType::Email);
        parent.blocks.push(TextBlock::plain(
            "Das Alpha-Szenario beschreibt den ersten Schritt des Plans.\n\n\
             Der Beta-Abschnitt enthält die Details zur Umsetzung.",
        ));
        let skipped: HashSet<String> = crate::dedup::hashes(&parent.blocks).into_iter().collect();

        let mut reply = ParsedDocument::new("r.eml", DocType::Email);
        reply.blocks.push(TextBlock::plain(
            "> Das Alpha-Szenario beschreibt den ersten Schritt des Plans.\n\n\
             Ja, genau so — das bestätigt den Zeitplan.\n\n\
             > Der Beta-Abschnitt enthält die Details zur Umsetzung.",
        ));
        let dcfg = EmailDedupConfig::default();
        let plan = crate::dedup::apply(&mut reply.blocks, &skipped, &dcfg);
        assert!(plan.deduped >= 2, "both quotes should dedup: {plan:?}");
        let stats = attach(&mut reply.blocks, plan.deduped_bytes, &dcfg);
        assert_eq!(stats.segments, 1);

        let chunks = crate::chunker::chunk_document(
            DocumentId::new(),
            &reply,
            crate::chunker::ChunkerConfig::default(),
        )
        .unwrap();
        let answer = chunks
            .iter()
            .find(|c| c.text.contains("Ja, genau so"))
            .expect("answer chunk");
        // display text: excerpt + answer + original quotes all present
        assert!(answer.text.contains("» Das Alpha-Szenario"));
        assert!(answer.text.contains("> Das Alpha-Szenario"));
        // embed input: excerpt + answer present, deduped quotes masked
        let embed = answer
            .embed_text
            .as_deref()
            .expect("deduped doc must carry embed_text");
        assert!(embed.contains("» Das Alpha-Szenario"));
        assert!(embed.contains("Ja, genau so"));
        assert!(!embed.contains("Beta-Abschnitt"), "deduped quote leaked");
        assert!(!embed.contains("> Das Alpha"), "masked quote leaked");
    }

    #[test]
    fn determinism_same_input_same_excerpt_bytes() {
        let body = "> quoted context paragraph\n\nAnswer one.\n\n> more\n\nAnswer two.\n\n> tail\n";
        let mut a = vec![blk(body)];
        let mut b = vec![blk(body)];
        let (sa, sb) = (attach(&mut a, 1000, &cfg()), attach(&mut b, 1000, &cfg()));
        assert_eq!(sa.segments, sb.segments);
        assert_eq!(sa.bytes, sb.bytes);
        assert_eq!(a[0].text, b[0].text);
        assert_eq!(a[0].embed_text, b[0].embed_text);
    }

    #[test]
    fn boundedness_excerpt_never_exceeds_config_bound() {
        // property-style sweep: antecedent lengths 1..=5000 chars,
        // excerpt content must stay within max_chars (+ ellipsis)
        for len in [1usize, 10, 64, 120, 321, 1000, 5000] {
            let antecedent = "wort ".repeat(len / 5 + 1);
            let body = format!("> {antecedent}\n\nAntwort.\n\n> später\n");
            let mut blocks = vec![blk(&body)];
            attach(&mut blocks, usize::MAX, &cfg());
            // sum excerpt content chars per contiguous `» ` block —
            // each excerpt's body must stay within max_chars (+ ellipsis)
            let mut excerpt_chars = 0usize;
            let mut in_excerpt = false;
            for line in blocks[0].text.lines().chain(std::iter::once("")) {
                if let Some(rest) = line.strip_prefix("» ") {
                    in_excerpt = true;
                    excerpt_chars += rest.trim_end_matches('…').chars().count();
                } else if in_excerpt {
                    assert!(
                        excerpt_chars <= 121,
                        "{len}B antecedent → {excerpt_chars} excerpt chars"
                    );
                    excerpt_chars = 0;
                    in_excerpt = false;
                }
            }
        }
    }

    #[test]
    fn outlook_bare_inline_reply_gets_no_pairing() {
        // unprefixed inline replies (Outlook style) classify as New
        // with no Quoted segments → safe-side no-context
        let body = "Thanks!\n\nFrom: a@b\nSent: Mon\n\nSome quoted text here.\n\nJa.\n";
        let mut blocks = vec![blk(body)];
        let stats = attach(&mut blocks, 1000, &cfg());
        assert_eq!(stats.segments, 0);
    }

    /// #63 regression: with two interleaved answers, each excerpt must
    /// be inserted immediately before ITS answer — earlier insertions
    /// must not shift later line indices (the second excerpt used to
    /// land before the preceding quote instead of before its answer).
    #[test]
    fn multiple_interleaved_answers_keep_excerpt_positions() {
        let body =
            "> quote alpha one\n\nAnswer one.\n\n> quote beta two\n\nAnswer two.\n\n> tail quote\n";
        let mut blocks = vec![blk(body)];
        let stats = attach(&mut blocks, 10_000, &cfg());
        assert_eq!(stats.segments, 2);
        let t = &blocks[0].text;
        let qa = t.find("> quote alpha one").unwrap();
        let ia = t.find("» quote alpha one").unwrap();
        let a1 = t.find("Answer one.").unwrap();
        let qb = t.find("> quote beta two").unwrap();
        let ib = t.find("» quote beta two").unwrap();
        let a2 = t.find("Answer two.").unwrap();
        let tail = t.find("> tail quote").unwrap();
        assert!(qa < ia && ia < a1, "excerpt alpha before answer one");
        assert!(a1 < qb, "quote beta stays after answer one");
        assert!(
            qb < ib && ib < a2,
            "excerpt beta immediately before answer two"
        );
        assert!(a2 < tail, "tail stays last");
    }

    /// #63 regression: nested quote depths pair the nearest preceding
    /// paragraph at any depth and insert at the right line.
    #[test]
    fn nested_quote_depths_multiple_excerpts() {
        let body = ">> nested alpha quote\n\nTop answer.\n\n>>> deep beta quote\n\nDeep answer.\n\n> tail\n";
        let mut blocks = vec![blk(body)];
        let stats = attach(&mut blocks, 10_000, &cfg());
        assert_eq!(stats.segments, 2);
        let t = &blocks[0].text;
        let ia = t.find("» nested alpha quote").unwrap();
        let a1 = t.find("Top answer.").unwrap();
        let qb = t.find(">>> deep beta quote").unwrap();
        let ib = t.find("» deep beta quote").unwrap();
        let a2 = t.find("Deep answer.").unwrap();
        assert!(ia < a1 && a1 < qb && qb < ib && ib < a2);
    }

    /// #63 regression: truncated German excerpt (umlauts preserved) is
    /// inserted directly before its answer.
    #[test]
    fn german_truncated_excerpt_before_answer() {
        let c = EmailDedupConfig {
            inline_context: true,
            inline_context_max_chars: 24,
            ..EmailDedupConfig::default()
        };
        let body = "> Guten Tag, anbei die Unterlagen für die Prüfung der Rechnung.\n\nVielen Dank für die schnelle Rückmeldung.\n\n> Mit freundlichen Grüßen\n";
        let mut blocks = vec![blk(body)];
        let stats = attach(&mut blocks, 10_000, &c);
        assert_eq!(stats.segments, 1);
        let t = &blocks[0].text;
        let ex = t.find("» Guten Tag,").expect("german excerpt");
        assert!(t[ex..].contains('…'), "truncated excerpt keeps ellipsis");
        let ans = t.find("Vielen Dank für die schnelle Rückmeldung.").unwrap();
        assert!(ex < ans, "excerpt precedes its German answer");
        // nothing between excerpt end and answer except the blank separator
        let between = &t[ex..ans];
        assert!(
            between.trim_end().ends_with("…\n") || between.trim_end().ends_with('…'),
            "excerpt directly precedes answer: {between:?}"
        );
    }

    /// #63 regression: multiple excerpts inserted into BOTH text and
    /// masked embed_text stay byte-identical in length and offsets.
    #[test]
    fn multiple_excerpts_byte_identical_text_and_embed() {
        let body =
            "> quote alpha one\n\nAnswer one.\n\n> quote beta two\n\nAnswer two.\n\n> tail quote\n";
        let masked = body
            .replace("quote alpha one", &" ".repeat("quote alpha one".len()))
            .replace("quote beta two", &" ".repeat("quote beta two".len()))
            .replace("tail quote", &" ".repeat("tail quote".len()));
        assert_eq!(masked.len(), body.len());
        let mut b = blk(body);
        b.embed_text = Some(masked);
        let mut blocks = vec![b];
        let stats = attach(&mut blocks, 10_000, &cfg());
        assert_eq!(stats.segments, 2);
        let t = &blocks[0].text;
        let e = blocks[0].embed_text.as_ref().unwrap();
        assert_eq!(t.len(), e.len(), "text/embed length stays aligned");
        for needle in [
            "» quote alpha one",
            "» quote beta two",
            "Answer one.",
            "Answer two.",
        ] {
            let tp = t.find(needle).unwrap();
            let ep = e.find(needle).unwrap();
            assert_eq!(tp, ep, "{needle} at identical offset in text and embed");
        }
        // deduped quote body remains masked in embed, not reintroduced
        assert!(!e.contains("> quote alpha"));
        assert!(!e.contains("> quote beta"));
    }

    /// #63 regression: chunk-level embedding input carries BOTH
    /// excerpts with their intended answers in order, with deduped
    /// quotes masked out.
    #[test]
    fn chunk_embed_input_multiple_inline_answers() {
        use ragnarok_core::{DocType, DocumentId, ParsedDocument};
        use std::collections::HashSet;

        let p1 = "Das Alpha-Szenario beschreibt den ersten Schritt des Plans im Detail und nennt alle Beteiligten. AlphaTailMark";
        let p2 = "Der Beta-Abschnitt enthält die Details zur Umsetzung der geplanten Schritte für das Team. BetaTailMark";
        let mut parent = ParsedDocument::new("p.eml", DocType::Email);
        parent
            .blocks
            .push(TextBlock::plain(format!("{p1}\n\n{p2}")));
        let skipped: HashSet<String> = crate::dedup::hashes(&parent.blocks).into_iter().collect();

        let mut reply = ParsedDocument::new("r.eml", DocType::Email);
        reply.blocks.push(TextBlock::plain(format!(
            "> {p1}\n\nJa, genau so.\n\n> {p2}\n\nStimmt, das ist korrekt.\n\n> Nachsatz\n"
        )));
        let dcfg = EmailDedupConfig {
            inline_context_max_chars: 40,
            ..EmailDedupConfig::default()
        };
        let plan = crate::dedup::apply(&mut reply.blocks, &skipped, &dcfg);
        assert!(plan.deduped >= 2, "both quotes dedup: {plan:?}");
        let stats = attach(&mut reply.blocks, plan.deduped_bytes, &dcfg);
        assert_eq!(stats.segments, 2);

        let chunks = crate::chunker::chunk_document(
            DocumentId::new(),
            &reply,
            crate::chunker::ChunkerConfig::default(),
        )
        .unwrap();
        let chunk = chunks
            .iter()
            .find(|c| c.text.contains("Ja, genau so"))
            .expect("answer chunk");
        let embed = chunk
            .embed_text
            .as_deref()
            .expect("deduped doc must carry embed_text");
        let e1 = embed.find("» Das Alpha-Szenario").expect("alpha excerpt");
        let a1 = embed.find("Ja, genau so.").expect("answer one");
        let e2 = embed.find("» Der Beta-Abschnitt").expect("beta excerpt");
        let a2 = embed.find("Stimmt, das ist korrekt.").expect("answer two");
        assert!(e1 < a1 && a1 < e2 && e2 < a2, "excerpt/answer order");
        assert!(!embed.contains("AlphaTailMark"), "deduped quote leaked");
        assert!(!embed.contains("BetaTailMark"), "deduped quote leaked");
    }
}
