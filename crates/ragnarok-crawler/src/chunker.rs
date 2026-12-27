//! Paragraph chunker: packs parsed `TextBlock`s into chunks of
//! `chunk_min_tokens..=chunk_max_tokens` with ~15% overlap, preserving page
//! and bounding-box offsets for the universal viewer.

use ragnarok_core::{BoundingBox, Chunk, DocumentId, ParsedDocument, Result, TextBlock};

#[derive(Debug, Clone, Copy)]
pub struct ChunkerConfig {
    pub min_tokens: usize,
    pub max_tokens: usize,
    /// Fractional overlap between consecutive chunks `[0, 1)`.
    pub overlap: f32,
}

impl Default for ChunkerConfig {
    fn default() -> Self {
        ChunkerConfig {
            min_tokens: 256,
            max_tokens: 512,
            overlap: 0.15,
        }
    }
}

/// Approximate token count — one whitespace-separated word ≈ one token.
pub fn token_count(text: &str) -> usize {
    text.split_whitespace().count()
}

/// Worst-case chars per token for the hard char-split: whitespace-free
/// runs (base64, minified markup, URLs) tokenize near 1:1, so a run of
/// `max_tokens * 8` chars stays within ~4096 real tokens for the default
/// 512-token chunks — bounded instead of 20k+.
const CHARS_PER_APPROX_TOKEN: usize = 8;

/// A block reference queued for packing.
struct Unit<'a> {
    block: &'a TextBlock,
}

/// Geometry + text of a chunk tail carried into the next chunk (overlap).
type Tail = (u32, Option<BoundingBox>, Option<(u32, u32)>, String, String);

/// Split a text at a token boundary, returning `(head, tail)` where head has
/// exactly `n` tokens (or all of them if fewer exist).
fn split_at_tokens(text: &str, n: usize) -> (String, String) {
    let mut end_byte = text.len();
    for (i, (idx, _)) in text
        .char_indices()
        .filter(|(_, c)| c.is_whitespace())
        .enumerate()
    {
        if i + 1 == n {
            end_byte = idx;
            break;
        }
    }
    let head = text[..end_byte].trim_end().to_string();
    let tail = text[end_byte..].trim_start().to_string();
    (head, tail)
}

/// Split off a segment bounded by `max_tokens` whitespace words AND
/// `max_chars` characters. Whitespace-splitting is preferred; when the
/// text is a whitespace-free run (base64, minified markup, one giant
/// URL), the "words" are huge and token_count can't see the real size —
/// then a hard char cut keeps the model-side token count bounded.
///
/// Returns `(head_end, tail_start)` byte offsets into `text` — the
/// caller slices `text` AND its masked `embed_text` at the SAME ranges.
/// Offsets are derived from the untrimmed source, so hard-splitting a
/// deduped block can never drift into the wrong masked bytes (R3 #61).
fn split_offsets(text: &str, max_tokens: usize, max_chars: usize) -> (usize, usize) {
    let mut cut = text.len();
    if max_tokens > 0 {
        let mut seen = 0usize;
        for (idx, c) in text.char_indices() {
            if c.is_whitespace() {
                seen += 1;
                if seen == max_tokens {
                    cut = idx;
                    break;
                }
            }
        }
    }
    let head_end = text[..cut].trim_end().len();
    if head_end > max_chars {
        // whitespace-free run (or one giant word): hard char cut from
        // the start of this range; both sides keep exact source offsets
        let mut end = text.len().min(max_chars);
        while end > 0 && !text.is_char_boundary(end) {
            end -= 1;
        }
        return (end, end);
    }
    let tail_start = cut + (text[cut..].len() - text[cut..].trim_start().len());
    (head_end, tail_start)
}

/// Chunk a parsed document. Blocks are packed greedily per page; oversized
/// blocks are hard-split at token boundaries (keeping their geometry).
/// The trailing `overlap` fraction of each chunk seeds the next one.
pub fn chunk_document(
    document_id: DocumentId,
    parsed: &ParsedDocument,
    cfg: ChunkerConfig,
) -> Result<Vec<Chunk>> {
    let units: Vec<Unit> = parsed
        .blocks
        .iter()
        .filter(|b| !b.text.trim().is_empty())
        .map(|b| Unit { block: b })
        .collect();
    if units.is_empty() {
        return Ok(Vec::new());
    }

    let overlap_tokens = (cfg.max_tokens as f32 * cfg.overlap) as usize;
    // character backstop for the whitespace-token heuristic — a block of
    // dense text (URLs, base64, markup) has far more real tokens than
    // whitespace words, so chunk text is additionally capped in chars
    let max_chars = cfg.max_tokens * CHARS_PER_APPROX_TOKEN;
    let mut chunks: Vec<Chunk> = Vec::new();
    let mut cur_text = String::new();
    // R3.3: embedding text accumulated in parallel — always mirrored,
    // masked where a block carries same-length `embed_text`. Blocks
    // WITHOUT `embed_text` contribute their plain segment so mixed
    // multi-block chunks never silently drop unmasked content (#61).
    let mut cur_embed = String::new();
    // Whether any bytes in the current chunk are dedup-masked. Only then
    // is `Chunk::embed_text` emitted; otherwise `None` means embed `text`.
    let mut cur_masked = false;
    let mut cur_tokens = 0usize;
    let mut cur_chars = 0usize;
    let mut cur_page = units[0].block.page;
    let mut cur_bbox: Option<BoundingBox> = None;
    let mut cur_lines: Option<(u32, u32)> = None;
    let mut last_tail: Option<Tail> = None;

    let flush = |chunks: &mut Vec<Chunk>,
                 cur_text: &mut String,
                 cur_embed: &mut String,
                 cur_masked: &mut bool,
                 cur_tokens: &mut usize,
                 cur_chars: &mut usize,
                 cur_page: &mut u32,
                 cur_bbox: &mut Option<BoundingBox>,
                 cur_lines: &mut Option<(u32, u32)>,
                 last_tail: &mut Option<Tail>,
                 idx: u32| {
        if cur_text.trim().is_empty() {
            return;
        }
        chunks.push(Chunk {
            id: ragnarok_core::chunk_id(document_id, idx),
            document_id,
            chunk_index: idx,
            page: *cur_page,
            bbox: *cur_bbox,
            line_range: *cur_lines,
            text: cur_text.clone(),
            token_count: *cur_tokens,
            embed_text: (*cur_masked).then(|| cur_embed.clone()),
        });
        // compute overlap carry: trailing `overlap_tokens` of this chunk
        if overlap_tokens > 0 {
            let (_, tail) = if *cur_tokens > overlap_tokens {
                split_at_tokens(cur_text, *cur_tokens - overlap_tokens)
            } else {
                (String::new(), cur_text.clone())
            };
            // embed-side overlap: trailing words of the parallel embed
            // text — sized independently since masked text has fewer
            // words; when nothing was masked it mirrors the display tail
            let et = token_count(cur_embed);
            let embed_tail = if et > overlap_tokens {
                split_at_tokens(cur_embed, et - overlap_tokens).1
            } else {
                cur_embed.clone()
            };
            if !tail.is_empty() {
                *last_tail = Some((*cur_page, *cur_bbox, *cur_lines, tail, embed_tail));
            }
        }
        cur_text.clear();
        cur_embed.clear();
        *cur_masked = false;
        *cur_tokens = 0;
        *cur_chars = 0;
        *cur_bbox = None;
        *cur_lines = None;
    };

    let mut idx = 0u32;
    for unit in &units {
        // hard-split oversized blocks — bounded by whitespace tokens AND
        // chars so whitespace-poor text can't slip one giant chunk through.
        // Segments are byte RANGES into the untrimmed block text so the
        // masked embed_text is sliced at identical offsets (R3.3/#61).
        let mut segments: Vec<(usize, usize)> = Vec::new();
        let text = &unit.block.text;
        if token_count(text) <= cfg.max_tokens && text.len() <= max_chars {
            segments.push((0, text.len()));
        } else {
            let mut pos = 0usize;
            while pos < text.len() {
                let rest = &text[pos..];
                // skip leading whitespace between split pieces — dropped
                // from display and embed alike, never desynchronizing
                // offsets
                let lead = rest.len() - rest.trim_start().len();
                pos += lead;
                if pos >= text.len() {
                    break;
                }
                let rest = &text[pos..];
                if token_count(rest) <= cfg.max_tokens && rest.len() <= max_chars {
                    break;
                }
                let (head_end, tail_start) = split_offsets(rest, cfg.max_tokens, max_chars);
                if head_end == 0 {
                    break;
                }
                segments.push((pos, pos + head_end));
                pos += tail_start;
            }
            let rest = &text[pos..];
            if !rest.trim().is_empty() {
                segments.push((pos, text.len()));
            }
        }

        for (seg_start, seg_end) in segments {
            let seg = &unit.block.text[seg_start..seg_end];
            let seg_tokens = token_count(seg);
            // flush when minimally satisfied and adding would overflow,
            // when the hard cap is hit, or when the page changes
            if (cur_tokens >= cfg.min_tokens && cur_tokens + seg_tokens > cfg.max_tokens)
                || cur_tokens >= cfg.max_tokens
                || cur_chars + seg.len() > max_chars
                || (!cur_text.is_empty() && unit.block.page != cur_page)
            {
                let prev_masked = cur_masked;
                flush(
                    &mut chunks,
                    &mut cur_text,
                    &mut cur_embed,
                    &mut cur_masked,
                    &mut cur_tokens,
                    &mut cur_chars,
                    &mut cur_page,
                    &mut cur_bbox,
                    &mut cur_lines,
                    &mut last_tail,
                    idx,
                );
                idx += 1;
                if let Some((page, bbox, lines, text, embed_tail)) = last_tail.take() {
                    // overlap is only carried WITHIN a page: a tail from the
                    // previous page would seed this chunk with the wrong
                    // page number and bounding box — chunks stay
                    // single-page so their geometry stays truthful
                    if page == unit.block.page {
                        cur_page = page;
                        cur_bbox = bbox;
                        cur_lines = lines;
                        cur_tokens = token_count(&text);
                        cur_text = text;
                        cur_embed = embed_tail;
                        cur_masked = prev_masked;
                    }
                }
            }
            if cur_text.is_empty() {
                cur_page = unit.block.page;
                cur_bbox = unit.block.bbox;
                cur_lines = unit.block.line_range;
            } else {
                cur_bbox = match (cur_bbox, unit.block.bbox) {
                    (Some(a), Some(b)) if a_intersects_page(cur_page, unit.block.page) => {
                        Some(a.union(&b))
                    }
                    (Some(a), _) => Some(a),
                    (_, b) => b,
                };
                cur_lines = merge_lines(cur_lines, unit.block.line_range);
                cur_text.push_str("\n\n");
                cur_embed.push_str("\n\n");
            }
            cur_text.push_str(seg);
            // masked embed piece at identical byte range (R3.3)
            match &unit.block.embed_text {
                Some(e) => {
                    debug_assert_eq!(
                        e.len(),
                        unit.block.text.len(),
                        "TextBlock::embed_text must be byte-length-aligned with text"
                    );
                    cur_masked = true;
                    cur_embed.push_str(&e[seg_start..seg_end]);
                }
                None => cur_embed.push_str(seg),
            }
            cur_tokens += seg_tokens;
            cur_chars = cur_text.len();
        }
    }
    flush(
        &mut chunks,
        &mut cur_text,
        &mut cur_embed,
        &mut cur_masked,
        &mut cur_tokens,
        &mut cur_chars,
        &mut cur_page,
        &mut cur_bbox,
        &mut cur_lines,
        &mut last_tail,
        idx,
    );
    Ok(chunks)
}

fn a_intersects_page(a: u32, b: u32) -> bool {
    a == b
}

fn merge_lines(a: Option<(u32, u32)>, b: Option<(u32, u32)>) -> Option<(u32, u32)> {
    match (a, b) {
        (Some((s, e)), Some((s2, e2))) => Some((s.min(s2), e.max(e2))),
        (Some(x), None) | (None, Some(x)) => Some(x),
        (None, None) => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ragnarok_core::{DocType, ParsedDocument, TextBlock};

    fn words(n: usize) -> String {
        (0..n)
            .map(|i| format!("w{i}"))
            .collect::<Vec<_>>()
            .join(" ")
    }

    fn parsed(blocks: Vec<(u32, String)>) -> ParsedDocument {
        let mut d = ParsedDocument::new("/doc.pdf", DocType::Pdf);
        for (page, text) in blocks {
            d.blocks.push(TextBlock {
                page,
                bbox: Some(BoundingBox::new(0.1, 0.1, 0.9, 0.2)),
                line_range: None,
                text,
                embed_text: None,
            });
        }
        d
    }

    #[test]
    fn small_doc_single_chunk() {
        let doc = parsed(vec![(0, words(50))]);
        let chunks = chunk_document(DocumentId::new(), &doc, ChunkerConfig::default()).unwrap();
        assert_eq!(chunks.len(), 1);
        assert_eq!(chunks[0].token_count, 50);
        assert_eq!(chunks[0].chunk_index, 0);
    }

    #[test]
    fn multiple_blocks_pack_and_overlap() {
        let cfg = ChunkerConfig {
            min_tokens: 10,
            max_tokens: 20,
            overlap: 0.25, // 5 tokens carry
        };
        let doc = parsed(vec![(0, words(20)), (0, words(20))]);
        let chunks = chunk_document(DocumentId::new(), &doc, cfg).unwrap();
        assert!(chunks.len() >= 2);
        // chunk 2 starts with the tail of chunk 1
        let c0_tail: Vec<&str> = chunks[0].text.split_whitespace().rev().take(5).collect();
        let c1_head: Vec<&str> = chunks[1].text.split_whitespace().take(5).collect();
        let mut c0_tail = c0_tail;
        c0_tail.reverse();
        assert_eq!(c0_tail, c1_head);
        // deterministic ids
        let chunks2 = chunk_document(chunks[0].document_id, &doc, cfg).unwrap();
        assert_eq!(chunks[0].id, chunks2[0].id);
    }

    #[test]
    fn page_break_splits_chunks() {
        let cfg = ChunkerConfig {
            min_tokens: 5,
            max_tokens: 100,
            overlap: 0.0,
        };
        let doc = parsed(vec![(0, words(30)), (1, words(30)), (1, words(20))]);
        let chunks = chunk_document(DocumentId::new(), &doc, cfg).unwrap();
        assert_eq!(chunks.len(), 2);
        assert_eq!(chunks[0].page, 0);
        assert_eq!(chunks[1].page, 1);
        // page 1 chunk unions both block bboxes
        assert_eq!(chunks[1].token_count, 50);
    }

    #[test]
    fn page_break_discards_overlap_geometry() {
        // with overlap > 0 the tail of the page-0 chunk must NOT seed the
        // page-1 chunk — the chunk's page/bbox must reflect its content
        let cfg = ChunkerConfig {
            min_tokens: 5,
            max_tokens: 100,
            overlap: 0.5,
        };
        let doc = parsed(vec![(0, words(30)), (1, words(30))]);
        let chunks = chunk_document(DocumentId::new(), &doc, cfg).unwrap();
        assert_eq!(chunks.len(), 2);
        assert_eq!(chunks[0].page, 0);
        assert_eq!(chunks[1].page, 1);
        assert_eq!(chunks[1].token_count, 30, "no page-0 tail leaked in");
        // same-page overlap still works
        let doc = parsed(vec![(0, words(60))]);
        let chunks = chunk_document(DocumentId::new(), &doc, cfg).unwrap();
        assert!(!chunks.is_empty());
        assert!(chunks.iter().all(|c| c.page == 0));
    }

    #[test]
    fn oversized_block_is_split() {
        let cfg = ChunkerConfig {
            min_tokens: 10,
            max_tokens: 20,
            overlap: 0.0,
        };
        let doc = parsed(vec![(0, words(45))]);
        let chunks = chunk_document(DocumentId::new(), &doc, cfg).unwrap();
        assert_eq!(chunks.len(), 3);
        assert!(chunks.iter().all(|c| c.token_count <= 20));
    }

    #[test]
    fn whitespace_free_blob_is_char_split() {
        // a base64/minified blob has ~1 "token" per whitespace count but
        // ~1 real token per char — the char backstop must bound every
        // chunk regardless of what token_count sees
        let cfg = ChunkerConfig {
            min_tokens: 10,
            max_tokens: 20,
            overlap: 0.0,
        };
        let blob = "x".repeat(2_000);
        let doc = parsed(vec![(0, blob)]);
        let chunks = chunk_document(DocumentId::new(), &doc, cfg).unwrap();
        assert!(chunks.len() > 1);
        let bound = 20 * CHARS_PER_APPROX_TOKEN + 2;
        assert!(
            chunks.iter().all(|c| c.text.len() <= bound),
            "chunk exceeds char bound"
        );
        let joined: usize = chunks.iter().map(|c| c.text.len()).sum();
        assert_eq!(joined, 2_000, "no content lost to the char split");
    }

    #[test]
    fn empty_document() {
        let doc = parsed(vec![]);
        assert!(
            chunk_document(DocumentId::new(), &doc, ChunkerConfig::default())
                .unwrap()
                .is_empty()
        );
    }

    #[test]
    fn split_at_tokens_boundary() {
        let (h, t) = split_at_tokens("a b c d e", 3);
        assert_eq!(h, "a b c");
        assert_eq!(t, "d e");
        let (h, t) = split_at_tokens("one", 10);
        assert_eq!(h, "one");
        assert_eq!(t, "");
    }

    /// Build a block whose masked embed text is byte-length-aligned
    /// with display text: every `quote...` token is blanked to spaces.
    fn masked_block(text: &str) -> TextBlock {
        let mut embed = String::with_capacity(text.len());
        for word in text.split_inclusive(char::is_whitespace) {
            let trimmed = word.trim_end_matches(char::is_whitespace);
            let ws = &word[trimmed.len()..];
            if trimmed.starts_with("quote") {
                embed.extend(std::iter::repeat_n(' ', trimmed.len()));
            } else {
                embed.push_str(trimmed);
            }
            embed.push_str(ws);
        }
        assert_eq!(embed.len(), text.len());
        let mut b = TextBlock::plain(text);
        b.embed_text = Some(embed);
        b
    }

    fn chunked_doc(blocks: Vec<TextBlock>, cfg: ChunkerConfig) -> Vec<Chunk> {
        let mut d = ParsedDocument::new("/mail.eml", DocType::Email);
        for b in blocks {
            d.blocks.push(b);
        }
        chunk_document(DocumentId::new(), &d, cfg).unwrap()
    }

    /// #61 regression: a chunk that starts with plain blocks and later
    /// includes a masked block must keep the earlier plain content in
    /// `embed_text` — not drop it (`alpha beta` vanished before).
    #[test]
    fn mixed_blocks_keep_unmasked_content_in_embed_text() {
        let cfg = ChunkerConfig {
            min_tokens: 10,
            max_tokens: 100,
            overlap: 0.0,
        };
        let b0 = TextBlock::plain("alpha beta");
        let mut b1 = TextBlock::plain("gamma delta");
        b1.embed_text = Some("      delta".into());
        let chunks = chunked_doc(vec![b0, b1], cfg);
        assert_eq!(chunks.len(), 1);
        let c = &chunks[0];
        assert_eq!(c.text, "alpha beta\n\ngamma delta");
        let e = c.embed_text.as_deref().expect("masked chunk");
        assert_eq!(e, "alpha beta\n\n      delta");
        assert_eq!(e.len(), c.text.len(), "aligned lengths");
        assert!(e.contains("alpha beta"), "earlier plain block dropped");
    }

    /// #61 regression: hard-splitting an oversized deduped block must
    /// slice display and masked embed text at identical source offsets
    /// (the old trimmed-offset math drifted after the first segment and
    /// leaked masked bytes back into the embedding input).
    #[test]
    fn hard_split_deduped_block_keeps_offsets_aligned() {
        let cfg = ChunkerConfig {
            min_tokens: 5,
            max_tokens: 10,
            overlap: 0.0,
        };
        let mut text = String::new();
        for i in 0..60 {
            if i % 3 == 0 {
                text.push_str(&format!("quote{i} "));
            } else {
                text.push_str(&format!("tok{i} "));
            }
        }
        let block = masked_block(&text);
        let expected_embed = block.embed_text.clone().unwrap();
        let chunks = chunked_doc(vec![block], cfg);
        assert!(chunks.len() > 2);
        let mut joined_embed = String::new();
        for c in &chunks {
            let e = c
                .embed_text
                .as_deref()
                .expect("masked chunks carry embed_text");
            assert_eq!(e.len(), c.text.len(), "chunk embed length == text length");
            assert!(
                !e.contains("quote"),
                "masked quote bytes leaked into embed input: {e:?}"
            );
            joined_embed.push_str(e);
            joined_embed.push('\n');
        }
        // every sender token survives in embedding input, none lost/duplicated
        let embed_tokens: Vec<&str> = joined_embed.split_whitespace().collect();
        for i in (0..60).filter(|i| i % 3 != 0) {
            let tok = format!("tok{i}");
            assert_eq!(
                embed_tokens.iter().filter(|t| **t == tok).count(),
                1,
                "{tok} missing/duplicated in embed input"
            );
            assert!(
                expected_embed.split_whitespace().any(|t| t == tok),
                "fixture sanity: {tok} was not masked"
            );
        }
    }

    /// #61 regression: whitespace-heavy oversized blocks split cleanly
    /// without panicking or losing/desyncing content.
    #[test]
    fn whitespace_heavy_split_preserves_alignment() {
        let cfg = ChunkerConfig {
            min_tokens: 5,
            max_tokens: 10,
            overlap: 0.0,
        };
        let mut text = String::new();
        for i in 0..30 {
            text.push_str(&format!("tok{i}"));
            // long whitespace runs force char/whitespace edge splits
            text.push_str(if i % 2 == 0 { "     \n  " } else { " " });
            if i % 5 == 0 {
                text.push_str(&format!("quote{i}"));
                text.push_str("      ");
            }
        }
        let block = masked_block(&text);
        let chunks = chunked_doc(vec![block], cfg);
        let mut joined_embed = String::new();
        let mut joined_text = String::new();
        for c in &chunks {
            let e = c
                .embed_text
                .as_deref()
                .expect("masked chunks carry embed_text");
            assert_eq!(e.len(), c.text.len(), "alignment after whitespace split");
            assert!(!e.contains("quote"), "masked content leaked: {e:?}");
            joined_embed.push_str(e);
            joined_embed.push('\n');
            joined_text.push_str(&c.text);
            joined_text.push('\n');
        }
        let embed_tokens: Vec<&str> = joined_embed.split_whitespace().collect();
        let text_tokens: Vec<&str> = joined_text.split_whitespace().collect();
        for i in 0..30 {
            let tok = format!("tok{i}");
            assert_eq!(
                embed_tokens.iter().filter(|t| **t == tok).count(),
                1,
                "{tok} in embed"
            );
            assert!(text_tokens.iter().any(|t| *t == tok), "{tok} in display");
        }
    }

    /// #61 regression: overlap propagation carries the masked tail (not
    /// raw display text) into the next chunk — no deduped quote bytes
    /// sneak back through the overlap window.
    #[test]
    fn overlap_propagation_keeps_masking() {
        let cfg = ChunkerConfig {
            min_tokens: 5,
            max_tokens: 10,
            overlap: 0.5,
        };
        let mut text = String::new();
        for i in 0..40 {
            if i % 2 == 0 {
                text.push_str(&format!("quote{i} "));
            } else {
                text.push_str(&format!("tok{i} "));
            }
        }
        let block = masked_block(&text);
        let chunks = chunked_doc(vec![block], cfg);
        assert!(chunks.len() >= 3);
        for (i, c) in chunks.iter().enumerate() {
            let e = c
                .embed_text
                .as_deref()
                .expect("masked chunks carry embed_text");
            assert!(
                !e.contains("quote"),
                "chunk {i} overlap leaked masked quote bytes: {e:?}"
            );
            assert!(
                c.text.contains("quote") || c.text.contains("tok"),
                "chunk {i} display text present"
            );
        }
        // each sender token appears in the embedding input of at least one chunk
        let all_embed: String = chunks
            .iter()
            .filter_map(|c| c.embed_text.as_deref())
            .collect::<Vec<_>>()
            .join("\n");
        for i in (0..40).filter(|i| i % 2 == 1) {
            assert!(all_embed.contains(&format!("tok{i}")), "tok{i} lost");
        }
    }

    /// #61 regression: long deduped email through the real dedup mask
    /// (including multibyte chars) — every new-content token reaches
    /// the embedding input and no deduped quote does.
    #[test]
    fn long_deduped_email_chunk_alignment() {
        use crate::dedup;
        use ragnarok_core::config::EmailDedupConfig;
        use std::collections::HashSet;

        let mut parent = ParsedDocument::new("/parent.eml", DocType::Email);
        parent.blocks.push(TextBlock::plain(
            "Die Lieferung wurde gestern bestätigt und kommt am Freitag.\n\n\
             Bitte prüfen Sie die Rechnung für März sorgfältig.",
        ));
        let skipped: HashSet<String> = dedup::hashes(&parent.blocks).into_iter().collect();

        let mut body = String::new();
        for i in 0..50 {
            body.push_str("> Die Lieferung wurde gestern bestätigt und kommt am Freitag.\n");
            body.push_str(&format!(
                "Neue Zeile neumark{i} mit Umlauten äöü und Inhalt.\n"
            ));
        }
        body.push_str("> Bitte prüfen Sie die Rechnung für März sorgfältig.\n");
        let mut reply = ParsedDocument::new("/reply.eml", DocType::Email);
        reply.blocks.push(TextBlock::plain(&body));
        let cfg = EmailDedupConfig::default();
        let plan = dedup::apply(&mut reply.blocks, &skipped, &cfg);
        assert!(plan.deduped >= 2);
        let chunks = chunk_document(
            DocumentId::new(),
            &reply,
            ChunkerConfig {
                min_tokens: 20,
                max_tokens: 60,
                overlap: 0.15,
            },
        )
        .unwrap();
        assert!(chunks.len() > 1);
        let mut all_embed = String::new();
        for (i, c) in chunks.iter().enumerate() {
            let e = c
                .embed_text
                .as_deref()
                .expect("deduped email chunks carry embed_text");
            assert!(
                !e.contains("Lieferung wurde gestern"),
                "chunk {i} leaked deduped quote into embed: {e:?}"
            );
            assert!(
                !e.contains("Rechnung für März"),
                "chunk {i} leaked deduped quote into embed: {e:?}"
            );
            all_embed.push_str(e);
            all_embed.push('\n');
        }
        let embed_tokens: Vec<&str> = all_embed.split_whitespace().collect();
        for i in 0..50 {
            let marker = format!("neumark{i}");
            assert!(
                embed_tokens.iter().any(|t| *t == marker),
                "new-content line {i} missing from embedding input"
            );
        }
    }
}
