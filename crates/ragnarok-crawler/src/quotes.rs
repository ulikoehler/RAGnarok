//! Email quote segmentation + paragraph normalization (R3.2).
//!
//! Splits a plain-text email body into typed [`Segment`]s — the
//! sender's new text, quoted regions at `>`-depth, Outlook-style
//! unprefixed quote regions introduced by attribution/header blocks,
//! signatures and list footers — then reconstructs logical paragraphs
//! and produces the canonical normalized form + stable hash that R3.3's
//! dedup registry consumes.
//!
//! # The safety invariant
//!
//! Dedup may only ever skip **exact** duplicates. Every ambiguity in
//! this module resolves toward *new* content, never toward dropping
//! unique content: an unrecognized quote marker yields `New`, a
//! borderline signature yields `Quoted`/`New` (still embedded), and
//! normalization is deliberately conservative (whitespace + unicode
//! canonicalization only — no stemming, no fuzzy matching). A false
//! negative costs storage; a false positive costs user content. The
//! asymmetry is intentional — do not "improve" a classifier by
//! guessing.
//!
//! # Known limitations (documented, measured by the corpus suite)
//!
//! - Inline replies with *no* quote markers at all (bare interleaved
//!   text) are indistinguishable from new content — treated as `New`.
//!   Safe direction; quantified in `ragnarok-corpusgen` tests.
//! - HTML-only mails segment the post-`html_to_text` output; blockquote
//!   structure is already flattened (R3.2.6 spike territory).
//! - `|` and `}` are quote-marker characters per the design doc's
//!   charset — a line starting with a markdown table pipe or a lone
//!   brace will classify as quoted. Accepted, documented.
//!
//! Pure module: no IO, no store dependencies.

use sha2::{Digest, Sha256};
use unicode_normalization::UnicodeNormalization;

/// Dedup hash-scheme version. R3.3 stores this alongside registry
/// entries; bumping it invalidates the registry (reindex required).
pub const DEDUP_SCHEME: &str = "dedup_v1";

/// Segment kinds emitted by [`segment_body`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SegmentKind {
    /// Sender's own words.
    New,
    /// Attribution line or original-message header block that opens a
    /// quoted region.
    QuoteHeader,
    /// Quoted content. `depth` = `>`-prefix count for prefix-style
    /// regions; nesting level for bare (Outlook/forward) regions.
    Quoted { depth: u8 },
    /// `----- Forwarded message -----` style marker line.
    ForwardHeader,
    /// Everything after an RFC-3676 `-- ` delimiter.
    Signature,
    /// Trailing mailing-list boilerplate.
    ListFooter,
}

/// A contiguous typed span of the body. `text` preserves the raw lines
/// (quote prefixes intact) joined with `\n`; `line_range` is
/// `(start, end)` inclusive line indices into the input.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Segment {
    pub kind: SegmentKind,
    pub text: String,
    pub line_range: (u32, u32),
}

/// Logical paragraph reconstructed inside a segment: wrapped lines
/// joined, prefixes stripped, canonical form + content hash ready.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Paragraph {
    /// `true` for sender's own text (always embedded by R3.3);
    /// `false` for quoted content (registry-checked).
    pub is_new: bool,
    /// Quote depth for quoted paragraphs (0 for new).
    pub depth: u8,
    /// Prefix-stripped, wrap-reassembled raw text.
    pub raw: String,
    /// [`normalize_para`] of `raw` — the dedup hash input.
    pub normalized: String,
    /// `dedup_v1` hex sha-256 of `normalized` — see [`para_hash`].
    pub hash: String,
    /// `(start, end)` inclusive line indices into the SEGMENTED text
    /// the paragraphs were built from (i.e. the email block's `text`).
    /// R3.3 uses this to mask deduplicated paragraphs out of the
    /// embedding input while keeping them in stored chunk text.
    pub line_range: (u32, u32),
}

// ------------------------------------------------------------------
// line classification
// ------------------------------------------------------------------

/// Quote-marker charset (design doc §R3.2): `>`, `»`, `│`, `|`, `}`.
/// Each marker may be followed by one space/tab; markers repeat for
/// depth. Leading whitespace before the first marker is allowed.
pub(crate) fn strip_prefix(line: &str) -> (u8, &str) {
    let b = line.as_bytes();
    let mut i = 0;
    while i < b.len() && (b[i] == b' ' || b[i] == b'\t') {
        i += 1;
    }
    let mut depth = 0u8;
    loop {
        let rest = &line[i..];
        let Some(c) = rest.chars().next() else { break };
        if !matches!(c, '>' | '»' | '│' | '|' | '}') {
            break;
        }
        depth = depth.saturating_add(1);
        i += c.len_utf8();
        let r = &line[i..];
        if r.starts_with(' ') || r.starts_with('\t') {
            i += 1;
        }
    }
    (depth, &line[i..])
}

/// `wrote:`-family attribution: anchored line-start word + bounded
/// length + terminal verb. The start anchor is what keeps prose like
/// "this is what she wrote:" from firing — it must begin `On`/`Am`/…
fn is_attribution(t: &str) -> bool {
    let tl = t.to_lowercase();
    let head = tl.split_whitespace().next().unwrap_or("");
    if !matches!(
        head,
        "on" | "am" | "le" | "el" | "il" | "op" | "em" | "den" | "af" | "om" | "es" | "it" | "pt"
    ) {
        return false;
    }
    // German Outlook attribution: "Am <date> schrieb <Name>:" — the
    // verb sits mid-line and the NAME closes it, so the terminal-verb
    // check below can't see it. Require the `schrieb` keyword, a
    // non-empty name after it, and the closing colon.
    if head == "am" && tl.contains(" schrieb ") && t.ends_with(':') {
        // the pre-verb span carries the date — requiring a digit keeps
        // prose like "am besten schrieb sie:" from firing
        let before = tl.split(" schrieb ").next().unwrap_or("");
        let after = tl.rsplit(" schrieb ").next().unwrap_or("");
        return before.chars().any(|c| c.is_ascii_digit())
            && after.trim_end_matches(':').len() >= 2
            && t.len() <= 200;
    }
    const TAILS: &[&str] = &[
        "wrote:",
        "schrieb:",
        "a écrit:",
        "a ecrit:",
        "escribió:",
        "escribio:",
        "scrisse:",
        "schreef:",
        "escreveu:",
    ];
    let Some(tail) = TAILS.iter().find(|s| tl.ends_with(**s)) else {
        return false;
    };
    // middle must be 5..=120 chars — long enough to be a real
    // attribution, short enough to not be a paragraph ending in "wrote:"
    let mid = tl.len() - head.len() - tail.len();
    (5..=120).contains(&mid) && t.len() <= 200
}

/// Literal original-message separators: `-----Original Message-----`,
/// `----- Ursprüngliche Nachricht -----`, forward variants. Requires
/// phrase + dash decoration (or attribution shape) so prose mentioning
/// "the original message" doesn't fire.
fn is_separator(t: &str) -> bool {
    let tl = t.to_lowercase();
    const PHRASES: &[&str] = &[
        "original message",
        "ursprüngliche nachricht",
        "weitergeleitete nachricht",
        "message original",
        "mensaje original",
        "oorspronkelijke bericht",
    ];
    if !PHRASES.iter().any(|p| tl.contains(p)) {
        return false;
    }
    tl.contains("---") || is_attribution(t)
}

fn is_forward_marker(t: &str) -> bool {
    let tl = t.to_lowercase();
    (tl.contains("forwarded message")
        || tl.contains("weitergeleitete nachricht")
        || tl.starts_with("begin forwarded"))
        && (tl.contains("---") || tl.contains("___") || tl.starts_with("begin"))
}

/// Outlook-style `Key:` header lines inside a body. Returns the header
/// family: 1 = From-ish, 2 = Sent-ish, 3 = other header-ish.
fn header_kv_kind(rest: &str) -> Option<u8> {
    let t = rest.trim_start().to_lowercase();
    if t.starts_with("from:") || t.starts_with("von:") || t.starts_with("de:") {
        return Some(1);
    }
    if t.starts_with("sent:")
        || t.starts_with("gesendet:")
        || t.starts_with("enviado:")
        || t.starts_with("envoyé:")
    {
        return Some(2);
    }
    if t.starts_with("to:")
        || t.starts_with("an:")
        || t.starts_with("cc:")
        || t.starts_with("subject:")
        || t.starts_with("betreff:")
        || t.starts_with("date:")
        || t.starts_with("datum:")
        || t.starts_with("reply-to:")
    {
        return Some(3);
    }
    None
}

/// An Outlook original-message header block needs ≥2 consecutive
/// header-ish lines anchored by From-ish + Sent-ish (in either order is
/// NOT accepted — From then Sent is the observed shape; Von/Gesendet
/// likewise).
fn is_outlook_block(lines: &[LineInfo], i: usize) -> bool {
    let Some(a) = lines.get(i) else { return false };
    let Some(b) = lines.get(i + 1) else {
        return false;
    };
    if a.depth != 0 || b.depth != 0 {
        return false;
    }
    let ka = header_kv_kind(a.rest);
    let kb = header_kv_kind(b.rest);
    matches!(
        (ka, kb),
        (Some(1), Some(2)) | (Some(1), Some(3)) | (Some(3), Some(2))
    ) && ka.is_some()
        && kb.is_some()
        && header_block_len(lines, i) >= 2
}

fn header_block_len(lines: &[LineInfo], i: usize) -> usize {
    let mut n = 0;
    for l in lines.iter().skip(i) {
        if l.depth != 0 || l.rest.trim().is_empty() || header_kv_kind(l.rest).is_none() {
            break;
        }
        n += 1;
        if n >= 10 {
            break;
        }
    }
    n
}

/// RFC-3676 signature delimiter: a line that is exactly `--` modulo
/// surrounding whitespace. Only honored at depth 0 in `Normal` mode —
/// a `> -- ` line is quoted content, not a delimiter.
fn is_signature_delim(line: &str) -> bool {
    line.trim() == "--"
}

/// List-footer: a run of ≥5 underscores followed within a few lines by
/// unsubscribe/mailman boilerplate. Conservative — bare dash art does
/// NOT qualify.
fn is_list_footer(lines: &[LineInfo], i: usize) -> bool {
    let l = &lines[i];
    if l.depth != 0 {
        return false;
    }
    let t = l.raw.trim();
    if t.len() < 5 || !t.chars().all(|c| c == '_') {
        return false;
    }
    const NEEDLES: &[&str] = &[
        "unsubscribe",
        "abmelden",
        "mailman",
        "list-unsubscribe",
        "list id",
        "distribution list",
    ];
    lines
        .iter()
        .skip(i + 1)
        .take(8)
        .any(|n| NEEDLES.iter().any(|nd| n.raw.to_lowercase().contains(nd)))
}

// ------------------------------------------------------------------
// segmentation
// ------------------------------------------------------------------

struct LineInfo<'a> {
    raw: &'a str,
    depth: u8,
    /// Content after all leading quote markers.
    rest: &'a str,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Mode {
    Normal,
    /// Prefix-style quoted region; `entry` = depth of first quoted line.
    Prefix {
        entry: u8,
    },
    /// Bare quoted region (Outlook/forward); nesting level.
    Bare {
        depth: u8,
    },
}

/// Segment a plain-text email body. See module docs for the safety
/// invariant and known limitations.
pub fn segment_body(text: &str) -> Vec<Segment> {
    let raw_lines: Vec<&str> = text.lines().collect();
    let infos: Vec<LineInfo> = raw_lines
        .iter()
        .map(|l| {
            let (d, rest) = strip_prefix(l);
            LineInfo {
                raw: l,
                depth: d,
                rest,
            }
        })
        .collect();

    // ranges: (kind, start_line, end_line) — end extended over trailing
    // blank gap lines so segments partition the input contiguously.
    let mut ranges: Vec<(SegmentKind, usize, usize)> = Vec::new();
    let mut mode = Mode::Normal;
    let mut open: Option<(SegmentKind, usize)> = None; // kind, start
    let mut i = 0usize;

    // close the open segment at content line `at`: trailing blanks
    // [prev_content+1 .. at) fold into it.
    macro_rules! close_at {
        ($at:expr) => {
            if let Some((k, s)) = open.take() {
                ranges.push((k, s, $at - 1));
            }
        };
    }
    // open a new segment at content line `i`; leading blanks of the
    // whole body fold into the very first segment.
    macro_rules! open_at {
        ($kind:expr, $i:expr) => {{
            let start = if ranges.is_empty() && open.is_none() {
                0
            } else {
                $i
            };
            open = Some(($kind, start));
        }};
    }
    // continue-or-start for content runs of the same kind+depth.
    macro_rules! push_or_open {
        ($kind:expr, $i:expr) => {{
            let continues = matches!(&open, Some((k, _)) if *k == $kind);
            if !continues {
                close_at!($i);
                open_at!($kind, $i);
            }
        }};
    }

    while i < infos.len() {
        let li = &infos[i];
        let t = li.raw.trim();
        let d0 = li.depth == 0;

        // Terminal kinds only fire unprefixed in Normal mode — inside
        // any quoted region a `-- `/`___` line is quoted content.
        if mode == Mode::Normal && d0 && t.is_empty() {
            // fully-blank gap line: skip (folds into surrounding segment)
            i += 1;
            continue;
        }
        if mode == Mode::Normal && d0 && is_signature_delim(li.raw) {
            close_at!(i);
            ranges.push((SegmentKind::Signature, i, infos.len() - 1));
            break;
        }
        if mode == Mode::Normal && is_list_footer(&infos, i) {
            close_at!(i);
            ranges.push((SegmentKind::ListFooter, i, infos.len() - 1));
            break;
        }

        // --- boundary signals -------------------------------------------------
        let attr_kind = if d0 {
            if is_forward_marker(t) {
                Some(SegmentKind::ForwardHeader)
            } else if is_attribution(t) || is_separator(t) || is_outlook_block(&infos, i) {
                Some(SegmentKind::QuoteHeader)
            } else {
                None
            }
        } else {
            None
        };

        match mode {
            Mode::Normal => {
                if li.depth > 0 {
                    // any prefixed line opens a prefix-quoted region —
                    // including `>`-only quoted blanks
                    let k = SegmentKind::Quoted { depth: li.depth };
                    push_or_open!(k, i);
                    mode = Mode::Prefix { entry: li.depth };
                } else if let Some(hk) = attr_kind {
                    // header line(s): a lone attribution/separator is one
                    // line; an outlook block consumes its header run.
                    let (kind, next) =
                        if hk == SegmentKind::QuoteHeader && is_outlook_block(&infos, i) {
                            (SegmentKind::QuoteHeader, i + header_block_len(&infos, i))
                        } else {
                            (hk, i + 1)
                        };
                    close_at!(i);
                    ranges.push((kind, i, next - 1));
                    // lookahead decides prefix vs bare region
                    mode = lookahead_mode(&infos, next);
                } else {
                    push_or_open!(SegmentKind::New, i);
                }
            }
            Mode::Prefix { .. } => {
                if li.depth > 0 {
                    let k = SegmentKind::Quoted { depth: li.depth };
                    push_or_open!(k, i);
                } else if d0 && !t.is_empty() {
                    if let Some(hk) = attr_kind {
                        close_at!(i);
                        ranges.push((hk, i, i));
                        mode = lookahead_mode(&infos, i + 1);
                    } else {
                        // depth-0 content after quotes = sender writing
                        // again (inline reply / bottom post)
                        mode = Mode::Normal;
                        push_or_open!(SegmentKind::New, i);
                    }
                } else {
                    // d==0 blank gap inside prefix region: hold — the
                    // next content line decides whether it was inside
                    // the quote (blank folds into current segment via
                    // close_at) or the exit gap.
                    i += 1;
                    continue;
                }
            }
            Mode::Bare { depth } => {
                if let Some(hk) = attr_kind {
                    close_at!(i);
                    ranges.push((hk, i, i));
                    mode = Mode::Bare { depth: depth + 1 };
                } else {
                    let k = SegmentKind::Quoted { depth };
                    push_or_open!(k, i);
                }
            }
        }
        i += 1;
    }
    close_at!(infos.len());

    // Coverage repair: directly-pushed ranges (headers, signature,
    // footer) don't absorb the blank gap lines that follow them, and
    // leading blanks precede the first range. Every uncovered line is
    // necessarily blank (all content lines were classified), so fold
    // gaps into the preceding segment — segments must partition the
    // input for the no-loss invariant.
    let mut fixed: Vec<(SegmentKind, usize, usize)> = Vec::with_capacity(ranges.len());
    for (k, s, e) in ranges {
        if let Some(last) = fixed.last_mut() {
            if s > last.2 + 1 {
                last.2 = s - 1;
            }
        } else if s > 0 {
            // leading blanks before the first segment
            fixed.push((k, 0, e));
            continue;
        }
        fixed.push((k, s, e));
    }
    if let Some(last) = fixed.last_mut() {
        if last.2 + 1 < infos.len() {
            last.2 = infos.len() - 1;
        }
    }
    let ranges = fixed;

    // materialize segments; skip empty ranges defensively
    ranges
        .into_iter()
        .filter(|(_, s, e)| s <= e && *e < infos.len())
        .map(|(kind, s, e)| Segment {
            kind,
            text: raw_lines[s..=e].join("\n"),
            line_range: (s as u32, e as u32),
        })
        .collect()
}

/// After a QuoteHeader/ForwardHeader, decide the region style by the
/// first non-blank line: prefixed → `Prefix`, otherwise `Bare`.
fn lookahead_mode(infos: &[LineInfo], from: usize) -> Mode {
    for l in infos.iter().skip(from).take(8) {
        if l.rest.trim().is_empty() && l.depth == 0 {
            continue;
        }
        if l.depth > 0 {
            return Mode::Prefix { entry: l.depth };
        }
        return Mode::Bare { depth: 1 };
    }
    Mode::Bare { depth: 1 }
}

// ------------------------------------------------------------------
// paragraphs + normalization + hashing
// ------------------------------------------------------------------

/// Reconstruct logical paragraphs from segments. `New` yields
/// always-embedded paragraphs; `Quoted`, `Signature` and `ListFooter`
/// yield registry-checked paragraphs (`is_new = false`) — boilerplate
/// dedups naturally and the R3.3 orphan rule still embeds anything
/// unseen, so even a false signature delimiter can't lose content.
/// Only `QuoteHeader`/`ForwardHeader` marker lines produce nothing.
pub fn paragraphs(segments: &[Segment]) -> Vec<Paragraph> {
    let mut out = Vec::new();
    for seg in segments {
        let (is_new, depth, skip_delim) = match seg.kind {
            SegmentKind::New => (true, 0, false),
            SegmentKind::Quoted { depth } => (false, depth, false),
            SegmentKind::Signature | SegmentKind::ListFooter => (false, 0, true),
            _ => continue,
        };
        // (first_pushed_line, last_pushed_line) within seg.text —
        // absolute line = seg.line_range.0 + local index (R3.3 masking)
        let base = seg.line_range.0 as usize;
        let mut span: Option<(usize, usize)> = None;
        let mut lines: Vec<String> = Vec::new();
        let flush = |lines: &mut Vec<String>,
                     span: &mut Option<(usize, usize)>,
                     out: &mut Vec<Paragraph>| {
            if lines.is_empty() {
                return;
            }
            let raw = lines.join(" ");
            lines.clear();
            let normalized = normalize_para(&raw);
            let Some((s, e)) = span.take() else { return };
            if normalized.is_empty() {
                return;
            }
            out.push(Paragraph {
                is_new,
                depth,
                hash: para_hash(&normalized),
                raw,
                normalized,
                line_range: ((s + base) as u32, (e + base) as u32),
            });
        };
        for (j, line) in seg.text.lines().enumerate() {
            // delimiter/marker lines are markers, not content
            if skip_delim
                && (line.trim() == "--"
                    || (line.trim().len() >= 5 && line.trim().chars().all(|c| c == '_')))
            {
                continue;
            }
            // strip ALL leading quote markers regardless of recorded
            // depth — normalization is depth-independent by design
            let (_, rest) = strip_prefix(line);
            if rest.trim().is_empty() {
                flush(&mut lines, &mut span, &mut out);
            } else {
                if lines.is_empty() {
                    span = Some((j, j));
                } else if let Some((_, e)) = span.as_mut() {
                    *e = j;
                }
                lines.push(rest.trim().to_string());
            }
        }
        flush(&mut lines, &mut span, &mut out);
    }
    out
}

/// Canonical form for dedup hashing. Deliberately conservative:
/// NFKC compatibility normalization (fullwidth→ASCII, NBSP→space),
/// zero-width/BOM stripping, whitespace collapse. No case folding, no
/// punctuation stripping, no stemming — a one-word difference MUST
/// hash differently.
pub fn normalize_para(raw: &str) -> String {
    let nfc: String = raw.nfkc().collect();
    let cleaned: String = nfc
        .chars()
        .filter(|c| !matches!(c, '\u{200B}'..='\u{200D}' | '\u{FEFF}'))
        .collect();
    cleaned.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Stable dedup key: hex sha-256 of the normalized paragraph under
/// [`DEDUP_SCHEME`].
pub fn para_hash(normalized: &str) -> String {
    hex::encode(Sha256::digest(normalized.as_bytes()))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn kinds(segs: &[Segment]) -> Vec<SegmentKind> {
        segs.iter().map(|s| s.kind.clone()).collect()
    }

    #[test]
    fn simple_new_text() {
        let segs = segment_body("Hello team,\n\nThe deploy is done.\n\n-- \nSig");
        assert_eq!(
            kinds(&segs),
            vec![SegmentKind::New, SegmentKind::Signature,]
        );
        let ps = paragraphs(&segs);
        assert_eq!(ps.len(), 3);
        assert!(ps[0].is_new && ps[1].is_new);
        // signature content is registry-checked, not always-embedded
        assert!(!ps[2].is_new && ps[2].raw == "Sig");
    }

    #[test]
    fn gt_quote_depth_and_unwrap() {
        let body =
            "Sounds good.\n\n> First quoted line\n> continues here\n>\n> Second para\n\nThanks!";
        let segs = segment_body(body);
        let ps = paragraphs(&segs);
        assert_eq!(ps.len(), 4);
        assert!(ps[0].is_new);
        assert!(!ps[1].is_new && ps[1].depth == 1);
        assert_eq!(ps[1].raw, "First quoted line continues here");
        assert!(!ps[2].is_new && ps[2].raw == "Second para");
        assert!(ps[3].is_new && ps[3].raw == "Thanks!");
    }

    #[test]
    fn nested_depth_three() {
        let body = "> outer\n>> middle\n>>> inner\n>> back\n> outer2";
        let segs = segment_body(body);
        let depths: Vec<u8> = segs
            .iter()
            .filter_map(|s| match s.kind {
                SegmentKind::Quoted { depth } => Some(depth),
                _ => None,
            })
            .collect();
        assert_eq!(depths, vec![1, 2, 3, 2, 1]);
    }

    #[test]
    fn inline_interleave() {
        let body = "> quoted one\n\nMy answer here.\n\n> quoted two";
        let segs = segment_body(body);
        let ps = paragraphs(&segs);
        assert_eq!(ps.len(), 3);
        assert!(!ps[0].is_new);
        assert!(ps[1].is_new);
        assert!(!ps[2].is_new);
    }

    #[test]
    fn outlook_en_and_de() {
        let en = "On Mon, Jan 1, 2024 at 10:00 AM Alice <a@x> wrote:\n\nquoted text without markers\nmore quoted\n";
        let segs = segment_body(en);
        assert!(segs.iter().any(|s| s.kind == SegmentKind::QuoteHeader));
        assert!(segs
            .iter()
            .any(|s| matches!(s.kind, SegmentKind::Quoted { .. })));
        // German Outlook header-block style
        let de = "Danke!\n\nVon: Alice <a@x>\nGesendet: Montag, 1. Januar 2024 10:00\nAn: Bob <b@x>\nBetreff: Test\n\nalter text\nnoch alter text";
        let segs = segment_body(de);
        assert!(segs.iter().any(|s| s.kind == SegmentKind::QuoteHeader));
        let ps = paragraphs(&segs);
        assert!(ps.iter().any(|p| !p.is_new && p.raw.contains("alter text")));
    }

    #[test]
    fn outlook_de_attribution_line() {
        // German Outlook attribution closes with the NAME, not the
        // verb: "Am <date> schrieb <Name>:" — R3.6 audit found this
        // variant never fired, leaving whole quote regions as New.
        let body = "Hallo zusammen,\n\nViele Grüße Simon\n\n\
                    Am 05.01.2024 um 21:36 schrieb Simon Weber:\n\n\
                    Hello Greta,\nquoted body without markers\n\n\
                    Best, Rosa";
        let segs = segment_body(body);
        assert!(segs.iter().any(|s| s.kind == SegmentKind::QuoteHeader));
        let ps = paragraphs(&segs);
        // attribution must NOT become a paragraph; quoted content must
        assert!(!ps.iter().any(|p| p.raw.contains("schrieb Simon Weber")));
        assert!(ps
            .iter()
            .any(|p| !p.is_new && p.raw.contains("quoted body without markers")));
        // prose lookalikes must not fire: no date digit / no name+colon
        assert!(!is_attribution("am besten schrieb sie: das ist ein Test"));
        assert!(!is_attribution("Am Montag schrieb er einen Brief"));
    }

    #[test]
    fn forward_marker() {
        let body = "FYI\n\n---------- Forwarded message ---------\nFrom: a@x\nSubject: fwd\n\nforwarded body";
        let segs = segment_body(body);
        assert!(segs.iter().any(|s| s.kind == SegmentKind::ForwardHeader));
        assert!(segs
            .iter()
            .any(|s| matches!(s.kind, SegmentKind::Quoted { .. })));
    }

    #[test]
    fn signature_boundary() {
        let body = "real content\n\n-- \nJohn Doe\nCEO";
        let segs = segment_body(body);
        assert_eq!(kinds(&segs).last(), Some(&SegmentKind::Signature));
    }

    #[test]
    fn prose_wrote_does_not_fire() {
        // ends with the verb but lacks the On/Am/… line-start anchor;
        // overlong middle also must not fire
        for body in [
            "She wrote:",
            "And then she wrote:",
            &format!("On {} wrote:", "x".repeat(130)),
        ] {
            let segs = segment_body(body);
            assert!(
                segs.iter().all(|s| s.kind == SegmentKind::New),
                "false attribution on {body:?}"
            );
        }
    }

    #[test]
    fn pathological_inputs() {
        // 1MB single line
        let big = "x".repeat(1 << 20);
        let _ = segment_body(&big);
        // 10k alternating blanks
        let blanks = "a\n\n".repeat(10_000);
        let _ = segment_body(&blanks);
        // all-quote body
        let allq = "> ".to_string() + &"> quoted\n".repeat(5_000);
        let _ = segment_body(&allq);
        // depth 20 nesting saturates at u8::MAX without panic
        let deep = (0..300)
            .map(|d| format!("{}deep", ">".repeat(d)))
            .collect::<Vec<_>>()
            .join("\n");
        let segs = segment_body(&deep);
        assert!(!segs.is_empty());
    }

    /// Acceptance-criterion exactness check: 10 paragraph pairs that
    /// ARE the same content under different renderings (wrap point,
    /// quote depth, marker spacing, unicode width, invisible chars,
    /// whitespace runs) must hash equal; 10 pairs that differ by even
    /// one word/punctuation/case must hash different. Exercised through
    /// the full segment→paragraph→hash path — a plain body and a
    /// `>`-quoted rewrap of the same text are the canonical dedup case.
    #[test]
    fn normalization_exactness_10x10() {
        fn one_para_hash(body: &str) -> String {
            let ps = paragraphs(&segment_body(body));
            assert_eq!(ps.len(), 1, "fixture must yield one paragraph: {body:?}");
            ps[0].hash.clone()
        }
        // (label, rendering A, rendering B, expect_equal)
        let pairs: &[(&str, &str, &str, bool)] = &[
            // ---- SHOULD dedup (10) ----
            (
                "rewrap 40 vs 72 cols",
                "The quick brown fox jumps over the lazy dog and keeps running",
                "> The quick brown fox jumps over the\n> lazy dog and keeps running",
                true,
            ),
            (
                "depth 1 vs depth 3 nesting",
                "> nested quote content here",
                ">>> nested quote content here",
                true,
            ),
            (
                "marker spacing tight vs spaced",
                ">tight marker",
                ">   tight marker",
                true,
            ),
            (
                "nbsp vs space",
                "Price is 10\u{00A0}EUR today",
                "> Price is 10 EUR today",
                true,
            ),
            (
                "zero-width + BOM stripped",
                "Hel\u{200B}lo \u{FEFF}world",
                "> Hello world",
                true,
            ),
            (
                "whitespace runs collapse",
                "many   spaces\t\tand\ttabs   here",
                "> many spaces and tabs here",
                true,
            ),
            (
                "fullwidth latin unifies",
                "Ｈｅｌｌｏ　ｗｏｒｌｄ",
                "> Hello world",
                true,
            ),
            (
                "crlf vs lf",
                "first line\r\nsecond line here",
                "> first line\n> second line here",
                true,
            ),
            (
                "trailing/leading ws",
                "   padded paragraph text   ",
                "> padded paragraph text",
                true,
            ),
            (
                "outlook bare quote == gt quote",
                "On Mon, Jan 1, 2024 Alice <a@x> wrote:\n\noriginal message body text",
                "> original message body text",
                true,
            ),
            // ---- SHOULD NOT dedup (10) ----
            (
                "one word differs",
                "The deploy finished at noon",
                "> The deploy finished at midnight",
                false,
            ),
            (
                "punctuation differs",
                "price is 10.00 EUR",
                "> price is 10,00 EUR",
                false,
            ),
            (
                "case differs (no casefold)",
                "Hello World",
                "> hello world",
                false,
            ),
            (
                "extra sentence",
                "The deploy finished at noon",
                "> The deploy finished at noon. All tests pass.",
                false,
            ),
            (
                "word order differs",
                "invoice INV-2024-0035 bounced",
                "> invoice bounced INV-2024-0035",
                false,
            ),
            (
                "number differs",
                "agenda for Thursday 14:00",
                "> agenda for Thursday 15:00",
                false,
            ),
            (
                "cyrillic lookalike stays distinct",
                "Hello world",
                "> Нello world", // Cyrillic Н (U+041D), not Latin H
                false,
            ),
            (
                "hyphen vs space",
                "well-known issue",
                "> well known issue",
                false,
            ),
            (
                "paren content differs",
                "call me (urgent)",
                "> call me (not urgent)",
                false,
            ),
            (
                "entity/name differs",
                "Best regards, Carol",
                "> Best regards, Carl",
                false,
            ),
        ];
        let mut eq = 0;
        let mut ne = 0;
        for (label, a, b, expect_eq) in pairs {
            let ha = one_para_hash(a);
            let hb = one_para_hash(b);
            assert_eq!(
                ha == hb,
                *expect_eq,
                "{label}: hashes {} unexpectedly",
                if *expect_eq { "differ" } else { "match" }
            );
            if *expect_eq {
                eq += 1;
            } else {
                ne += 1;
            }
        }
        assert_eq!((eq, ne), (10, 10), "pair census changed");
    }

    #[test]
    fn hash_stable_across_rewrap() {
        // same paragraph wrapped at 72 vs 100 cols must hash equal —
        // the unwrap property R3.3.1 requires
        let w72 = "The quick brown fox jumps over the lazy dog and then\nsome more text follows here to wrap around";
        let w100 = "The quick brown fox jumps over the lazy dog and then some more text follows here to wrap around";
        let body72 = format!(
            "> {}\n> {}",
            w72.lines().next().unwrap(),
            w72.lines().nth(1).unwrap()
        );
        let body100 = format!("> {w100}");
        let p72 = paragraphs(&segment_body(&body72));
        let p100 = paragraphs(&segment_body(&body100));
        assert_eq!(p72[0].hash, p100[0].hash);
    }

    #[test]
    fn no_loss_invariant_unit() {
        let body = "intro\n\n> quoted\n> more\n\nmid\n\nOn x wrote:\n\nbare quote\n\nend";
        let input_lines: Vec<&str> = body.lines().collect();
        let segs = segment_body(body);
        // segments partition the input: contiguous, non-overlapping,
        // covering every line (blank edge lines live in line_range even
        // though text.lines() can't yield them)
        let mut covered = vec![false; input_lines.len()];
        let mut prev_end = 0usize;
        for (idx, s) in segs.iter().enumerate() {
            let (a, b) = s.line_range;
            assert_eq!(a as usize, prev_end, "gap/overlap before segment {idx}");
            for c in covered.iter_mut().take(b as usize + 1).skip(a as usize) {
                *c = true;
            }
            prev_end = b as usize + 1;
        }
        assert_eq!(prev_end, input_lines.len(), "trailing lines uncovered");
        assert!(covered.iter().all(|c| *c));
        // and every non-blank input line's text survives verbatim in
        // exactly one segment's text
        for (i, l) in input_lines.iter().enumerate() {
            if l.trim().is_empty() {
                continue;
            }
            let hits = segs
                .iter()
                .filter(|s| s.text.lines().any(|x| x == *l))
                .count();
            assert_eq!(hits, 1, "line {i} {l:?} coverage={hits}");
        }
    }
}
