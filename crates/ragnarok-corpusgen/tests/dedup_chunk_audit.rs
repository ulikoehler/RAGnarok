//! R3 #61/#67 — chunk-level dedup exactness audit.
//!
//! The paragraph-level audit (`dedup_audit.rs`) validates the dedup
//! plan against ground truth before chunking. This audit goes one step
//! further: it runs the full email transform — dedup mask → inline
//! context → chunker — and verifies the FINAL chunk embedding input
//! (`Chunk::embed_source`) over the whole ci corpus with exact,
//! position-aware checks:
//!
//! 1. **Chunk fidelity (token-exact).** The per-chunk embed token
//!    streams are merged back into a document stream (removing the
//!    chunker's trailing-word overlap carry) and compared token-for-
//!    token against the expected stream built from the transformed
//!    blocks' `embed_text`. Any dropped, reordered, duplicated or
//!    misaligned embed content fails — this is what makes the
//!    hard-split (#61) and mixed-block guarantees checkable at chunk
//!    level instead of inferred from edge tokens.
//!
//! 2. **Paragraph mask exactness (byte/line level).** Pipeline
//!    paragraphs are re-derived with the public `quotes` API and every
//!    paragraph's fate is verified against the masked `embed_text`
//!    snapshot taken before inline excerpts are attached: deduped
//!    (registry-skipped) paragraphs must be whitespace-only on every
//!    covered line, every other paragraph's lines must be byte-
//!    identical to the display text, and every masked line must be
//!    covered by a deduped span or be quote-marker scaffolding — so
//!    over-masking (own-content loss) is caught as precisely as
//!    under-masking (quote leaks).
//!
//! 3. **Truth accounting (hash-resolved).** Every truth fragment is
//!    resolved to pipeline paragraphs by content hash: an own
//!    fragment is a violation only when ALL its pipeline occurrences
//!    are masked; a deduped quote fragment is a violation when any
//!    non-own pipeline occurrence stays embedded. Fragments whose
//!    hash never reaches the pipeline (e.g. bare `inline` quotes the
//!    segmenter cannot see) are counted separately as `unmapped`, not
//!    silently skipped.
//!
//! * marker-based inline replies (`style = inline_marker`, #67) get
//!   corpus-scale dedup + bounded excerpts — the synthetic corpus now
//!   includes detectable inline-reply traffic (bare `inline` stays the
//!   documented limitation).

use ragnarok_core::config::EmailDedupConfig;
use ragnarok_core::{DocumentId, ParsedDocument};
use ragnarok_corpusgen::{generate, CorpusConfig, Profile};
use ragnarok_crawler::chunker::{chunk_document, ChunkerConfig};
use ragnarok_crawler::parsers::{EmailParser, Parser};
use ragnarok_crawler::preprocess;
use ragnarok_crawler::quotes::{self, Paragraph};
use ragnarok_crawler::{dedup, inline};
use serde_json::Value;
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

fn mail_files(root: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let mut stack = vec![root.to_path_buf()];
    while let Some(d) = stack.pop() {
        for e in std::fs::read_dir(&d).unwrap().flatten() {
            let p = e.path();
            if p.is_dir() {
                stack.push(p);
            } else {
                out.push(p);
            }
        }
    }
    out.sort();
    out
}

struct TruthFrag {
    is_quote: bool,
    hash: String,
    text: String,
}

fn fragments(text: &str, is_quote: bool) -> Vec<TruthFrag> {
    text.split("\n\n")
        .filter_map(|frag| {
            let normalized = quotes::normalize_para(frag);
            if normalized.is_empty() {
                return None;
            }
            Some(TruthFrag {
                is_quote,
                hash: quotes::para_hash(&normalized),
                text: frag.trim().to_string(),
            })
        })
        .collect()
}

/// Whitespace-token stream of a text, normalized the same way the
/// dedup hash input is (NFKC + whitespace collapse) so masked regions
/// (same-width spaces) contribute zero tokens and `» `/`> ` markers
/// tokenize predictably.
fn toks(s: &str) -> Vec<String> {
    quotes::normalize_para(s)
        .split_whitespace()
        .map(str::to_string)
        .collect()
}

/// Mirrors `dedup::apply`'s private `eligible` gate — kept in sync by
/// the span-exactness assertions below (a drift fails loudly).
fn eligible(p: &Paragraph, cfg: &EmailDedupConfig) -> bool {
    !p.is_new
        && (cfg.max_paragraph_chars == 0 || p.normalized.chars().count() <= cfg.max_paragraph_chars)
        && (p.depth == 0 || p.depth >= cfg.min_quote_depth)
}

/// Quote-scaffolding line: only marker chars (`>`, `»`, `│`, `|`, `}`)
/// and whitespace — the lines `dedup::expand_marker_lines` absorbs
/// into masked spans. Not content.
fn marker_only(line: &str) -> bool {
    let t = line.trim();
    !t.is_empty()
        && t.chars()
            .all(|c| matches!(c, '>' | '»' | '│' | '|' | '}' | ' ' | '\t'))
}

/// Per-paragraph embed fate used for truth accounting.
#[derive(Default, Clone, Copy)]
struct Fate {
    /// At least one pipeline occurrence stays embedded and is NOT
    /// sender-own text (a quoted/unmasked occurrence).
    quoted_unmasked: bool,
    /// At least one pipeline occurrence is unmasked (own or quoted).
    any_unmasked: bool,
}

#[test]
fn chunk_level_dedup_exactness_audit() {
    let dir = tempfile::tempdir().unwrap();
    generate(&CorpusConfig {
        profile: Profile::Ci,
        seed: 0x52A0_3C0E,
        out_dir: dir.path().to_path_buf(),
    })
    .unwrap();
    let truth: Value = serde_json::from_str(
        &std::fs::read_to_string(dir.path().join("corpus-truth.json")).unwrap(),
    )
    .unwrap();

    let mut truth_docs: HashMap<String, (String, Vec<TruthFrag>)> = HashMap::new();
    for d in truth["documents"].as_array().unwrap() {
        if d["kind"].as_str() != Some("email") {
            continue;
        }
        let path = d["path"].as_str().unwrap().to_string();
        let style = d["style"].as_str().unwrap_or("?").to_string();
        let mut frags = Vec::new();
        for p in d["paragraphs"].as_array().map(Vec::as_slice).unwrap_or(&[]) {
            let is_quote = p["text_id"].is_null();
            frags.extend(fragments(p["text"].as_str().unwrap_or(""), is_quote));
        }
        truth_docs.insert(path, (style, frags));
    }

    let parser = EmailParser;
    let mut docs: Vec<(String, ParsedDocument)> = Vec::new();
    let mut by_msg_id: HashMap<String, usize> = HashMap::new();
    for fp in mail_files(&dir.path().join("maildir")) {
        let Ok(bytes) = std::fs::read(&fp) else {
            continue;
        };
        let Ok(doc) = parser.parse(&fp, &bytes) else {
            continue;
        };
        let path = fp
            .strip_prefix(dir.path())
            .unwrap()
            .to_string_lossy()
            .into_owned();
        if let Some(id) = doc.metadata.get("message_id") {
            by_msg_id.insert(id.clone(), docs.len());
        }
        docs.push((path, doc));
    }

    let parent_of = |doc: &ParsedDocument| -> Option<usize> {
        let ids = doc
            .metadata
            .get("references")
            .or_else(|| doc.metadata.get("in_reply_to"))?;
        let arr: Vec<String> = serde_json::from_str(ids).ok()?;
        arr.last().and_then(|id| by_msg_id.get(id).copied())
    };
    let n = docs.len();
    let mut state = vec![0u8; n];
    let mut order: Vec<usize> = Vec::with_capacity(n);
    fn visit(
        i: usize,
        parent_of: &dyn Fn(&ParsedDocument) -> Option<usize>,
        docs: &[(String, ParsedDocument)],
        state: &mut [u8],
        order: &mut Vec<usize>,
    ) {
        if state[i] != 0 {
            return;
        }
        state[i] = 1;
        if let Some(p) = parent_of(&docs[i].1) {
            if state[p] == 0 {
                visit(p, parent_of, docs, state, order);
            }
        }
        state[i] = 2;
        order.push(i);
    }
    for i in 0..n {
        visit(i, &parent_of, &docs, &mut state, &mut order);
    }

    let cfg = EmailDedupConfig::default();
    let chunker = ChunkerConfig::default();
    let overlap_tokens = (chunker.max_tokens as f32 * chunker.overlap) as usize;
    let mut registry: HashMap<String, String> = HashMap::new();

    let mut chunks_total = 0usize;
    let mut docs_checked = 0usize;
    // check 1: chunk-fidelity mismatches
    let mut fidelity_mismatch = 0usize;
    // check 2: paragraph mask violations (under- and over-masking)
    let mut mask_violations = 0usize;
    // check 3: truth accounting
    let mut own_frags = 0usize;
    let mut quote_frags = 0usize;
    let mut own_missing = 0usize;
    let mut quote_leaks = 0usize;
    let mut frags_unmapped = 0usize;
    let mut inline_marker_docs = 0usize;
    let mut inline_marker_excerpts = 0usize;
    let mut bare_inline_docs = 0usize;

    for &i in &order {
        let (path, doc) = &docs[i];
        let (style, truth_frags) = match truth_docs.get(path) {
            Some((s, f)) => (s.as_str(), f.as_slice()),
            None => ("?", &[][..]),
        };
        let mut doc = doc.clone();
        for b in &mut doc.blocks {
            b.text = preprocess::clean(&b.text);
        }
        // first-writer-wins claim mirroring the pipeline
        let all = dedup::hashes(&doc.blocks);
        let mut skipped = HashSet::new();
        for h in &all {
            match registry.get(h) {
                Some(owner) if owner != path => {
                    skipped.insert(h.clone());
                }
                _ => {
                    registry.entry(h.clone()).or_insert_with(|| path.clone());
                }
            }
        }
        let plan = dedup::apply(&mut doc.blocks, &skipped, &cfg);

        // ---- check 2 inputs, captured BEFORE inline::attach mutates
        // text/embed_text: per-block pipeline paragraphs, the masked
        // embed_text snapshot, and the set of lines each deduped
        // paragraph covers.
        let mut fates: HashMap<String, Fate> = HashMap::new();
        // (block, start, end) line spans of deduped paragraphs — the
        // coverage set for the over-mask check below
        let mut para_spans: Vec<(usize, u32, u32)> = Vec::new();
        for (bi, block) in doc.blocks.iter().enumerate() {
            let embed_snap = block.embed_text.clone();
            let paras = quotes::paragraphs(&quotes::segment_body(&block.text));
            let text_lines: Vec<&str> = block.text.lines().collect();
            let embed_lines: Vec<&str> = embed_snap
                .as_deref()
                .map(|e| e.lines().collect())
                .unwrap_or_default();
            for p in &paras {
                let fate = fates.entry(p.hash.clone()).or_default();
                let masked = eligible(p, &cfg) && skipped.contains(&p.hash);
                if masked {
                    para_spans.push((bi, p.line_range.0, p.line_range.1));
                } else {
                    fate.any_unmasked = true;
                    if !p.is_new {
                        fate.quoted_unmasked = true;
                    }
                }
                // span-level exactness on the pre-attach masked text
                if let Some(e) = embed_snap.as_deref() {
                    let el: Vec<&str> = e.lines().collect();
                    if el.len() != text_lines.len() {
                        mask_violations += 1;
                        eprintln!("LINE COUNT DRIFT {path} block {bi}");
                        continue;
                    }
                    for li in p.line_range.0 as usize..=p.line_range.1 as usize {
                        let (tl, el) = (text_lines[li], el[li]);
                        if masked {
                            if !el.trim().is_empty() {
                                mask_violations += 1;
                                if mask_violations <= 10 {
                                    eprintln!(
                                        "MASK MISS {path} b{bi} L{li}: {:?}",
                                        &tl[..tl.len().min(60)]
                                    );
                                }
                            }
                        } else if el != tl {
                            mask_violations += 1;
                            if mask_violations <= 10 {
                                eprintln!("UNMASKED EDIT {path} b{bi} L{li}");
                            }
                        }
                    }
                } else if masked {
                    mask_violations += 1;
                    eprintln!("MASKED PARA WITHOUT embed_text {path} b{bi}");
                }
            }
            // over-mask check: every differing line must be inside a
            // deduped span or be quote-marker scaffolding
            if embed_snap.is_some() {
                for (li, (tl, el)) in text_lines.iter().zip(embed_lines.iter()).enumerate() {
                    if el != tl {
                        let covered = para_spans
                            .iter()
                            .any(|(b, s, en)| *b == bi && li >= *s as usize && li <= *en as usize)
                            || marker_only(tl);
                        if !covered {
                            mask_violations += 1;
                            if mask_violations <= 10 {
                                eprintln!(
                                    "OVERMASK {path} b{bi} L{li}: {:?}",
                                    &tl[..tl.len().min(60)]
                                );
                            }
                        }
                    }
                }
            }
        }
        let _ = para_spans;

        let inl = inline::attach(&mut doc.blocks, plan.deduped_bytes, &cfg);
        if style == "inline_marker" && !all.is_empty() {
            inline_marker_docs += 1;
            inline_marker_excerpts += inl.segments;
        }
        if style == "inline" && !all.is_empty() {
            bare_inline_docs += 1;
        }
        let chunks = chunk_document(DocumentId::new(), &doc, chunker).unwrap();
        chunks_total += chunks.len();
        docs_checked += 1;

        // ---- check 1: chunk fidelity. Per-chunk embed token streams,
        // merged across the chunker's overlap carry, must equal the
        // expected stream built from the transformed blocks.
        let chunk_toks: Vec<Vec<String>> = chunks
            .iter()
            .map(|c| c.embed_source().map(toks).unwrap_or_default())
            .collect();
        let mut merged: Vec<String> = Vec::new();
        for (ci, ct) in chunk_toks.iter().enumerate() {
            if ci == 0 {
                merged = ct.clone();
                continue;
            }
            // overlap carry exists only between same-page neighbours
            let carry = chunks[ci - 1].page == chunks[ci].page;
            let prev = &chunk_toks[ci - 1];
            let cap = overlap_tokens.min(prev.len()).min(ct.len());
            let mut k = 0usize;
            if carry {
                'outer: for cand in (1..=cap).rev() {
                    if prev.len() >= cand
                        && ct.len() >= cand
                        && prev[prev.len() - cand..] == ct[..cand]
                    {
                        k = cand;
                        break 'outer;
                    }
                }
            }
            merged.extend_from_slice(&ct[k..]);
        }
        let mut expected: Vec<String> = Vec::new();
        for b in &doc.blocks {
            let src = match &b.embed_text {
                Some(e) if !e.trim().is_empty() => e.as_str(),
                Some(_) => continue, // fully masked block → no tokens
                None => b.text.as_str(),
            };
            expected.extend(toks(src));
        }
        if merged != expected {
            fidelity_mismatch += 1;
            if fidelity_mismatch <= 5 {
                let pos = merged
                    .iter()
                    .zip(expected.iter())
                    .position(|(a, b)| a != b)
                    .unwrap_or(merged.len().min(expected.len()));
                eprintln!(
                    "FIDELITY {path}: merged={} expected={} first_diff@{pos} \
                     merged[..]={:?} expected[..]={:?}",
                    merged.len(),
                    expected.len(),
                    &merged[pos.saturating_sub(3)..(pos + 3).min(merged.len())],
                    &expected[pos.saturating_sub(3)..(pos + 3).min(expected.len())],
                );
            }
        }

        // ---- check 3: truth accounting by hash
        let own_hashes: HashSet<&str> = truth_frags
            .iter()
            .filter(|f| !f.is_quote)
            .map(|f| f.hash.as_str())
            .collect();
        for tf in truth_frags {
            let fate = fates.get(&tf.hash);
            if tf.is_quote {
                if plan.refs.contains(&tf.hash)
                    && !own_hashes.contains(tf.hash.as_str())
                    && !truth_frags
                        .iter()
                        .any(|f| !f.is_quote && f.text.contains(&tf.text))
                {
                    quote_frags += 1;
                    match fate {
                        Some(f) if f.quoted_unmasked => {
                            quote_leaks += 1;
                            if quote_leaks <= 10 {
                                eprintln!(
                                    "QUOTE LEAK {path}: {}",
                                    &tf.text[..tf.text.len().min(80)]
                                );
                            }
                        }
                        Some(_) => {}
                        None => frags_unmapped += 1,
                    }
                }
            } else {
                own_frags += 1;
                match fate {
                    Some(f) if f.any_unmasked => {}
                    Some(_) => {
                        own_missing += 1;
                        if own_missing <= 10 {
                            eprintln!("OWN LOST {path}: {}", &tf.text[..tf.text.len().min(80)]);
                        }
                    }
                    None => frags_unmapped += 1,
                }
            }
        }
    }

    eprintln!(
        "=== chunk-level dedup audit (ci corpus) ===\n\
         docs={} chunks={} | own fragments checked={} lost={} | \
         deduped quote fragments checked={} leaked={} | \
         unmapped={} | fidelity_mismatch={} mask_violations={} | \
         inline_marker docs={} excerpts={} (bare inline docs={}, documented limitation)",
        docs_checked,
        chunks_total,
        own_frags,
        own_missing,
        quote_frags,
        quote_leaks,
        frags_unmapped,
        fidelity_mismatch,
        mask_violations,
        inline_marker_docs,
        inline_marker_excerpts,
        bare_inline_docs,
    );
    assert_eq!(
        fidelity_mismatch, 0,
        "chunk embed input diverged from block embed content"
    );
    assert_eq!(mask_violations, 0, "paragraph-level mask inexact");
    assert_eq!(own_missing, 0, "own content masked out of embed input");
    assert_eq!(quote_leaks, 0, "deduped quote leaked into embed input");
    assert!(
        frags_unmapped == 0,
        "truth fragments must resolve to pipeline paragraphs by hash"
    );
    assert!(
        inline_marker_docs > 0,
        "corpus must include marker-based inline-reply traffic (#67)"
    );
    assert!(
        inline_marker_excerpts > 0,
        "marker-based inline replies must receive R3.5 excerpts at corpus scale"
    );
}
