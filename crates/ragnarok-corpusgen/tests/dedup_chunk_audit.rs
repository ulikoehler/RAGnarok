//! R3 #61/#67 — chunk-level dedup exactness audit.
//!
//! The paragraph-level audit (`dedup_audit.rs`) validates the dedup
//! plan against ground truth before chunking. This audit goes one step
//! further: it runs the full email transform — dedup mask → inline
//! context → chunker — and verifies the FINAL chunk embedding input
//! (`Chunk::embed_source`) over the whole ci corpus:
//!
//! * every own (new) truth paragraph has its first and last token
//!   present in the document's chunk embedding inputs (no content
//!   dropped by hard-splitting or mixed-block assembly);
//! * every deduped quote paragraph's raw text is absent from the
//!   chunk embedding inputs outside `» ` excerpt lines (masking
//!   survives chunking, offsets and overlap);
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
use ragnarok_crawler::quotes::{normalize_para, para_hash};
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
            let normalized = normalize_para(frag);
            if normalized.is_empty() {
                return None;
            }
            Some(TruthFrag {
                is_quote,
                hash: para_hash(&normalized),
                text: frag.trim().to_string(),
            })
        })
        .collect()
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
    let mut registry: HashMap<String, String> = HashMap::new();
    let mut chunks_total = 0usize;
    let mut own_frags = 0usize;
    let mut quote_frags = 0usize;
    let mut own_missing = 0usize;
    let mut quote_leaks = 0usize;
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

        // concatenated embed inputs; drop `» ` excerpt lines so bounded
        // inline context is not mistaken for a mask leak
        let mut embed_all = String::new();
        let mut embed_no_excerpts = String::new();
        for c in &chunks {
            if let Some(src) = c.embed_source() {
                embed_all.push_str(src);
                embed_all.push('\n');
                for line in src.lines() {
                    if !line.trim_start().starts_with('»') {
                        embed_no_excerpts.push_str(line);
                        embed_no_excerpts.push('\n');
                    }
                }
            }
        }
        let embed_tokens: HashSet<&str> = embed_all.split_whitespace().collect();
        let own_hashes: HashSet<&str> = truth_frags
            .iter()
            .filter(|f| !f.is_quote)
            .map(|f| f.hash.as_str())
            .collect();

        for tf in truth_frags {
            if !tf.is_quote {
                own_frags += 1;
                let words: Vec<&str> = tf.text.split_whitespace().collect();
                let (Some(first), Some(last)) = (words.first(), words.last()) else {
                    continue;
                };
                if !embed_tokens.contains(first) || !embed_tokens.contains(last) {
                    own_missing += 1;
                    if own_missing <= 10 {
                        eprintln!(
                            "OWN LOST {path}: first={first:?} last={last:?} in_embed={}",
                            embed_tokens.contains(first) && embed_tokens.contains(last)
                        );
                    }
                }
            } else if plan.refs.contains(&tf.hash) && !own_hashes.contains(tf.hash.as_str()) {
                // a doc's own paragraph may legitimately contain the same
                // sentence (template coincidence) — then the text in the
                // embed input comes from the OWN paragraph, not a mask leak
                let contained_in_own = truth_frags
                    .iter()
                    .any(|f| !f.is_quote && f.text.contains(&tf.text));
                if contained_in_own {
                    continue;
                }
                quote_frags += 1;
                if embed_no_excerpts.contains(&tf.text) {
                    quote_leaks += 1;
                    if quote_leaks <= 10 {
                        eprintln!("QUOTE LEAK {path}: {}", &tf.text[..tf.text.len().min(80)]);
                    }
                }
            }
        }
    }

    eprintln!(
        "=== chunk-level dedup audit (ci corpus) ===\n\
         docs={} chunks={} | own fragments checked={} lost={} | \
         deduped quote fragments checked={} leaked={} | \
         inline_marker docs={} excerpts={} (bare inline docs={}, documented limitation)",
        docs.len(),
        chunks_total,
        own_frags,
        own_missing,
        quote_frags,
        quote_leaks,
        inline_marker_docs,
        inline_marker_excerpts,
        bare_inline_docs,
    );
    assert_eq!(own_missing, 0, "own content missing from chunk embed input");
    assert_eq!(
        quote_leaks, 0,
        "deduped quote leaked into chunk embed input"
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
