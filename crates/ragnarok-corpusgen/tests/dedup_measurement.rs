//! R3.3 measurement: embedding-input reduction from cross-document
//! quote dedup over the ci-profile mail corpus. Simulates the registry
//! in memory (first writer wins, like `dedup_paragraphs`) and ingests
//! parents-first via the R3.1 threading headers — the realistic case.
//!
//! Metrics are at CHUNK level (what the embedder actually sees). The
//! masked `embed_text` is byte-length-preserving (deduped spans become
//! spaces so the chunker can slice at identical offsets), so the honest
//! unit is token count — embedding cost and ColBERT row budgets scale
//! with tokens, not bytes.
//!
//! #67: the report **distinguishes** the cheap whitespace-word estimate
//! ([`token_count`]) from real model-tokenizer accounting. When a
//! `tokenizer.json` is available (`RAGNAROK_TOKENIZER_JSON` or a
//! provisioned model under `~/.local/share/ragnarok/models/{bge-m3-int8,
//! bge-m3}`), every chunk is also counted with the real subword
//! tokenizer (`ragnarok_inference::SubwordCounter`); otherwise the line
//! says explicitly that the real-tokenizer measurement is unavailable.
//! `embed_tokens` = sum over chunks of `embed_source()`; fully-deduped
//! chunks (`embed_source() == None`) contribute zero — no
//! dense/sparse/colbert vectors at all.

use ragnarok_core::config::EmailDedupConfig;
use ragnarok_core::{DocumentId, ParsedDocument};
use ragnarok_corpusgen::{generate, CorpusConfig, Profile};
use ragnarok_crawler::chunker::{chunk_document, token_count, ChunkerConfig};
use ragnarok_crawler::dedup;
use ragnarok_crawler::parsers::{EmailParser, Parser};
use ragnarok_crawler::preprocess;
use ragnarok_inference::SubwordCounter;
use std::collections::HashMap;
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

#[derive(Default)]
struct Totals {
    docs: usize,
    chunks: usize,
    text_tokens: usize,
    embed_tokens: usize,
    /// Real subword-tokenizer counts (#67); zero when no tokenizer was
    /// available for the run.
    text_subword_tokens: usize,
    embed_subword_tokens: usize,
    fully_deduped_chunks: usize,
    paragraphs: usize,
    deduped_paragraphs: usize,
    claims: usize,
    unique_hashes: usize,
    inline_segments: usize,
    inline_bytes: usize,
}

/// Locate a real `tokenizer.json` for the subword-token measurement:
/// explicit env override first, then the provisioned bge-m3(-int8)
/// directories.
fn tokenizer_path() -> Option<PathBuf> {
    if let Ok(p) = std::env::var("RAGNAROK_TOKENIZER_JSON") {
        let p = PathBuf::from(p);
        if p.is_file() {
            return Some(p);
        }
    }
    let base = ragnarok_core::config::default_data_dir().join("models");
    for id in ["bge-m3-int8", "bge-m3"] {
        let p = base.join(id).join("tokenizer.json");
        if p.is_file() {
            return Some(p);
        }
    }
    None
}

/// Run the dedup plan + chunker over every mail doc in `order`,
/// merging claims into `registry` exactly like the pg registry
/// (INSERT ... ON CONFLICT DO NOTHING — first writer wins).
fn measure(
    parsed: &[(String, ParsedDocument)],
    order: &[usize],
    cfg: &EmailDedupConfig,
    chunker: &ChunkerConfig,
    counter: Option<&SubwordCounter>,
) -> Totals {
    let mut registry: HashMap<String, String> = HashMap::new();
    let mut t = Totals::default();
    for &i in order {
        let (path, doc) = &parsed[i];
        let mut doc = doc.clone();
        for b in &mut doc.blocks {
            b.text = preprocess::clean(&b.text);
        }
        // simulate claim_dedup: every candidate hash is claimed
        // first-writer-wins; hashes already owned by another doc come
        // back `skipped` and are masked by apply()
        let (plan, all) = if cfg.enabled {
            let all = dedup::hashes(&doc.blocks);
            let mut skipped = std::collections::HashSet::new();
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
            let plan = dedup::apply(&mut doc.blocks, &skipped, cfg);
            // R3.5: inline context attaches after masking, before
            // chunking — its bytes count toward embed tokens.
            let inl = ragnarok_crawler::inline::attach(&mut doc.blocks, plan.deduped_bytes, cfg);
            t.inline_segments += inl.segments;
            t.inline_bytes += inl.bytes;
            (plan, all)
        } else {
            (dedup::DedupPlan::default(), Vec::new())
        };
        t.paragraphs += plan.paragraphs;
        t.deduped_paragraphs += plan.deduped;
        t.claims += all.len();
        let chunks = chunk_document(DocumentId::new(), &doc, *chunker).unwrap();
        t.docs += 1;
        for c in &chunks {
            t.chunks += 1;
            t.text_tokens += token_count(&c.text);
            if let Some(cnt) = counter {
                t.text_subword_tokens += cnt.count(&c.text);
            }
            match c.embed_source() {
                Some(s) => {
                    t.embed_tokens += token_count(s);
                    if let Some(cnt) = counter {
                        t.embed_subword_tokens += cnt.count(s);
                    }
                }
                None => t.fully_deduped_chunks += 1,
            }
        }
    }
    t.unique_hashes = registry.len();
    t
}

#[test]
fn dedup_embedding_token_reduction_ci_corpus() {
    let dir = tempfile::tempdir().unwrap();
    generate(&CorpusConfig {
        profile: Profile::Ci,
        seed: 0x52A0_3C0E,
        out_dir: dir.path().to_path_buf(),
    })
    .unwrap();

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
        if doc.doc_type != ragnarok_core::DocType::Email {
            continue;
        }
        if let Some(id) = doc.metadata.get("message_id") {
            by_msg_id.insert(id.clone(), docs.len());
        }
        docs.push((
            fp.strip_prefix(dir.path())
                .unwrap()
                .to_string_lossy()
                .into_owned(),
            doc,
        ));
    }
    assert!(docs.len() >= 500, "ci corpus should have ≥500 emails");

    // parents-first topological order via references/in-reply-to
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

    let on = EmailDedupConfig::default();
    let off = EmailDedupConfig {
        enabled: false,
        ..EmailDedupConfig::default()
    };
    let chunker = ChunkerConfig::default();

    // #67: real subword-tokenizer accounting when a tokenizer.json is
    // available; the whitespace estimate is always reported separately.
    let counter = tokenizer_path().and_then(|p| {
        SubwordCounter::from_file(&p, 8192)
            .map_err(|e| eprintln!("real tokenizer {} unavailable: {e}", p.display()))
            .ok()
    });

    let a = measure(&docs, &order, &on, &chunker, counter.as_ref());
    let b = measure(&docs, &order, &off, &chunker, counter.as_ref());

    let pct = |num: usize, den: usize| {
        if den == 0 {
            0.0
        } else {
            100.0 * num as f64 / den as f64
        }
    };
    eprintln!(
        "R3.3 dedup measurement (ci corpus, {} emails, parents-first order):\n\
         \x20 ON : {} chunks | whitespace-word estimate: {} text tokens → {} embed tokens ({:.1}% less) | \
         {} fully-deduped chunks ({:.1}% of chunks → zero vector points) | \
         {} paragraphs, {} deduped, {} registry claims | \
         {} inline excerpts ({} bytes)\n\
         \x20 OFF: {} chunks | whitespace-word estimate: {} embed tokens (identical chunking)\n\
         \x20 registry size: {} unique hashes",
        a.docs,
        a.chunks,
        a.text_tokens,
        a.embed_tokens,
        100.0 - pct(a.embed_tokens, a.text_tokens),
        a.fully_deduped_chunks,
        pct(a.fully_deduped_chunks, a.chunks),
        a.paragraphs,
        a.deduped_paragraphs,
        a.claims,
        a.inline_segments,
        a.inline_bytes,
        b.chunks,
        b.embed_tokens,
        a.unique_hashes,
    );
    match &counter {
        Some(_) => eprintln!(
            "\x20 real subword tokenizer (bge-m3 tokenizer.json): \
             ON {} → {} embed tokens ({:.1}% less); OFF {} embed tokens",
            a.text_subword_tokens,
            a.embed_subword_tokens,
            100.0 - pct(a.embed_subword_tokens, a.text_subword_tokens),
            b.embed_subword_tokens,
        ),
        None => eprintln!(
            "\x20 real subword tokenizer: not available (set RAGNAROK_TOKENIZER_JSON \
             or provision a model tokenizer.json) — whitespace-word numbers above \
             are an ESTIMATE, not real model token accounting"
        ),
    }

    // disabled dedup embeds every chunk's full text — sanity
    assert_eq!(
        b.embed_tokens, b.text_tokens,
        "disabled dedup must embed everything"
    );
    // dedup must actually fire on a threaded mail corpus
    assert!(
        a.deduped_paragraphs > 0 && a.embed_tokens < b.embed_tokens,
        "dedup had no effect: on={} off={}",
        a.embed_tokens,
        b.embed_tokens
    );
    if counter.is_some() {
        assert_eq!(b.embed_subword_tokens, b.text_subword_tokens);
        assert!(
            a.embed_subword_tokens < b.embed_subword_tokens,
            "real tokenizer must confirm token reduction: on={} off={}",
            a.embed_subword_tokens,
            b.embed_subword_tokens
        );
    }
}
