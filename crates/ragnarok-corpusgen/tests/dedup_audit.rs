//! R3.6 exactness audit: dedup behavior vs `corpus-truth.json`
//! ground truth over the full ci-profile corpus. Not a sample —
//! every deduped paragraph instance is verified as a TRUE quote,
//! and every own (new) paragraph is verified fully embedded.
//!
//! Method: truth paragraphs carry their rendered `text` (R3.6) and
//! may contain internal blank lines, so each truth paragraph is
//! re-split into blank-line fragments — one fragment per segmenter
//! paragraph. Fragments are normalized+hashed with the same
//! `quotes::{normalize_para, para_hash}` the pipeline uses, and the
//! expected (is_quote, hash) sequence is zipped against the segmenter
//! output: count AND hash must match at every position, making the
//! audit exact rather than sampled.

use ragnarok_core::ParsedDocument as ParsedDoc;
use ragnarok_corpusgen::{generate, CorpusConfig, Profile};
use ragnarok_crawler::parsers::{EmailParser, Parser};
use ragnarok_crawler::preprocess;
use ragnarok_crawler::quotes::{normalize_para, para_hash, paragraphs, segment_body, Paragraph};
use serde_json::Value;
use std::collections::HashMap;
use std::path::{Path, PathBuf};

fn gen(dir: &Path) -> Value {
    generate(&CorpusConfig {
        profile: Profile::Ci,
        seed: 0x52A0_3C0E,
        out_dir: dir.to_path_buf(),
    })
    .unwrap();
    serde_json::from_str(&std::fs::read_to_string(dir.join("corpus-truth.json")).unwrap()).unwrap()
}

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

/// Expected fragment: ground-truth quote flag + dedup hash.
struct Expected {
    is_quote: bool,
    hash: String,
    bytes: usize,
}

/// Split a truth paragraph's text into blank-line-separated fragments
/// and hash each — mirrors how `quotes::paragraphs` flushes on empty
/// lines. Fragments whose normalized form is empty are dropped (the
/// segmenter drops them too).
fn expected_fragments(text: &str, is_quote: bool) -> Vec<Expected> {
    let mut out = Vec::new();
    for frag in text.split("\n\n") {
        let normalized = normalize_para(frag);
        if normalized.is_empty() {
            continue;
        }
        out.push(Expected {
            is_quote,
            hash: para_hash(&normalized),
            bytes: frag.len(),
        });
    }
    out
}

#[test]
fn dedup_exactness_audit_vs_ground_truth() {
    let dir = tempfile::tempdir().unwrap();
    let truth = gen(dir.path());
    let parser = EmailParser;

    // path -> (style, expected fragment sequence)
    let mut truth_docs: HashMap<String, (String, Vec<Expected>)> = HashMap::new();
    for d in truth["documents"].as_array().unwrap() {
        if d["kind"].as_str() != Some("email") {
            continue;
        }
        let path = d["path"].as_str().unwrap().to_string();
        let style = d["style"].as_str().unwrap_or("?").to_string();
        let mut exp = Vec::new();
        for p in d["paragraphs"].as_array().map(Vec::as_slice).unwrap_or(&[]) {
            let is_quote = p["text_id"].is_null();
            exp.extend(expected_fragments(
                p["text"].as_str().unwrap_or(""),
                is_quote,
            ));
        }
        truth_docs.insert(path, (style, exp));
    }

    // parse all docs once
    let mut docs: Vec<(String, ParsedDoc)> = Vec::new();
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

    // parents-first order via references/in_reply_to (same as R3.2 test)
    let parent_of = |doc: &ParsedDoc| -> Option<usize> {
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
        parent_of: &dyn Fn(&ParsedDoc) -> Option<usize>,
        docs: &[(String, ParsedDoc)],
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

    // first-writer-wins hash registry, exactly like pgmeta::claim_dedup
    let mut registry: HashMap<String, String> = HashMap::new();
    let cfg = ragnarok_core::EmailDedupConfig::default();

    // per style: [quoted_bytes, deduped_bytes, own_bytes, own_masked_bytes,
    //             quote_frags, deduped_frags]
    let mut stats: HashMap<String, [usize; 6]> = HashMap::new();
    let mut misaligned = 0usize;
    let mut fp_examples: Vec<String> = Vec::new();
    let mut aligned_docs = 0usize;

    for &i in &order {
        let (path, doc) = &docs[i];
        let (style, expected) = match truth_docs.get(path) {
            Some((s, e)) => (s.as_str(), e.as_slice()),
            None => ("?", &[][..]),
        };

        // segmenter paragraphs across all blocks (emails = 1 text block)
        let mut seg_paras: Vec<Paragraph> = Vec::new();
        for b in &doc.blocks {
            let body = preprocess::clean(&b.text);
            seg_paras.extend(paragraphs(&segment_body(&body)));
        }

        // exact alignment gate: counts AND hashes must match pairwise
        let aligned = expected.len() == seg_paras.len()
            && expected
                .iter()
                .zip(seg_paras.iter())
                .all(|(e, s)| e.hash == s.hash);
        if !aligned {
            misaligned += 1;
            if misaligned <= 10 {
                let first_bad = expected
                    .iter()
                    .zip(seg_paras.iter())
                    .position(|(e, s)| e.hash != s.hash);
                eprintln!(
                    "misaligned {}: truth_frags={} seg_paras={} first_bad={:?}",
                    path,
                    expected.len(),
                    seg_paras.len(),
                    first_bad
                );
            }
            // still register hashes so downstream docs see this doc's
            // content (registry state must reflect reality regardless
            // of audit alignment)
            for p in &seg_paras {
                registry
                    .entry(p.hash.clone())
                    .or_insert_with(|| path.clone());
            }
            continue;
        }
        aligned_docs += 1;

        // per-fragment dedup verdict, mirroring dedup::apply eligibility
        let e = stats.entry(style.to_string()).or_default();
        for (exp, sp) in expected.iter().zip(seg_paras.iter()) {
            let eligible = !sp.is_new
                && (sp.depth == 0 || sp.depth >= cfg.min_quote_depth)
                && (cfg.max_paragraph_chars == 0
                    || sp.normalized.chars().count() <= cfg.max_paragraph_chars);
            let masked = eligible && registry.get(&sp.hash).is_some_and(|owner| owner != path);
            if exp.is_quote {
                e[0] += exp.bytes;
                e[4] += 1;
                if masked {
                    e[1] += exp.bytes;
                    e[5] += 1;
                }
            } else {
                e[2] += exp.bytes;
                if masked {
                    e[3] += exp.bytes;
                    if fp_examples.len() < 10 {
                        fp_examples.push(format!("{}: own frag masked hash={}", path, sp.hash));
                    }
                }
            }
        }
        // commit AFTER observing (claim-before-embed ordering)
        for p in &seg_paras {
            registry
                .entry(p.hash.clone())
                .or_insert_with(|| path.clone());
        }
    }

    eprintln!("=== R3.6 dedup exactness audit (ci corpus) ===");
    eprintln!(
        "docs: {} total, {} exactly aligned, {} misaligned",
        docs.len(),
        aligned_docs,
        misaligned
    );
    let mut total = [0usize; 6];
    for (style, s) in &stats {
        eprintln!(
            "style {style}: quoted {}B → {}B deduped ({:.1}%) | own {}B masked {}B | \
             quote frags {}/{} deduped",
            s[0],
            s[1],
            if s[0] > 0 {
                s[1] as f64 / s[0] as f64 * 100.0
            } else {
                0.0
            },
            s[2],
            s[3],
            s[5],
            s[4],
        );
        for i in 0..6 {
            total[i] += s[i];
        }
    }
    eprintln!(
        "TOTAL: quoted {}B → {}B deduped ({:.1}%) | own {}B masked {}B ({:.3}%) | \
         quote frags {}/{} deduped",
        total[0],
        total[1],
        if total[0] > 0 {
            total[1] as f64 / total[0] as f64 * 100.0
        } else {
            0.0
        },
        total[2],
        total[3],
        if total[2] > 0 {
            total[3] as f64 / total[2] as f64 * 1000.0
        } else {
            0.0
        },
        total[5],
        total[4],
    );
    for m in &fp_examples {
        eprintln!("FALSE POSITIVE: {m}");
    }

    assert_eq!(
        misaligned, 0,
        "ground-truth/segmenter alignment must be exact"
    );
    assert_eq!(total[3], 0, "FALSE POSITIVES: own content was masked");
    eprintln!(
        "dedup rate: {:.2}%",
        total[1] as f64 / total[0].max(1) as f64 * 100.0
    );
}
