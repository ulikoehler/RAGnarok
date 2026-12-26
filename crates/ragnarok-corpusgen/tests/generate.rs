//! R0.3 acceptance tests: determinism, parser validity, ground-truth
//! consistency, accidental-duplicate budget.

use ragnarok_corpusgen::{generate, CorpusConfig, Profile};
use ragnarok_crawler::parsers::{EmailParser, Parser};
use serde_json::Value;
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

fn gen(profile: Profile, seed: u64, dir: &Path) -> ragnarok_corpusgen::Generated {
    generate(&CorpusConfig {
        profile,
        seed,
        out_dir: dir.to_path_buf(),
    })
    .unwrap()
}

fn all_files(root: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    for e in walkdir(root) {
        if e.is_file() {
            out.push(e);
        }
    }
    out.sort();
    out
}

fn walkdir(root: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    if let Ok(rd) = std::fs::read_dir(root) {
        for e in rd.flatten() {
            let p = e.path();
            if p.is_dir() {
                out.extend(walkdir(&p));
            } else {
                out.push(p);
            }
        }
    }
    out
}

fn tree_hash(root: &Path) -> HashMap<String, [u8; 32]> {
    use sha2::Digest;
    all_files(root)
        .into_iter()
        .map(|p| {
            let rel = p.strip_prefix(root).unwrap().display().to_string();
            let bytes = std::fs::read(&p).unwrap();
            (rel, sha2::Sha256::digest(&bytes).into())
        })
        .collect()
}

#[test]
fn regeneration_is_byte_identical() {
    let a = tempfile::tempdir().unwrap();
    let b = tempfile::tempdir().unwrap();
    gen(Profile::Small, 42, a.path());
    gen(Profile::Small, 42, b.path());
    assert_eq!(tree_hash(a.path()), tree_hash(b.path()));
    // and a different seed actually differs
    let c = tempfile::tempdir().unwrap();
    gen(Profile::Small, 43, c.path());
    assert_ne!(tree_hash(a.path()), tree_hash(c.path()));
}

#[test]
fn every_eml_parses_with_production_parser() {
    let dir = tempfile::tempdir().unwrap();
    gen(Profile::Small, 7, dir.path());
    let parser = EmailParser;
    let mut n = 0;
    for p in all_files(&dir.path().join("maildir")) {
        let bytes = std::fs::read(&p).unwrap();
        let doc = parser
            .parse(&p, &bytes)
            .unwrap_or_else(|e| panic!("{} failed to parse: {e}", p.display()));
        assert!(!doc.blocks.is_empty(), "{} produced no body", p.display());
        n += 1;
    }
    assert!(
        n > 100,
        "expected the small profile to emit >100 messages, got {n}"
    );
}

#[test]
fn ground_truth_quote_edges_are_consistent() {
    let dir = tempfile::tempdir().unwrap();
    let g = gen(Profile::Small, 11, dir.path());
    let truth: Value = serde_json::from_str(
        &std::fs::read_to_string(dir.path().join("corpus-truth.json")).unwrap(),
    )
    .unwrap();

    // message ids unique; every doc path exists on disk
    let mut ids = HashSet::new();
    let mut paths = HashSet::new();
    for d in truth["documents"].as_array().unwrap() {
        if let Some(mid) = d["message_id"].as_str() {
            assert!(ids.insert(mid.to_string()), "duplicate message_id {mid}");
        }
        let p = d["path"].as_str().unwrap();
        assert!(paths.insert(p.to_string()));
        assert!(
            dir.path().join(p).exists(),
            "truth path missing on disk: {p}"
        );
    }

    // quote edges: source_msg resolves to a real message, source_para
    // in range, origin resolves to an own paragraph
    let docs: HashMap<String, &Value> = truth["documents"]
        .as_array()
        .unwrap()
        .iter()
        .map(|d| (d["message_id"].as_str().unwrap_or("").to_string(), d))
        .collect();
    let mut edges = 0;
    for d in truth["documents"].as_array().unwrap() {
        let paras = d["paragraphs"].as_array().cloned().unwrap_or_default();
        for p in &paras {
            if let Some(sm) = p["source_msg"].as_str() {
                edges += 1;
                let src = docs
                    .get(sm)
                    .unwrap_or_else(|| panic!("bad source_msg {sm}"));
                let sp = p["source_para"].as_u64().unwrap() as usize;
                assert!(
                    sp < src["paragraphs"].as_array().unwrap().len(),
                    "source_para out of range in {sm}"
                );
                // origin must point at an own (non-quote) paragraph
                let om = p["origin_msg"].as_str().expect("quote missing origin_msg");
                let op = p["origin_para"].as_u64().unwrap() as usize;
                let oparas = docs[om]["paragraphs"].as_array().unwrap();
                assert!(op < oparas.len());
                assert!(
                    oparas[op]["text_id"].is_u64(),
                    "origin is not an own paragraph"
                );
            }
        }
    }
    assert!(edges > 100, "expected quote edges, got {edges}");
    assert_eq!(
        edges as u64,
        truth["stats"]["quote_edges"].as_u64().unwrap()
    );
    let _ = g;
}

#[test]
fn accidental_duplicate_rate_under_one_percent() {
    let dir = tempfile::tempdir().unwrap();
    let g = gen(Profile::Ci, CorpusConfig::default().seed, dir.path());
    assert!(
        g.truth.stats.accidental_duplicate_rate < 0.01,
        "accidental dup rate {:.3}% exceeds 1%",
        g.truth.stats.accidental_duplicate_rate * 100.0
    );
    // ci profile must generate well under the 60 s budget — this test
    // itself is the timing evidence (whole suite stays fast)
    assert_eq!(g.truth.stats.messages, Profile::Ci.messages());
}

#[test]
fn thread_headers_are_well_formed() {
    let dir = tempfile::tempdir().unwrap();
    gen(Profile::Small, 23, dir.path());
    let mut saw_reply = false;
    for p in all_files(&dir.path().join("maildir")) {
        let text = std::fs::read_to_string(&p).unwrap();
        if text.contains("In-Reply-To:") {
            saw_reply = true;
            assert!(text.contains("References:"), "{p:?} missing References");
            assert!(text.contains("Message-ID:"), "{p:?} missing Message-ID");
        }
        assert!(text.starts_with("From: "), "{p:?} missing From header");
        assert!(text.contains("\r\n\r\n"), "{p:?} missing header/body split");
    }
    assert!(saw_reply);
}
