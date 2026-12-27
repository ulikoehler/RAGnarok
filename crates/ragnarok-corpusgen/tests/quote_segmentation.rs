//! R3.2 corpus-level acceptance: the segmentation no-loss invariant
//! and paragraph-classification agreement against `corpus-truth.json`
//! ground truth, over the full ci-profile corpus (≥500 messages).

use ragnarok_core::ParsedDocument as ParsedDoc;
use ragnarok_corpusgen::{generate, CorpusConfig, Profile};
use ragnarok_crawler::parsers::{EmailParser, Parser};
use ragnarok_crawler::preprocess;
use ragnarok_crawler::quotes::{paragraphs, segment_body};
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

/// Every non-blank input line must survive segmentation verbatim in
/// exactly one segment — the no-loss invariant, corpus-wide.
#[test]
fn segmentation_never_loses_content() {
    let dir = tempfile::tempdir().unwrap();
    gen(dir.path());
    let parser = EmailParser;
    let mut docs = 0;
    for p in mail_files(&dir.path().join("maildir")) {
        let bytes = std::fs::read(&p).unwrap();
        let doc = parser.parse(&p, &bytes).unwrap();
        for block in &doc.blocks {
            // the pipeline feeds preprocess::clean output to the chunker —
            // segment exactly what would flow downstream
            let body = preprocess::clean(&block.text);
            let input: Vec<&str> = body.lines().collect();
            let segs = segment_body(&body);
            // partition: contiguous non-overlapping coverage of all lines
            let mut prev = 0usize;
            for s in &segs {
                let (a, b) = s.line_range;
                assert_eq!(
                    a as usize,
                    prev,
                    "{}: gap/overlap at segment {:?} line {a}",
                    p.display(),
                    s.kind
                );
                prev = b as usize + 1;
            }
            assert_eq!(
                prev,
                input.len(),
                "{}: trailing lines uncovered",
                p.display()
            );
            // multiset of non-blank lines preserved
            let mut want: HashMap<&str, usize> = HashMap::new();
            for l in input.iter().filter(|l| !l.trim().is_empty()) {
                *want.entry(l).or_default() += 1;
            }
            let mut got: HashMap<&str, usize> = HashMap::new();
            for s in &segs {
                for l in s.text.lines().filter(|l| !l.trim().is_empty()) {
                    *got.entry(l).or_default() += 1;
                }
            }
            assert_eq!(
                want,
                got,
                "{}: content lines lost or duplicated",
                p.display()
            );
        }
        docs += 1;
    }
    assert!(
        docs >= 500,
        "ci profile should emit ≥500 messages, got {docs}"
    );
}

/// Dedup-relevant agreement: every predicted *quoted* paragraph whose
/// content exists as an earlier document's own paragraph must hash to
/// a registry hit. Truth paragraphs can't be aligned textually (they
/// may contain internal blank lines, so rendered para boundaries are
/// genuinely ambiguous) — but the dedup premise is text identity, so
/// hash matching IS the classification check that matters.
///
/// Docs are ingested parents-first (via the R3.1 `references` headers)
/// so misses measure segmentation, not ingestion order. `gt`/`outlook`
/// and `inline_marker` (`>`-marked inline replies, #67) quoted content
/// should match ~always; bare `inline` quotes render without markers
/// and classify as New — the documented safe-side limitation, measured
/// here rather than assumed.
#[test]
fn quoted_content_hash_matches_earlier_own_paragraphs() {
    let dir = tempfile::tempdir().unwrap();
    let truth = gen(dir.path());
    let parser = EmailParser;

    // path -> style, for per-style reporting
    let mut styles: HashMap<String, String> = HashMap::new();
    for d in truth["documents"].as_array().unwrap() {
        if d["kind"].as_str() == Some("email") {
            styles.insert(
                d["path"].as_str().unwrap().to_string(),
                d["style"].as_str().unwrap_or("?").to_string(),
            );
        }
    }

    // Parse every doc once; keep (path, style, doc) aligned by index.
    let mut docs: Vec<String> = styles.keys().cloned().collect();
    docs.sort();
    let mut parsed: Vec<(String, String, ParsedDoc)> = Vec::new();
    let mut by_msg_id: HashMap<String, usize> = HashMap::new();
    for path in &docs {
        let fp = dir.path().join(path);
        let Ok(bytes) = std::fs::read(&fp) else {
            continue;
        };
        let Ok(doc) = parser.parse(&fp, &bytes) else {
            continue;
        };
        if let Some(id) = doc.metadata.get("message_id") {
            by_msg_id.insert(id.clone(), parsed.len());
        }
        parsed.push((path.clone(), styles[path].clone(), doc));
    }

    // Parent index for each doc: last `references` entry, else last
    // `in_reply_to`. Both are JSON arrays in metadata.
    let parent_of = |doc: &ParsedDoc| -> Option<usize> {
        let ids = doc
            .metadata
            .get("references")
            .or_else(|| doc.metadata.get("in_reply_to"))?;
        let arr: Vec<String> = serde_json::from_str(ids).ok()?;
        arr.last().and_then(|id| by_msg_id.get(id).copied())
    };

    // Topological order, parents first (DFS post-order; cycles fall
    // back to encounter order — corpus threads are acyclic anyway).
    let n = parsed.len();
    let mut state = vec![0u8; n];
    let mut order: Vec<usize> = Vec::with_capacity(n);
    fn visit(
        i: usize,
        parent_of: &dyn Fn(&ParsedDoc) -> Option<usize>,
        docs: &[(String, String, ParsedDoc)],
        state: &mut [u8],
        order: &mut Vec<usize>,
    ) {
        if state[i] != 0 {
            return;
        }
        state[i] = 1;
        if let Some(p) = parent_of(&docs[i].2) {
            if state[p] == 0 {
                visit(p, parent_of, docs, state, order);
            }
        }
        state[i] = 2;
        order.push(i);
    }
    for i in 0..n {
        visit(i, &parent_of, &parsed, &mut state, &mut order);
    }

    // registry: hash -> owning doc path (first writer wins, like R3.3)
    let mut registry: HashMap<String, String> = HashMap::new();
    // per-style: (quoted, hits, new, sig/footer, sig hits)
    let mut stats: HashMap<String, (usize, usize, usize, usize, usize)> = HashMap::new();
    let mut misses: Vec<String> = Vec::new();

    for &i in &order {
        let (path, style, doc) = &parsed[i];
        let e = stats.entry(style.clone()).or_default();
        for block in &doc.blocks {
            let body = preprocess::clean(&block.text);
            for p in paragraphs(&segment_body(&body)) {
                if p.is_new {
                    e.2 += 1;
                    registry
                        .entry(p.hash.clone())
                        .or_insert_with(|| path.clone());
                } else if p.depth > 0 {
                    // Quoted{depth}: depth is always >=1; signature and
                    // list-footer paragraphs carry depth 0.
                    e.0 += 1;
                    if registry.contains_key(&p.hash) {
                        e.1 += 1;
                    } else if misses.len() < 10 {
                        misses.push(format!(
                            "{path}: unmatched quoted para {}…",
                            &p.normalized[..p.normalized.len().min(60)]
                        ));
                    }
                } else {
                    // signature / list-footer: registry-checked in
                    // R3.3 too, but reported separately — they dedup
                    // across a sender's docs, not across threads.
                    e.3 += 1;
                    if registry.contains_key(&p.hash) {
                        e.4 += 1;
                    }
                }
            }
        }
    }

    for (style, (q, hit, new, sig, sighit)) in &stats {
        eprintln!(
            "style {style}: quoted={q} hits={hit} ({:.1}%) new={new} \
             sig={sig} sig_hits={sighit}",
            if *q > 0 {
                *hit as f64 / *q as f64 * 100.0
            } else {
                0.0
            }
        );
    }
    for m in &misses {
        eprintln!("  miss: {m}");
    }

    for style in ["gt", "outlook", "inline_marker"] {
        let (q, hit, _, _, _) = stats.get(style).copied().unwrap_or_default();
        assert!(q > 0, "no {style}-style quoted paragraphs found");
        let rate = hit as f64 / q as f64;
        assert!(
            rate >= 0.95,
            "{style} quoted-paragraph registry hit rate {rate:.3} below 0.95"
        );
    }
    // bare inline is the documented limitation: report, don't assert —
    // its quotes classify as New (safe direction, costs storage only)
    if let Some((q, hit, _, _, _)) = stats.get("inline") {
        eprintln!("inline (expected-low, documented): {hit}/{q} quoted paras matched");
    }
}
