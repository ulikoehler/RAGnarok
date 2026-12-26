//! Golden query set — versioned JSONL, reviewed data (see `golden/README.md`).
//!
//! ```json
//! {"query": "invoice INV-2024-0044 payment status",
//!  "relevant": [{"doc": "maildir/.Archive/cur/abc.M123.4.host:2,S", "grade": 3}],
//!  "tags": ["exact-term", "en"]}
//! ```
//!
//! `doc` is a corpus-relative path from `corpus-truth.json`. Grades:
//! 3 = entity mentioned in the document's own paragraphs, 2 = only via
//! quoted material, 1 = tangential.

use serde::Deserialize;
use std::path::Path;

#[derive(Debug, Clone, Deserialize)]
pub struct RelevantDoc {
    /// Corpus-relative path (`maildir/…` or `docs/…`).
    pub doc: String,
    /// 1 tangential / 2 relevant / 3 the-perfect-hit.
    pub grade: u8,
}

#[derive(Debug, Clone, Deserialize)]
pub struct GoldenQuery {
    pub query: String,
    #[serde(default)]
    pub relevant: Vec<RelevantDoc>,
    #[serde(default)]
    pub tags: Vec<String>,
}

/// Load a JSONL golden set. Fails on malformed lines with line numbers.
pub fn load(path: &Path) -> anyhow::Result<Vec<GoldenQuery>> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| anyhow::anyhow!("cannot read golden set {}: {e}", path.display()))?;
    let mut out = Vec::new();
    for (i, line) in text.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let q: GoldenQuery = serde_json::from_str(line).map_err(|e| {
            anyhow::anyhow!("{}:{}: invalid golden query: {e}", path.display(), i + 1)
        })?;
        for r in &q.relevant {
            anyhow::ensure!(
                (1..=3).contains(&r.grade),
                "{}:{}: grade {} out of range 1..=3",
                path.display(),
                i + 1,
                r.grade
            );
        }
        out.push(q);
    }
    anyhow::ensure!(!out.is_empty(), "golden set {} is empty", path.display());
    Ok(out)
}

/// Extract the maildir `uniq` stem from a truth path like
/// `maildir/.Archive/cur/be50e7fe.Meb0ee6.0.host:2,S` →
/// `be50e7fe.Meb0ee6.0.host`. This stem is embedded verbatim in the
/// indexed vpath `maildir://Archive/be50e7fe.Meb0ee6.0.host.eml`.
///
/// Mirrors `remote_maildir::split_flags`: the `:2,<flags>` suffix is
/// the delivery-info separator, so `host:2,S` → `host`.
pub fn maildir_uniq(truth_path: &str) -> Option<String> {
    let file = truth_path.rsplit('/').next()?;
    Some(file.split(":2,").next().unwrap_or(file).to_string())
}

/// Does indexed document `hit_path` correspond to golden doc `key`?
///
/// - maildir keys match on the unique `uniq` stem (flags/folder state
///   dirs differ between truth path and indexed vpath);
/// - fs keys match on path suffix (`docs/…` — indexed paths are
///   absolute).
pub fn doc_matches(hit_path: &str, key: &str) -> bool {
    if key.starts_with("maildir/") {
        match maildir_uniq(key) {
            Some(uniq) => hit_path.contains(&uniq),
            None => false,
        }
    } else {
        hit_path.ends_with(key)
    }
}

/// Reduce raw hits (indexed paths in rank order) to golden doc keys in
/// rank order — one entry per matched golden doc, best rank wins.
pub fn match_hits<'a>(
    hit_paths: impl Iterator<Item = &'a str>,
    query: &'a GoldenQuery,
) -> Vec<(String, u8, usize)> {
    let mut out: Vec<(String, u8, usize)> = Vec::new();
    let mut claimed: std::collections::HashSet<usize> = std::collections::HashSet::new();
    for (rank, hp) in hit_paths.enumerate() {
        for (idx, r) in query.relevant.iter().enumerate() {
            if claimed.contains(&idx) {
                continue;
            }
            if doc_matches(hp, &r.doc) {
                claimed.insert(idx);
                out.push((r.doc.clone(), r.grade, rank));
                break;
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_jsonl() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("g.jsonl");
        std::fs::write(
            &p,
            "{\"query\":\"q1\",\"relevant\":[{\"doc\":\"docs/a.md\",\"grade\":3}],\"tags\":[\"en\"]}\n\n# comment\n{\"query\":\"q2\",\"relevant\":[],\"tags\":[\"negative-control\"]}\n",
        )
        .unwrap();
        let qs = load(&p).unwrap();
        assert_eq!(qs.len(), 2);
        assert_eq!(qs[0].relevant[0].grade, 3);
        assert!(qs[1].relevant.is_empty());
    }

    #[test]
    fn rejects_bad_grade() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("g.jsonl");
        std::fs::write(
            &p,
            "{\"query\":\"q\",\"relevant\":[{\"doc\":\"d\",\"grade\":9}]}\n",
        )
        .unwrap();
        assert!(load(&p).is_err());
    }

    #[test]
    fn maildir_uniq_strips_flags() {
        assert_eq!(
            maildir_uniq("maildir/.Archive/cur/be50e7fe.Meb0ee6.0.host:2,S"),
            Some("be50e7fe.Meb0ee6.0.host".to_string())
        );
        assert_eq!(
            maildir_uniq("maildir/cur/abc123.M000001.0.host:2,"),
            Some("abc123.M000001.0.host".to_string())
        );
        assert_eq!(maildir_uniq("docs/notes/a.md"), Some("a.md".to_string()));
    }

    #[test]
    fn doc_matches_maildir_vpath() {
        let key = "maildir/.Archive/cur/be50e7fe.Meb0ee6.0.host:2,S";
        assert!(doc_matches(
            "maildir://Archive/be50e7fe.Meb0ee6.0.host:2.eml",
            key
        ));
        assert!(!doc_matches("maildir://INBOX/other.eml", key));
    }

    #[test]
    fn doc_matches_fs_suffix() {
        assert!(doc_matches(
            "/tmp/corpus/docs/notes/memo-0000.md",
            "docs/notes/memo-0000.md"
        ));
        assert!(!doc_matches(
            "/tmp/corpus/docs/notes/memo-0001.md",
            "docs/notes/memo-0000.md"
        ));
    }

    #[test]
    fn match_hits_dedupes_and_grades() {
        let q = GoldenQuery {
            query: "q".into(),
            relevant: vec![
                RelevantDoc {
                    doc: "docs/a.md".into(),
                    grade: 3,
                },
                RelevantDoc {
                    doc: "docs/b.md".into(),
                    grade: 2,
                },
            ],
            tags: vec![],
        };
        let hits = [
            "/x/docs/b.md".to_string(),
            "/x/other.md".to_string(),
            "/x/docs/a.md".to_string(),
            "/x/docs/b.md#att:1".to_string(), // attachment child still matches parent key? no—
        ];
        // note: att path ends_with "docs/b.md" is false; uniq path contains? "docs/b.md#att:1" ends_with "docs/b.md" → false. attachment children won't match; acceptable (rare).
        let m = match_hits(hits.iter().map(|s| s.as_str()), &q);
        assert_eq!(m.len(), 2);
        assert_eq!(m[0], ("docs/b.md".to_string(), 2, 0));
        assert_eq!(m[1], ("docs/a.md".to_string(), 3, 2));
    }
}
