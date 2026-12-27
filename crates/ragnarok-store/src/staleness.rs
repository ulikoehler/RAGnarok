//! Unified index-staleness framework (R4.1, epic R4 / issue #35).
//!
//! Every index-time policy that can drift after documents were written
//! is classified here in ONE place, consumed by two surfaces:
//!
//! * `GET /api/v1/admin/staleness` — operator visibility;
//! * `POST /api/v1/admin/reindex {"onlyStale": true}` — the reindex
//!   set is exactly the union of stale dimensions.
//!
//! Dimensions:
//!
//! * **embedder** — per-document `metadata["embedder"]` stamp vs the
//!   live backend name (pre-existing mechanism, routed through here).
//! * **bm25** — global: `runtime_settings["bm25_flavor_active"]` vs
//!   `[retrieval.bm25] flavor`. Points carry only one lexical
//!   representation, so a mismatch is boot-fatal (engine refuses to
//!   open) — the dimension exists for report completeness and for the
//!   CLI/tests that build a probe without booting the server.
//! * **multivec** — per-document `metadata["mv_fp"]` stamp (the R2.6
//!   `MultivecConfig::index_fingerprint`) vs the live fingerprint.
//!   Documents written before stamping have no `mv_fp`: they count as
//!   stale only when the live policy expects token rows the document
//!   lacks (`chunks.colbert_rows` all NULL). A legacy document that
//!   already carries rows is treated as fresh — corpus-level policy
//!   drift for those is covered by the global fingerprint warning.
//! * **dedup** — per-document `metadata["dedup.fp"]` stamp
//!   (`EmailDedupConfig::index_fingerprint`, #66) vs the live policy:
//!   scheme, enable/disable switch, quote-depth/size gates and
//!   inline-context settings. Legacy documents stamped only with
//!   `dedup.scheme` fall back to scheme + default-policy comparison.

use ragnarok_core::config::EmailDedupConfig;
use ragnarok_core::{DocType, DocumentId, DocumentRecord};
use serde::Serialize;

/// `documents.metadata` key carrying the multivec index-policy
/// fingerprint the document was written under (R4.1).
pub const MV_FP_META_KEY: &str = "mv_fp";

/// `documents.metadata` key the dedup pipeline stamps with the registry
/// scheme it ran under (R3.3 contract — wired when dedup lands).
pub const DEDUP_SCHEME_META_KEY: &str = "dedup.scheme";

/// `documents.metadata` key carrying the full dedup index-policy
/// fingerprint (`EmailDedupConfig::index_fingerprint`, #66).
pub const DEDUP_FP_META_KEY: &str = "dedup.fp";

/// `documents.metadata` key written by migration v7 (#62 upgrade
/// path): `"0"` marks a pre-v6 dedup carrier whose chunks have no
/// `lex_text` — its masked lexical input cannot be reconstructed, so
/// BM25 stats/refresh would keep tokenizing display text. `only_stale`
/// reindex regenerates `lex_text`; `upsert_document` replaces metadata
/// wholesale so the stamp clears on rewrite. Absent = current.
pub const LEX_INPUT_V_META_KEY: &str = "lex_input_v";
/// Marker value for [`LEX_INPUT_V_META_KEY`] — lexical input predates
/// `chunks.lex_text` (schema v6).
pub const LEX_INPUT_V_STALE: &str = "0";

/// Live index-policy snapshot the staleness classification compares
/// document stamps against. Built once per report by the engine.
#[derive(Clone)]
pub struct StalenessProbe {
    /// Live embedder name (`SearchEngine::embedder_name`).
    pub embedder: String,
    /// Live `[multivec]` index-policy fingerprint.
    pub multivec_fp: String,
    /// Per-doc-type enablement lookup (`MultivecConfig::enabled_for`)
    /// Boxed to keep the probe cheap to clone.
    pub multivec_enabled_for: std::sync::Arc<dyn Fn(DocType) -> bool + Send + Sync>,
    /// Live BM25 flavor name (`"sparse"`/`"fulltext"`).
    pub bm25_flavor: String,
    /// Flavor recorded in `runtime_settings` at first open, if any.
    pub bm25_flavor_active: Option<String>,
    /// Dedup probe — `None` while the dedup pipeline (R3.3) is not
    /// wired into the unified framework.
    pub dedup: Option<DedupProbe>,
}

impl std::fmt::Debug for StalenessProbe {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StalenessProbe")
            .field("embedder", &self.embedder)
            .field("multivec_fp", &self.multivec_fp)
            .field("bm25_flavor", &self.bm25_flavor)
            .field("bm25_flavor_active", &self.bm25_flavor_active)
            .field("dedup", &self.dedup)
            .finish_non_exhaustive()
    }
}

/// Dedup-dimension inputs (R3.3/#66).
#[derive(Debug, Clone)]
pub struct DedupProbe {
    /// `[email_dedup] enabled`.
    pub enabled: bool,
    /// Active registry scheme (e.g. `"dedup_v1"`).
    pub scheme: String,
    /// Full live policy fingerprint (`EmailDedupConfig::index_fingerprint`).
    pub fingerprint: String,
}

/// Which staleness dimensions flag one document.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum StaleDimension {
    Embedder,
    Bm25,
    Multivec,
    Dedup,
}

impl StaleDimension {
    pub const ALL: [StaleDimension; 4] = [
        StaleDimension::Embedder,
        StaleDimension::Bm25,
        StaleDimension::Multivec,
        StaleDimension::Dedup,
    ];
}

/// Per-document staleness verdict.
#[derive(Debug, Clone, Serialize)]
pub struct StaleDoc {
    pub id: DocumentId,
    pub path: String,
    pub doc_type: DocType,
    pub dimensions: Vec<StaleDimension>,
}

impl StaleDoc {
    pub fn is_stale(&self) -> bool {
        !self.dimensions.is_empty()
    }
}

/// Corpus-wide staleness report — the shape behind
/// `GET /api/v1/admin/staleness` and the `only_stale` reindex filter.
#[derive(Debug, Clone, Default, Serialize)]
pub struct StalenessReport {
    /// Total documents scanned.
    pub total: u64,
    pub stale_by_embedder: u64,
    pub stale_by_bm25: u64,
    pub stale_by_multivec: u64,
    pub stale_by_dedup: u64,
    /// Documents stale in ≥1 dimension (the `only_stale` reindex set).
    pub stale_docs: u64,
    /// Per-document breakdown, sorted by path. Capped by the caller
    /// surface if needed — the store returns everything.
    pub docs: Vec<StaleDoc>,
}

/// Classify one document against the live probe. `has_mv_rows` reports
/// whether any of the document's chunks carry `colbert_rows` (the
/// legacy-multivec signal for unstamped documents).
pub fn classify(
    doc: &DocumentRecord,
    has_mv_rows: bool,
    probe: &StalenessProbe,
) -> Vec<StaleDimension> {
    let mut dims = Vec::new();
    if doc.metadata.get("embedder").map(String::as_str) != Some(probe.embedder.as_str()) {
        dims.push(StaleDimension::Embedder);
    }
    // BM25 flavor drift is collection-global: either every document is
    // stale (flavor recorded ≠ live) or none is. Boot normally refuses
    // before this runs; kept for report completeness.
    if probe
        .bm25_flavor_active
        .as_deref()
        .is_some_and(|a| a != probe.bm25_flavor)
    {
        dims.push(StaleDimension::Bm25);
    }
    if (probe.multivec_enabled_for)(doc.doc_type) {
        match doc.metadata.get(MV_FP_META_KEY).map(String::as_str) {
            // Stamped: exact per-policy comparison.
            Some(fp) if fp != probe.multivec_fp => dims.push(StaleDimension::Multivec),
            // Legacy (pre-R4.1) document: no stamp to compare. Stale
            // only when the live policy expects rows it lacks — a doc
            // that already carries rows is covered by the global
            // fingerprint warning instead of a forced reindex.
            None if !has_mv_rows => dims.push(StaleDimension::Multivec),
            _ => {}
        }
    }
    if doc.doc_type == DocType::Email && !doc.path.contains("#att:") {
        // #62 upgrade path (schema v7): a `lex_input_v = "0"` stamp means
        // the doc's chunks predate `lex_text` while it skipped dedup
        // content — its BM25 lexical input is unrecoverable without
        // reindex, independent of the live dedup policy.
        let lex_input_stale =
            doc.metadata.get(LEX_INPUT_V_META_KEY).map(String::as_str) == Some(LEX_INPUT_V_STALE);
        let policy_stale = probe.dedup.as_ref().is_some_and(|d| {
            match doc.metadata.get(DEDUP_FP_META_KEY).map(String::as_str) {
                // current stamp: exact policy comparison — covers every
                // knob plus enable/disable transitions
                Some(fp) => fp != d.fingerprint,
                // legacy doc stamped only with the scheme (pre-#66):
                // it was indexed under the default dedup-on policy.
                // Stale if the scheme changed, dedup is now disabled,
                // or the live policy differs from that legacy default.
                None => match doc.metadata.get(DEDUP_SCHEME_META_KEY).map(String::as_str) {
                    Some(scheme) => {
                        !d.enabled
                            || scheme != d.scheme
                            || d.fingerprint != EmailDedupConfig::default().index_fingerprint()
                    }
                    // completely unstamped: stale when dedup is enabled
                    // (pre-dedup index); consistent when disabled
                    None => d.enabled,
                },
            }
        });
        if lex_input_stale || policy_stale {
            dims.push(StaleDimension::Dedup);
        }
    }
    dims
}

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::Utc;
    use ragnarok_core::{DocumentRecord, SourceId};
    use std::collections::HashMap;

    fn doc(meta: &[(&str, &str)]) -> DocumentRecord {
        DocumentRecord {
            id: DocumentId::new(),
            source_id: SourceId::from("s"),
            path: "/d/eml".into(),
            hash: "h".into(),
            doc_type: DocType::Email,
            size: 1,
            modified: None,
            indexed_at: Utc::now(),
            chunk_count: 1,
            metadata: meta
                .iter()
                .map(|(k, v)| (k.to_string(), v.to_string()))
                .collect::<HashMap<_, _>>(),
        }
    }

    fn probe() -> StalenessProbe {
        StalenessProbe {
            embedder: "onnx-bge-m3".into(),
            multivec_fp: "fp-v2".into(),
            multivec_enabled_for: std::sync::Arc::new(|_| true),
            bm25_flavor: "sparse".into(),
            bm25_flavor_active: Some("sparse".into()),
            dedup: None,
        }
    }

    #[test]
    fn fresh_doc_has_no_dimensions() {
        let d = doc(&[("embedder", "onnx-bge-m3"), (MV_FP_META_KEY, "fp-v2")]);
        assert!(classify(&d, true, &probe()).is_empty());
    }

    #[test]
    fn embedder_mismatch_and_missing_stamp() {
        let p = probe();
        assert_eq!(
            classify(&doc(&[("embedder", "hashing")]), true, &p),
            vec![StaleDimension::Embedder]
        );
        // no stamps at all: unstamped+rowless → embedder AND multivec
        assert_eq!(
            classify(&doc(&[]), false, &p),
            vec![StaleDimension::Embedder, StaleDimension::Multivec]
        );
        // unstamped but carrying rows → embedder only (legacy rule)
        assert_eq!(
            classify(&doc(&[]), true, &p),
            vec![StaleDimension::Embedder]
        );
    }

    #[test]
    fn multivec_stamp_drift() {
        let p = probe();
        let d = doc(&[("embedder", "onnx-bge-m3"), (MV_FP_META_KEY, "fp-v1")]);
        assert_eq!(classify(&d, true, &p), vec![StaleDimension::Multivec]);
        // stamped-current doc with no rows still fresh — the stamp is
        // the policy record; row presence is the legacy fallback only.
        let d2 = doc(&[("embedder", "onnx-bge-m3"), (MV_FP_META_KEY, "fp-v2")]);
        assert!(classify(&d2, false, &p).is_empty());
    }

    #[test]
    fn legacy_doc_rows_decide() {
        let p = probe();
        let d = doc(&[("embedder", "onnx-bge-m3")]);
        assert_eq!(classify(&d, false, &p), vec![StaleDimension::Multivec]);
        assert!(classify(&d, true, &p).is_empty());
    }

    #[test]
    fn multivec_disabled_means_no_multivec_staleness() {
        let mut p = probe();
        p.multivec_enabled_for = std::sync::Arc::new(|_| false);
        let d = doc(&[("embedder", "onnx-bge-m3")]);
        assert!(classify(&d, false, &p).is_empty());
    }

    #[test]
    fn bm25_flavor_drift_flags_every_doc() {
        let mut p = probe();
        p.bm25_flavor_active = Some("fulltext".into());
        let d = doc(&[("embedder", "onnx-bge-m3"), (MV_FP_META_KEY, "fp-v2")]);
        assert_eq!(classify(&d, true, &p), vec![StaleDimension::Bm25]);
        // unset active flavor (fresh index) → no drift
        p.bm25_flavor_active = None;
        assert!(classify(&d, true, &p).is_empty());
    }

    fn dedup_probe(cfg: &EmailDedupConfig) -> DedupProbe {
        DedupProbe {
            enabled: cfg.enabled,
            scheme: ragnarok_core::config::EMAIL_DEDUP_SCHEME.into(),
            fingerprint: cfg.index_fingerprint(),
        }
    }

    fn email_doc(meta: &[(&str, &str)]) -> DocumentRecord {
        let mut d = doc(meta);
        d.path = "/mail/m.eml".into();
        d
    }

    #[test]
    fn dedup_probe_flags_unstamped_email_only() {
        let mut p = probe();
        p.dedup = Some(dedup_probe(&EmailDedupConfig::default()));
        let d = email_doc(&[("embedder", "onnx-bge-m3"), (MV_FP_META_KEY, "fp-v2")]);
        assert_eq!(classify(&d, true, &p), vec![StaleDimension::Dedup]);
        // legacy scheme-only stamp under the default policy is fresh
        let stamped = email_doc(&[
            ("embedder", "onnx-bge-m3"),
            (MV_FP_META_KEY, "fp-v2"),
            (DEDUP_SCHEME_META_KEY, "dedup_v1"),
        ]);
        assert!(classify(&stamped, true, &p).is_empty());
        // current fingerprint stamp is fresh
        let fp = EmailDedupConfig::default().index_fingerprint();
        let current = email_doc(&[
            ("embedder", "onnx-bge-m3"),
            (MV_FP_META_KEY, "fp-v2"),
            (DEDUP_FP_META_KEY, fp.as_str()),
        ]);
        assert!(classify(&current, true, &p).is_empty());
        // attachments never dedup → never stale on this dimension
        let mut att = d.clone();
        att.path = "/m.eml#att:0".into();
        assert!(classify(&att, true, &p).is_empty());
        // non-email docs unaffected
        let mut txt = d.clone();
        txt.doc_type = DocType::Text;
        assert!(classify(&txt, true, &p).is_empty());
        // disabled dedup: unstamped email is consistent (pre-R3),
        // but scheme-stamped or fp-stamped deduped docs are stale
        p.dedup = Some(dedup_probe(&EmailDedupConfig {
            enabled: false,
            ..Default::default()
        }));
        assert!(classify(&d, true, &p).is_empty());
        assert_eq!(classify(&stamped, true, &p), vec![StaleDimension::Dedup]);
        assert_eq!(classify(&current, true, &p), vec![StaleDimension::Dedup]);
    }

    /// #66: every policy knob and both enable/disable transitions move
    /// the dedup staleness verdict.
    #[test]
    fn dedup_fingerprint_transitions_and_knob_changes() {
        let base = EmailDedupConfig::default();
        let base_fp = base.index_fingerprint();
        let stamped = email_doc(&[
            ("embedder", "onnx-bge-m3"),
            (MV_FP_META_KEY, "fp-v2"),
            (DEDUP_FP_META_KEY, base_fp.as_str()),
        ]);
        let mut p = probe();
        p.dedup = Some(dedup_probe(&base));
        assert!(classify(&stamped, true, &p).is_empty());

        // enable → disable: doc indexed with masking, live disabled
        let disabled = EmailDedupConfig {
            enabled: false,
            ..base.clone()
        };
        p.dedup = Some(dedup_probe(&disabled));
        assert_eq!(classify(&stamped, true, &p), vec![StaleDimension::Dedup]);

        // disable → enable: doc stamped while disabled
        let disabled_stamp = email_doc(&[
            ("embedder", "onnx-bge-m3"),
            (MV_FP_META_KEY, "fp-v2"),
            (DEDUP_FP_META_KEY, disabled.index_fingerprint().as_str()),
        ]);
        p.dedup = Some(dedup_probe(&base));
        assert_eq!(
            classify(&disabled_stamp, true, &p),
            vec![StaleDimension::Dedup]
        );
        p.dedup = Some(dedup_probe(&disabled));
        assert!(classify(&disabled_stamp, true, &p).is_empty());

        // knob changes: each must flag a base-stamped doc stale
        for cfg in [
            EmailDedupConfig {
                inline_context: false,
                ..base.clone()
            },
            EmailDedupConfig {
                inline_context_max_chars: 120,
                ..base.clone()
            },
            EmailDedupConfig {
                min_quote_depth: 2,
                ..base.clone()
            },
            EmailDedupConfig {
                max_paragraph_chars: 500,
                ..base.clone()
            },
        ] {
            p.dedup = Some(dedup_probe(&cfg));
            assert_eq!(
                classify(&stamped, true, &p),
                vec![StaleDimension::Dedup],
                "knob change must flag stale: {cfg:?}"
            );
        }

        // legacy scheme-only doc + changed live policy → stale
        let legacy = email_doc(&[
            ("embedder", "onnx-bge-m3"),
            (MV_FP_META_KEY, "fp-v2"),
            (DEDUP_SCHEME_META_KEY, "dedup_v1"),
        ]);
        p.dedup = Some(dedup_probe(&base));
        assert!(classify(&legacy, true, &p).is_empty());
        p.dedup = Some(dedup_probe(&EmailDedupConfig {
            inline_context: false,
            ..base.clone()
        }));
        assert_eq!(classify(&legacy, true, &p), vec![StaleDimension::Dedup]);
    }

    /// #62 upgrade path: migration v7 stamps pre-v6 dedup carriers with
    /// `lex_input_v = "0"` — they are Dedup-stale even when the live
    /// policy fingerprint matches, and fresh again once the stamp is
    /// gone (reindex replaces metadata wholesale).
    #[test]
    fn lex_input_v_marker_flags_pre_v6_carrier() {
        let mut p = probe();
        p.dedup = Some(dedup_probe(&EmailDedupConfig::default()));
        let fp = EmailDedupConfig::default().index_fingerprint();
        // policy-fresh doc + stale lexical-input stamp → still stale
        let marked = email_doc(&[
            ("embedder", "onnx-bge-m3"),
            (MV_FP_META_KEY, "fp-v2"),
            (DEDUP_FP_META_KEY, fp.as_str()),
            (LEX_INPUT_V_META_KEY, LEX_INPUT_V_STALE),
        ]);
        assert_eq!(classify(&marked, true, &p), vec![StaleDimension::Dedup]);
        // same doc without the stamp → fresh
        let unmarked = email_doc(&[
            ("embedder", "onnx-bge-m3"),
            (MV_FP_META_KEY, "fp-v2"),
            (DEDUP_FP_META_KEY, fp.as_str()),
        ]);
        assert!(classify(&unmarked, true, &p).is_empty());
        // marker on a non-email doc is ignored (only dedup carriers get it)
        let mut txt = marked.clone();
        txt.doc_type = DocType::Text;
        assert!(classify(&txt, true, &p).is_empty());
        // marker fires even with no dedup probe configured
        p.dedup = None;
        assert_eq!(classify(&marked, true, &p), vec![StaleDimension::Dedup]);
    }
}
