//! Scope resolution: expression → concrete document set.
//!
//! Two layers compose into a [`Permitted`]:
//!
//! * **user scope** — the union of a user's `allow` grants minus the
//!   union of their `deny` grants (each grant points at a stored filter;
//!   the filter's own include/exclude form its matcher). No allow grants
//!   means unrestricted base; admins always resolve to `Permitted::all()`.
//! * **request scope** — an ad-hoc [`ScopeFilter`] the caller sends (or
//!   resolves from a stored filter id); it can only *narrow*, never widen.
//!
//! Resolution scans `documents` once via `doc_scope_rows`
//! and compiles every glob exactly once — a 100k-row scan with a handful
//! of predicates is a few ms.

use ragnarok_core::scope::{CompiledFilter, Permitted, ScopeFilter};
use ragnarok_core::{Error, Result};
use std::collections::HashSet;

use crate::MetadataStore;

/// Resolve an ad-hoc `ScopeFilter` against the archive: docs matching
/// `include AND NOT exclude` become the whitelist; if the filter has no
/// include at all the base stays unrestricted (exclude → blacklist).
pub async fn resolve_permitted(meta: &MetadataStore, filter: &ScopeFilter) -> Result<Permitted> {
    if filter.is_unrestricted() {
        return Ok(Permitted::all());
    }
    let compiled = filter
        .compile()
        .map_err(|e| Error::Config(format!("bad scope filter: {e}")))?;
    resolve_compiled(meta, &compiled, filter.include.is_some()).await
}

/// One compiled filter over the doc table.
async fn resolve_compiled(
    meta: &MetadataStore,
    compiled: &CompiledFilter,
    whitelist: bool,
) -> Result<Permitted> {
    let rows = meta.doc_scope_rows().await?;
    let mut allow = whitelist.then(HashSet::new);
    let mut deny = HashSet::new();
    for d in &rows {
        if compiled.matches(d) {
            if let Some(a) = &mut allow {
                a.insert(d.doc_id.clone());
            }
        } else if whitelist {
            // whitelisting mode: non-matching docs are denied implicitly —
            // the allow set already encodes it; nothing to record.
        } else {
            deny.insert(d.doc_id.clone());
        }
    }
    // In whitelist mode the include-set is authoritative; `deny` stays
    // empty because non-matching docs simply aren't in `allow`.
    Ok(Permitted { allow, deny })
}

/// Assemble a user's effective scope from their grants.
///
/// `allowed(doc) = (noAllows || any(allow_filter.matches(doc)))
///                && !any(deny_filter.matches(doc))`
pub async fn user_permitted(
    meta: &MetadataStore,
    user_id: &str,
    is_admin: bool,
) -> Result<Permitted> {
    if is_admin {
        return Ok(Permitted::all());
    }
    let grants = meta.grants_for_user(user_id).await?;
    if grants.is_empty() {
        return Ok(Permitted::all());
    }
    let mut allow_ids = Vec::new();
    let mut deny_ids = Vec::new();
    for (fid, mode) in grants {
        if mode == "allow" {
            allow_ids.push(fid);
        } else {
            deny_ids.push(fid);
        }
    }
    let load = |ids: Vec<String>| async move {
        meta.filters_by_ids(&ids)
            .await?
            .iter()
            .map(|f| {
                let parsed = ScopeFilter::from_value(
                    &serde_json::from_str(&f.expr)
                        .map_err(|e| Error::Config(format!("filter '{}': {e}", f.name)))?,
                )?;
                parsed.compile()
            })
            .collect::<Result<Vec<_>>>()
    };
    let allow_filters = load(allow_ids).await?;
    let deny_filters = load(deny_ids).await?;

    let rows = meta.doc_scope_rows().await?;
    let mut allow = (!allow_filters.is_empty()).then(HashSet::new);
    let mut deny = HashSet::new();
    for d in &rows {
        let any_deny = deny_filters.iter().any(|f| f.matches(d));
        if any_deny {
            deny.insert(d.doc_id.clone());
            continue;
        }
        if let Some(a) = &mut allow {
            if allow_filters.iter().any(|f| f.matches(d)) {
                a.insert(d.doc_id.clone());
            }
        }
    }
    Ok(Permitted { allow, deny })
}

/// Docs a user may list/read — `Permitted` in evaluation form for
/// `list_documents`/`read_document` paths.
impl MetadataStore {
    /// Convenience: resolve the effective scope for `(user, request)`
    /// pairs — request may carry a `filterId` or an inline expression.
    pub async fn effective_scope(
        &self,
        user_id: &str,
        is_admin: bool,
        request: Option<&ScopeFilter>,
    ) -> Result<Permitted> {
        let base = user_permitted(self, user_id, is_admin).await?;
        match request {
            Some(f) if !f.is_unrestricted() => Ok(base.combine(&resolve_permitted(self, f).await?)),
            _ => Ok(base),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ragnarok_core::{DocType, DocumentId, DocumentRecord, SourceConfig, SourceId};
    use serde_json::json;
    use std::collections::HashMap;

    async fn db() -> (ragnarok_testsupport::PgTestDb, MetadataStore) {
        let t = ragnarok_testsupport::postgres()
            .await
            .database("scope")
            .await
            .unwrap();
        let m = MetadataStore::connect(t.url(), 4).await.unwrap();
        (t, m)
    }

    async fn doc(
        db: &MetadataStore,
        src: &SourceId,
        path: &str,
        dt: DocType,
        meta: &[(&str, &str)],
    ) -> DocumentId {
        let m: HashMap<String, String> = meta
            .iter()
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect();
        let rec = DocumentRecord {
            id: ragnarok_core::document_id(src, path),
            source_id: src.clone(),
            path: path.to_owned(),
            hash: "h".into(),
            doc_type: dt,
            size: 1,
            modified: None,
            indexed_at: chrono::Utc::now(),
            chunk_count: 0,
            metadata: m,
        };
        db.upsert_document(&rec).await.unwrap();
        rec.id
    }

    async fn src_fs(db: &MetadataStore, id: &str, path: &str) -> SourceId {
        let src = ragnarok_core::Source::new(
            id.to_string(),
            SourceConfig::FileSystem {
                path: std::path::PathBuf::from(path),
                recursive: true,
                include: vec![],
                exclude: vec![],
                watch: false,
            },
        );
        let sid = src.id.clone();
        db.upsert_source(&src).await.unwrap();
        sid
    }

    #[tokio::test]
    async fn resolve_path_and_email_scopes() {
        let (_t, db) = db().await;
        let s = src_fs(&db, "docs", "/srv/docs").await;
        let a = doc(&db, &s, "/srv/docs/reports/r1.pdf", DocType::Pdf, &[]).await;
        let b = doc(
            &db,
            &s,
            "imap://INBOX/7.eml",
            DocType::Email,
            &[("subject", "Hi")],
        )
        .await;

        let f = ScopeFilter::from_value(&json!({"path": "/srv/docs/**"})).unwrap();
        let p = resolve_permitted(&db, &f).await.unwrap();
        assert!(p.allows(&a.to_string()) && !p.allows(&b.to_string()));

        let f = ScopeFilter::from_value(&json!({"emailFolder": "INBOX"})).unwrap();
        let p = resolve_permitted(&db, &f).await.unwrap();
        assert!(!p.allows(&a.to_string()) && p.allows(&b.to_string()));
    }

    #[tokio::test]
    async fn exclude_without_include_blacklists() {
        let (_t, db) = db().await;
        let s = src_fs(&db, "docs", "/srv/docs").await;
        let a = doc(&db, &s, "/srv/docs/keep.txt", DocType::Text, &[]).await;
        let b = doc(&db, &s, "/srv/docs/tmp/x.txt", DocType::Text, &[]).await;
        let f = ScopeFilter::from_value(&json!({
            "exclude": {"path": "**/tmp/**"}
        }))
        .unwrap();
        let p = resolve_permitted(&db, &f).await.unwrap();
        assert!(p.allow.is_none(), "blacklist must not become a whitelist");
        assert!(p.allows(&a.to_string()) && !p.allows(&b.to_string()));
    }

    #[tokio::test]
    async fn user_grants_compose_allow_and_deny() {
        let (_t, db) = db().await;
        let s = src_fs(&db, "docs", "/srv/docs").await;
        let public = doc(&db, &s, "/srv/docs/public/a.txt", DocType::Text, &[]).await;
        let secret = doc(&db, &s, "/srv/docs/secret/b.txt", DocType::Text, &[]).await;
        let secret2 = doc(&db, &s, "/srv/docs/public/secret2.txt", DocType::Text, &[]).await;

        // allow-filter: everything under /public/** ; deny-filter: *secret*
        db.create_user("u1", "u", "h", "user").await.unwrap();
        let fa = uuid::Uuid::new_v4().to_string();
        db.create_filter(
            &fa,
            "nur-public",
            Some("u1"),
            &json!({"include": {"path": "/srv/docs/public/**"}}).to_string(),
        )
        .await
        .unwrap();
        let fd = uuid::Uuid::new_v4().to_string();
        db.create_filter(
            &fd,
            "kein-secret",
            Some("u1"),
            &json!({"include": {"path": "**secret**"}}).to_string(),
        )
        .await
        .unwrap();
        db.set_grants("u1", &[(fa.clone(), "allow".into()), (fd, "deny".into())])
            .await
            .unwrap();

        let p = user_permitted(&db, "u1", false).await.unwrap();
        assert!(p.allows(&public.to_string()));
        assert!(!p.allows(&secret.to_string()), "not in allow scope");
        assert!(!p.allows(&secret2.to_string()), "deny wins over allow");

        // admin unrestricted; no grants → unrestricted
        assert!(user_permitted(&db, "u1", true)
            .await
            .unwrap()
            .is_unrestricted());
        db.set_grants("u1", &[]).await.unwrap();
        assert!(user_permitted(&db, "u1", false)
            .await
            .unwrap()
            .is_unrestricted());
    }

    #[tokio::test]
    async fn effective_scope_intersects_request_with_grants() {
        let (_t, db) = db().await;
        let s = src_fs(&db, "docs", "/srv/docs").await;
        let in_scope = doc(&db, &s, "/srv/docs/public/a.pdf", DocType::Pdf, &[]).await;
        let right_type_out = doc(&db, &s, "/srv/docs/private/b.pdf", DocType::Pdf, &[]).await;
        let wrong_type_in = doc(&db, &s, "/srv/docs/public/c.txt", DocType::Text, &[]).await;

        db.create_user("u1", "u", "h", "user").await.unwrap();
        let fa = uuid::Uuid::new_v4().to_string();
        db.create_filter(
            &fa,
            "public",
            Some("u1"),
            &json!({"include": {"path": "/srv/docs/public/**"}}).to_string(),
        )
        .await
        .unwrap();
        db.set_grants("u1", &[(fa, "allow".into())]).await.unwrap();

        // request narrows to pdf only — inside grant stays visible
        let req = ScopeFilter::from_value(&json!({"docTypes": ["pdf"]})).unwrap();
        let p = db.effective_scope("u1", false, Some(&req)).await.unwrap();
        assert!(p.allows(&in_scope.to_string()));
        assert!(!p.allows(&right_type_out.to_string()), "outside grant");
        assert!(!p.allows(&wrong_type_in.to_string()), "outside request");
    }

    #[tokio::test]
    async fn filter_crud_and_visibility() {
        let (_t, db) = db().await;
        db.create_user("u1", "u", "h", "user").await.unwrap();
        db.create_user("u2", "v", "h", "user").await.unwrap();
        let f = uuid::Uuid::new_v4().to_string();
        db.create_filter(&f, "f1", Some("u1"), "{}").await.unwrap();
        assert_eq!(db.filters_for_user(Some("u1")).await.unwrap().len(), 1);
        assert_eq!(db.filters_for_user(Some("u2")).await.unwrap().len(), 0);
        db.set_grants("u2", &[(f.clone(), "allow".into())])
            .await
            .unwrap();
        assert_eq!(db.filters_for_user(Some("u2")).await.unwrap().len(), 1);
        assert_eq!(db.filters_for_user(None).await.unwrap().len(), 1);
        db.update_filter(&f, "f1b", "{\"x\":1}").await.unwrap();
        assert_eq!(db.get_filter(&f).await.unwrap().unwrap().name, "f1b");
        db.delete_filter(&f).await.unwrap();
        assert!(db.get_filter(&f).await.unwrap().is_none());
        // grant rows die with the filter (FK cascade)
        assert!(db.grants_for_user("u2").await.unwrap().is_empty());
    }
}
