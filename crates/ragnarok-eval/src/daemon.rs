//! `--target http` — drive an already-running ragnarok daemon purely
//! over its HTTP API. Mandatory mode: the v1 baseline (R0.4) runs on the
//! pre-redesign binary, which has no postgres/qdrant-server backends and
//! can never run in-process.
//!
//! Flow: login (or bearer token) → delete any previous eval sources
//! (cascades their documents) → register maildir + fs sources → poll
//! `GET /api/v1/sources` until both are idle → `POST /api/v1/search`
//! per golden query → same scoring as the in-process target.

use crate::golden::{self, GoldenQuery};
use crate::score;
use crate::{CorpusInfo, RunArtifact, SearchTuning};
use anyhow::{bail, Context, Result};
use reqwest::Client;
use serde::Deserialize;
use serde_json::{json, Value};
use std::path::PathBuf;
use std::time::{Duration, Instant};

const MAIL_SOURCE: &str = "ragnarok-eval-mail";
const DOCS_SOURCE: &str = "ragnarok-eval-docs";
/// Upper bound for ingestion polling — the ci corpus ingests in well
/// under a minute on modest hardware; full profile gets more headroom.
const INGEST_TIMEOUT: Duration = Duration::from_secs(600);
const POLL_INTERVAL: Duration = Duration::from_secs(2);

/// Auth for the daemon: either a ready bearer token (session or
/// `ragk_…` API key) or username+password for `POST /auth/login`.
#[derive(Debug, Clone)]
pub enum DaemonAuth {
    Token(String),
    Login { username: String, password: String },
}

pub struct DaemonRun {
    pub base_url: String,
    pub auth: DaemonAuth,
    pub corpus_dir: PathBuf,
    pub golden_path: PathBuf,
    pub label: String,
    pub tuning: SearchTuning,
}

#[derive(Debug, Deserialize)]
struct SourceWithState {
    id: String,
    name: String,
    state: SourceState,
}

#[derive(Debug, Deserialize)]
struct SourceState {
    status: String,
    #[serde(default)]
    files_indexed: u64,
    #[serde(default)]
    files_total: u64,
}

#[derive(Debug, Deserialize)]
struct LoginOut {
    token: String,
}

struct Daemon {
    http: Client,
    base: String,
    token: String,
}

impl Daemon {
    async fn connect(run: &DaemonRun) -> Result<Self> {
        let http = Client::builder()
            .timeout(Duration::from_secs(120))
            .build()?;
        let token = match &run.auth {
            DaemonAuth::Token(t) => t.clone(),
            DaemonAuth::Login { username, password } => {
                let res: LoginOut = http
                    .post(format!("{}/api/v1/auth/login", run.base_url))
                    .json(&json!({ "username": username, "password": password }))
                    .send()
                    .await
                    .context("login request failed")?
                    .error_for_status()
                    .context("login rejected")?
                    .json()
                    .await
                    .context("login response parse")?;
                res.token
            }
        };
        Ok(Self {
            http,
            base: run.base_url.trim_end_matches('/').to_string(),
            token,
        })
    }

    fn req(&self, method: reqwest::Method, path: &str) -> reqwest::RequestBuilder {
        self.http
            .request(method, format!("{}{}", self.base, path))
            .bearer_auth(&self.token)
    }

    async fn sources(&self) -> Result<Vec<SourceWithState>> {
        Ok(self
            .req(reqwest::Method::GET, "/api/v1/sources")
            .send()
            .await?
            .error_for_status()?
            .json()
            .await?)
    }

    /// Delete eval sources from previous runs so re-runs start clean —
    /// `DELETE /sources/{id}` cascades the source's documents.
    async fn reset_sources(&self) -> Result<()> {
        for s in self.sources().await? {
            if s.name == MAIL_SOURCE || s.name == DOCS_SOURCE {
                self.req(
                    reqwest::Method::DELETE,
                    &format!("/api/v1/sources/{}", s.id),
                )
                .send()
                .await?
                .error_for_status()?;
                tracing::info!(source = %s.name, id = %s.id, "eval: removed previous source");
            }
        }
        Ok(())
    }

    async fn add_source(&self, name: &str, config: Value) -> Result<String> {
        let res: Value = self
            .req(reqwest::Method::POST, "/api/v1/sources")
            .json(&json!({ "name": name, "config": config }))
            .send()
            .await?
            .error_for_status()?
            .json()
            .await?;
        Ok(res["id"].as_str().unwrap_or_default().to_string())
    }

    /// Poll until every named source reports `idle` (or `error`).
    async fn wait_idle(&self, names: &[&str]) -> Result<()> {
        let deadline = Instant::now() + INGEST_TIMEOUT;
        loop {
            let sources = self.sources().await?;
            let mut pending = Vec::new();
            for name in names {
                match sources.iter().find(|s| s.name == *name) {
                    Some(s) if s.state.status == "idle" => {}
                    Some(s) if s.state.status == "error" => {
                        bail!("source {name} reported error state")
                    }
                    Some(s) => pending.push(format!(
                        "{name}: {} ({}/{} files)",
                        s.state.status, s.state.files_indexed, s.state.files_total
                    )),
                    None => pending.push(format!("{name}: not registered")),
                }
            }
            if pending.is_empty() {
                return Ok(());
            }
            if Instant::now() > deadline {
                bail!(
                    "ingestion did not finish in {:?}: {}",
                    INGEST_TIMEOUT,
                    pending.join(", ")
                );
            }
            tracing::info!(pending = %pending.join(", "), "eval: waiting for ingestion");
            tokio::time::sleep(POLL_INTERVAL).await;
        }
    }

    /// Returns hit document paths in rank order.
    async fn search(&self, req: &ragnarok_core::SearchRequest) -> Result<Vec<String>> {
        let hits: Vec<Value> = self
            .req(reqwest::Method::POST, "/api/v1/search")
            .json(req)
            .send()
            .await?
            .error_for_status()?
            .json()
            .await?;
        Ok(hits
            .iter()
            .filter_map(|h| h.get("path").and_then(|p| p.as_str()).map(str::to_string))
            .collect())
    }
}

fn corpus_info(corpus_dir: &std::path::Path) -> CorpusInfo {
    let v: Value = std::fs::read_to_string(corpus_dir.join("corpus-truth.json"))
        .ok()
        .and_then(|s| serde_json::from_str(&s).ok())
        .unwrap_or(Value::Null);
    CorpusInfo {
        profile: v
            .get("profile")
            .and_then(|p| p.as_str())
            .map(str::to_string),
        seed: v.get("seed").and_then(|p| p.as_u64()),
    }
}

/// Run the full eval against a live daemon.
pub async fn run(opts: DaemonRun) -> Result<RunArtifact> {
    let golden_queries = golden::load(&opts.golden_path)?;
    let corpus = corpus_info(&opts.corpus_dir);

    let daemon = Daemon::connect(&opts).await?;
    daemon.reset_sources().await?;

    let mail_cfg = json!({
        "type": "maildir",
        "path": opts.corpus_dir.join("maildir"),
        "include_subfolders": true,
        "poll_interval_secs": 3600,
    });
    let docs_cfg = json!({
        "type": "file_system",
        "path": opts.corpus_dir.join("docs"),
        "recursive": true,
        "include": [],
        "exclude": [],
        "watch": false,
    });
    let ingest_start = Instant::now();
    daemon.add_source(MAIL_SOURCE, mail_cfg).await?;
    daemon.add_source(DOCS_SOURCE, docs_cfg).await?;
    daemon.wait_idle(&[MAIL_SOURCE, DOCS_SOURCE]).await?;
    let ingest_ms = ingest_start.elapsed().as_millis() as u64;

    let mut results = Vec::with_capacity(golden_queries.len());
    for q in &golden_queries {
        let mut req = opts.tuning.apply(&q.query);
        req.limit = req.limit.max(20);
        let t = Instant::now();
        let hit_paths = daemon.search(&req).await?;
        let (s, matched) = score_daemon_hits(q, &hit_paths);
        let mut qr = crate::inprocess::to_query_result(q, s, matched);
        qr.latency_ms = Some(t.elapsed().as_secs_f64() * 1e3);
        results.push(qr);
    }

    let mut artifact = RunArtifact::assemble(
        opts.label,
        opts.base_url.clone(),
        corpus,
        opts.tuning.to_json(),
        results,
    );
    artifact.ingest_ms = Some(ingest_ms);
    Ok(artifact)
}

/// Daemon hits arrive as document paths only — dedupe by path (one
/// vpath/fs-path per document).
fn score_daemon_hits(
    q: &GoldenQuery,
    hit_paths: &[String],
) -> (score::QueryScore, Vec<(String, u8, usize)>) {
    let mut seen = std::collections::HashSet::new();
    let paths: Vec<String> = hit_paths
        .iter()
        .filter(|p| seen.insert(p.as_str()))
        .cloned()
        .collect();
    crate::score_hit_paths(q, &paths)
}
