//! Shared, spawnable Qdrant server for tests.
//!
//! One qdrant instance per test binary (lazily initialized), isolated
//! per test via uniquely-named collections. The server binary is
//! downloaded once from GitHub releases into the cache dir
//! (`~/.cache/ragnarok-testsupport/qdrant-<version>/`); overridable
//! via `RAGNAROK_TEST_QDRANT_URL` / `RAGNAROK_TEST_EXTERNAL`.

use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::Arc;
use std::time::Duration;

use tokio::sync::OnceCell;

use crate::reaper;

/// Qdrant version used for tests — MUST match the version pinned in
/// docker-compose (see S6) and the boot minimum check.
pub const QDRANT_VERSION: &str = "v1.21.0";

static INSTANCE: OnceCell<TestQdrant> = OnceCell::const_new();

/// Returns the process-wide shared qdrant instance, spawning it on
/// first use. Safe to call from any `#[tokio::test]`.
pub async fn qdrant() -> &'static TestQdrant {
    INSTANCE
        .get_or_init(|| async {
            TestQdrant::spawn()
                .await
                .expect("qdrant harness init failed")
        })
        .await
}

pub struct TestQdrant {
    inner: Arc<TestQdrantInner>,
}

struct TestQdrantInner {
    rest_url: String,
    grpc_url: String,
    /// Spawned child process (None in external mode).
    _child: Option<Child>,
    /// Temp storage dir kept alive for the process lifetime.
    _storage_dir: Option<tempfile::TempDir>,
    http: reqwest::Client,
}

impl TestQdrant {
    async fn spawn() -> anyhow::Result<Self> {
        if let Some(cfg) = external_qdrant() {
            tracing::info!(rest = %cfg.rest_url, "testsupport: using external qdrant");
            return Ok(Self {
                inner: Arc::new(TestQdrantInner {
                    rest_url: cfg.rest_url,
                    grpc_url: cfg.grpc_url.unwrap_or_default(),
                    _child: None,
                    _storage_dir: None,
                    http: reqwest::Client::new(),
                }),
            });
        }

        let cache = cache_dir().join(format!("qdrant-{QDRANT_VERSION}"));
        let binary = ensure_binary(&cache).await?;
        let pidfile = cache_dir().join("qdrant-pids");
        reaper::sweep_stale(&pidfile);

        let storage_dir = tempfile::tempdir()?;
        let (http_port, grpc_port) = free_ports()?;
        let rest_url = format!("http://127.0.0.1:{http_port}");
        let grpc_url = format!("http://127.0.0.1:{grpc_port}");

        let log_path = storage_dir.path().join("qdrant.log");
        let log = std::fs::File::create(&log_path)?;

        let mut cmd = Command::new(&binary);
        cmd.arg("--disable-telemetry")
            .env("QDRANT__STORAGE__STORAGE_PATH", storage_dir.path())
            .env("QDRANT__SERVICE__HTTP_PORT", http_port.to_string())
            .env("QDRANT__SERVICE__GRPC_PORT", grpc_port.to_string())
            .env("QDRANT__SERVICE__ENABLE_TLS", "false")
            .stdin(Stdio::null())
            .stdout(Stdio::from(log.try_clone()?))
            .stderr(Stdio::from(log));
        // NOTE: no PR_SET_PDEATHSIG here — it fires on the death of the
        // *creating thread*, and #[tokio::test] runtimes are per-test
        // current_thread runtimes whose threads exit while sibling tests
        // still need the server. Process-level cleanup is the reaper's
        // job (atexit + pidfile sweep).
        let child = cmd.spawn()?;
        let pid = child.id() as i32;
        reaper::track(pid);
        reaper::record_pidfile(&pidfile, pid);

        let inner = TestQdrantInner {
            rest_url: rest_url.clone(),
            grpc_url,
            _child: Some(child),
            _storage_dir: Some(storage_dir),
            http: reqwest::Client::new(),
        };
        let tq = Self {
            inner: Arc::new(inner),
        };

        // Wait for readiness (15 s budget).
        tq.wait_ready(Duration::from_secs(15)).await?;
        tracing::info!(rest = %rest_url, "testsupport: qdrant ready");
        Ok(tq)
    }

    /// REST base URL, e.g. `http://127.0.0.1:6333`.
    pub fn rest_url(&self) -> &str {
        &self.inner.rest_url
    }

    /// gRPC base URL (same host:port family as REST; qdrant-client
    /// takes it as-is). Empty string in external mode when not provided.
    pub fn grpc_url(&self) -> &str {
        &self.inner.grpc_url
    }

    /// Reserves an isolated collection name WITHOUT creating it — for
    /// tests whose subject creates/configures the collection itself
    /// (e.g. `VectorEngine::open`, which needs the production dense-only
    /// layout, not the size-8 placeholder [`Self::collection`] makes).
    /// Drop still deletes the collection.
    pub fn reserve(&self, prefix: &str) -> QdrantTestCollection {
        QdrantTestCollection {
            name: format!(
                "test_{}_{}",
                sanitize(prefix),
                &uuid::Uuid::new_v4().simple().to_string()[..12]
            ),
            inner: Arc::clone(&self.inner),
        }
    }

    /// Creates an isolated collection for one test. The returned guard
    /// deletes the collection on drop.
    pub async fn collection(&self, prefix: &str) -> anyhow::Result<QdrantTestCollection> {
        let col = self.reserve(prefix);
        self.ensure_collection(&col.name).await?;
        Ok(col)
    }

    /// Creates a collection if absent (idempotent) — for tests that
    /// manage their own collection lifecycle.
    pub async fn ensure_collection(&self, name: &str) -> anyhow::Result<()> {
        let url = format!("{}/collections/{}", self.inner.rest_url, name);
        let resp = self
            .inner
            .http
            .put(&url)
            .json(&serde_json::json!({
                "vectors": { "size": 8, "distance": "Cosine" }
            }))
            .send()
            .await?;
        // 200 = created; error "already exists" is fine — treat any
        // non-5xx as success and let callers configure properly.
        if resp.status().is_server_error() {
            anyhow::bail!("qdrant create collection failed: {}", resp.status());
        }
        Ok(())
    }

    async fn wait_ready(&self, timeout: Duration) -> anyhow::Result<()> {
        let deadline = std::time::Instant::now() + timeout;
        let url = format!("{}/healthz", self.inner.rest_url);
        loop {
            match self.inner.http.get(&url).send().await {
                Ok(resp) if resp.status().is_success() => return Ok(()),
                _ if std::time::Instant::now() < deadline => {
                    tokio::time::sleep(Duration::from_millis(200)).await;
                }
                _ => anyhow::bail!(
                    "qdrant did not become ready within {:?} at {}",
                    timeout,
                    self.inner.rest_url
                ),
            }
        }
    }
}

/// A per-test isolated qdrant collection. Drop deletes it.
pub struct QdrantTestCollection {
    name: String,
    inner: Arc<TestQdrantInner>,
}

impl QdrantTestCollection {
    /// Collection name.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// REST base URL of the server hosting this collection.
    pub fn rest_url(&self) -> &str {
        &self.inner.rest_url
    }

    /// gRPC base URL of the server hosting this collection.
    pub fn grpc_url(&self) -> &str {
        &self.inner.grpc_url
    }

    /// Full REST path prefix for this collection.
    pub fn collection_url(&self) -> String {
        format!("{}/collections/{}", self.inner.rest_url, self.name)
    }

    /// Explicit cleanup (Drop also does this, fire-and-forget).
    pub async fn close(self) -> anyhow::Result<()> {
        let name = self.name.clone();
        let inner = Arc::clone(&self.inner);
        std::mem::forget(self);
        delete_collection(&inner, &name).await
    }
}

async fn delete_collection(inner: &TestQdrantInner, name: &str) -> anyhow::Result<()> {
    let url = format!("{}/collections/{}", inner.rest_url, name);
    let _ = inner.http.delete(&url).send().await;
    Ok(())
}

impl Drop for QdrantTestCollection {
    fn drop(&mut self) {
        let name = self.name.clone();
        let inner = Arc::clone(&self.inner);
        if let Ok(handle) = tokio::runtime::Handle::try_current() {
            handle.spawn(async move {
                let _ = delete_collection(&inner, &name).await;
            });
        }
    }
}

fn sanitize(prefix: &str) -> String {
    let s: String = prefix
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() {
                c.to_ascii_lowercase()
            } else {
                '_'
            }
        })
        .collect();
    let s = s.trim_matches('_');
    s.chars().take(40).collect() // qdrant collection names: alnum, _, -
}

fn cache_dir() -> PathBuf {
    if let Ok(dir) = std::env::var("RAGNAROK_TEST_CACHE") {
        return PathBuf::from(dir);
    }
    let home = std::env::var("HOME")
        .unwrap_or_else(|_| std::env::temp_dir().to_string_lossy().into_owned());
    PathBuf::from(home)
        .join(".cache")
        .join("ragnarok-testsupport")
}

fn free_ports() -> anyhow::Result<(u16, u16)> {
    let l1 = std::net::TcpListener::bind("127.0.0.1:0")?;
    let p1 = l1.local_addr()?.port();
    drop(l1);
    let l2 = std::net::TcpListener::bind("127.0.0.1:0")?;
    let p2 = l2.local_addr()?.port();
    drop(l2);
    Ok((p1, p2))
}

struct ExternalQdrant {
    rest_url: String,
    grpc_url: Option<String>,
}

fn external_qdrant() -> Option<ExternalQdrant> {
    if let Ok(url) = std::env::var("RAGNAROK_TEST_QDRANT_URL") {
        let grpc = std::env::var("RAGNAROK_TEST_QDRANT_GRPC_URL").ok();
        return Some(ExternalQdrant {
            rest_url: url,
            grpc_url: grpc,
        });
    }
    if let Ok(combined) = std::env::var("RAGNAROK_TEST_EXTERNAL") {
        // format: postgres://...,http://rest[,http://grpc]
        let parts: Vec<&str> = combined.split(',').collect();
        if parts.len() >= 2 {
            return Some(ExternalQdrant {
                rest_url: parts[1].to_string(),
                grpc_url: parts.get(2).map(|s| s.to_string()),
            });
        }
    }
    None
}

/// Ensures the qdrant binary exists in `dir`, downloading the pinned
/// release asset on first use. Returns the binary path.
async fn ensure_binary(dir: &Path) -> anyhow::Result<PathBuf> {
    let binary = dir.join("qdrant");
    if binary.exists() {
        return Ok(binary);
    }
    std::fs::create_dir_all(dir)?;

    let asset = match (std::env::consts::OS, std::env::consts::ARCH) {
        ("linux", "x86_64") => "qdrant-x86_64-unknown-linux-musl.tar.gz",
        ("linux", "aarch64") => "qdrant-aarch64-unknown-linux-musl.tar.gz",
        ("macos", "x86_64") => "qdrant-x86_64-apple-darwin.tar.gz",
        _ => anyhow::bail!(
            "no prebuilt qdrant binary for {}/{} — set RAGNAROK_TEST_QDRANT_URL \
             to an external instance instead",
            std::env::consts::OS,
            std::env::consts::ARCH
        ),
    };
    let url =
        format!("https://github.com/qdrant/qdrant/releases/download/{QDRANT_VERSION}/{asset}");
    tracing::info!(%url, "testsupport: downloading qdrant binary");

    let resp = reqwest::get(&url).await?;
    if !resp.status().is_success() {
        anyhow::bail!("qdrant download failed: HTTP {}", resp.status());
    }
    let bytes = resp.bytes().await?;
    let tgz = dir.join("qdrant.tar.gz");
    std::fs::write(&tgz, &bytes)?;

    // Extract with the system tar (tar.gz is not worth a pure-rust dep).
    let status = Command::new("tar")
        .args(["xzf"])
        .arg(&tgz)
        .arg("-C")
        .arg(dir)
        .status()?;
    if !status.success() {
        anyhow::bail!("tar extract of qdrant archive failed");
    }
    let _ = std::fs::remove_file(&tgz);

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mut perms = std::fs::metadata(&binary)?.permissions();
        perms.set_mode(0o755);
        std::fs::set_permissions(&binary, perms)?;
    }
    Ok(binary)
}
