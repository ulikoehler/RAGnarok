//! Shared, spawnable PostgreSQL for tests.
//!
//! One postgres instance per test binary (lazily initialized), isolated
//! per test via `CREATE DATABASE`. Spawned through
//! [`postgresql_embedded`] (real postgres binaries, cached under
//! `~/.cache/ragnarok-testsupport/`); overridable via
//! `RAGNAROK_TEST_PG_URL` / `RAGNAROK_TEST_EXTERNAL` for CI debugging.

use std::sync::Arc;

use tokio::sync::{Mutex, OnceCell};

use crate::reaper;

static INSTANCE: OnceCell<TestPg> = OnceCell::const_new();

/// Returns the process-wide shared postgres instance, spawning it on
/// first use. Safe to call from any `#[tokio::test]`.
pub async fn postgres() -> &'static TestPg {
    INSTANCE
        .get_or_init(|| async { TestPg::spawn().await.expect("postgres harness init failed") })
        .await
}

pub struct TestPg {
    backend: Arc<PgBackend>,
}

enum PgBackend {
    /// Real postgres spawned via postgresql_embedded; `&mut` methods
    /// are serialized through the mutex.
    Spawned {
        pg: Box<Mutex<postgresql_embedded::PostgreSQL>>,
    },
    /// Externally provided server (env override) — per-test databases
    /// are still created/dropped, just over tokio-postgres.
    External { admin_url: String },
}

impl TestPg {
    async fn spawn() -> anyhow::Result<Self> {
        if let Some(url) = external_pg_url() {
            tracing::info!(url = %redact_url(&url), "testsupport: using external postgres");
            return Ok(Self {
                backend: Arc::new(PgBackend::External { admin_url: url }),
            });
        }

        let cache = cache_dir().join("postgres");
        std::fs::create_dir_all(&cache)?;
        let pidfile = cache.join("pids");
        reaper::sweep_stale(&pidfile);

        let settings = postgresql_embedded::SettingsBuilder::new()
            .host("127.0.0.1")
            .port(0) // ephemeral port
            .installation_dir(cache.join("install"))
            .temporary(true) // data dir removed on stop/drop
            .timeout(Some(std::time::Duration::from_secs(120)))
            .build();

        let mut pg = postgresql_embedded::PostgreSQL::new(settings);
        pg.setup().await?;
        pg.start().await?;

        // Record the postmaster pid for crash-sweep / atexit reaping.
        // postmaster.pid line 1 is the pid; the file lives in data_dir.
        if let Ok(pid) = postmaster_pid(&pg).await {
            reaper::track(pid);
            reaper::record_pidfile(&pidfile, pid);
        }

        Ok(Self {
            backend: Arc::new(PgBackend::Spawned {
                pg: Box::new(Mutex::new(pg)),
            }),
        })
    }

    /// Creates an isolated database for one test. The returned guard
    /// deletes the database on drop — or when the test process exits,
    /// whichever comes first.
    pub async fn database(&self, prefix: &str) -> anyhow::Result<PgTestDb> {
        let name = format!(
            "test_{}_{}",
            sanitize(prefix),
            &uuid::Uuid::new_v4().simple().to_string()[..12]
        );
        let url = match &*self.backend {
            PgBackend::Spawned { pg } => {
                let guard = pg.lock().await;
                guard.create_database(&name).await?;
                guard.settings().url(&name)
            }
            PgBackend::External { admin_url } => {
                create_database_sql(admin_url, &name).await?;
                replace_db_name(admin_url, &name)
            }
        };
        Ok(PgTestDb {
            name,
            url,
            backend: Arc::clone(&self.backend),
        })
    }

    /// Base admin URL of the server (maintenance database).
    pub async fn admin_url(&self) -> String {
        match &*self.backend {
            PgBackend::Spawned { pg } => pg.lock().await.settings().url("postgres"),
            PgBackend::External { admin_url } => admin_url.clone(),
        }
    }
}

async fn postmaster_pid(pg: &postgresql_embedded::PostgreSQL) -> anyhow::Result<i32> {
    let data_dir = pg.settings().data_dir.clone();
    let pidfile = data_dir.join("postmaster.pid");
    let content = tokio::fs::read_to_string(&pidfile).await?;
    content
        .lines()
        .next()
        .and_then(|l| l.trim().parse::<i32>().ok())
        .ok_or_else(|| anyhow::anyhow!("no pid in {}", pidfile.display()))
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
    s.chars().take(20).collect()
}

fn cache_dir() -> std::path::PathBuf {
    if let Ok(dir) = std::env::var("RAGNAROK_TEST_CACHE") {
        return std::path::PathBuf::from(dir);
    }
    let home = std::env::var("HOME")
        .unwrap_or_else(|_| std::env::temp_dir().to_string_lossy().into_owned());
    std::path::PathBuf::from(home)
        .join(".cache")
        .join("ragnarok-testsupport")
}

fn external_pg_url() -> Option<String> {
    if let Ok(url) = std::env::var("RAGNAROK_TEST_PG_URL") {
        return Some(url);
    }
    if let Ok(combined) = std::env::var("RAGNAROK_TEST_EXTERNAL") {
        // format: postgres://...,http://...[,grpc://...]
        return combined
            .split(',')
            .next()
            .map(str::to_string)
            .filter(|s| !s.is_empty());
    }
    None
}

fn redact_url(url: &str) -> String {
    // Never log credentials.
    if let Some(at) = url.rfind('@') {
        if let Some(scheme_end) = url.find("://") {
            let creds_start = scheme_end + 3;
            if at > creds_start {
                return format!("{}://***@{}", &url[..scheme_end], &url[at + 1..]);
            }
        }
    }
    url.to_string()
}

fn replace_db_name(url: &str, db: &str) -> String {
    // postgres://user:pass@host:port/dbname[?params] — replace last path segment
    if let Some(q) = url.find('?') {
        let (base, query) = url.split_at(q);
        let head = base.trim_end_matches('/');
        match head.rsplit_once('/') {
            Some((h, _)) => format!("{h}/{db}{query}"),
            None => format!("{head}/{db}{query}"),
        }
    } else {
        match url.rsplit_once('/') {
            Some((head, _)) => format!("{head}/{db}"),
            None => format!("{url}/{db}"),
        }
    }
}

async fn create_database_sql(admin_url: &str, name: &str) -> anyhow::Result<()> {
    let (client, conn) = tokio_postgres::connect(admin_url, tokio_postgres::NoTls).await?;
    tokio::spawn(async move {
        let _ = conn.await;
    });
    client
        .batch_execute(&format!("CREATE DATABASE \"{}\"", name.replace('"', "")))
        .await?;
    Ok(())
}

async fn drop_database_sql(admin_url: &str, name: &str) -> anyhow::Result<()> {
    let (client, conn) = tokio_postgres::connect(admin_url, tokio_postgres::NoTls).await?;
    tokio::spawn(async move {
        let _ = conn.await;
    });
    client
        .batch_execute(&format!(
            "DROP DATABASE IF EXISTS \"{}\" WITH (FORCE)",
            name.replace('"', "")
        ))
        .await?;
    Ok(())
}

/// A per-test isolated postgres database. Drop deletes it.
pub struct PgTestDb {
    name: String,
    url: String,
    backend: Arc<PgBackend>,
}

impl PgTestDb {
    /// Connection URL for this test's database.
    pub fn url(&self) -> &str {
        &self.url
    }

    /// Database name.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Connect a tokio-postgres client to this test database.
    pub async fn connect(&self) -> Result<tokio_postgres::Client, tokio_postgres::Error> {
        let (client, conn) = tokio_postgres::connect(&self.url, tokio_postgres::NoTls).await?;
        tokio::spawn(async move {
            let _ = conn.await;
        });
        Ok(client)
    }

    /// Explicit cleanup (Drop also does this, fire-and-forget).
    pub async fn close(self) -> anyhow::Result<()> {
        let name = self.name.clone();
        let backend = Arc::clone(&self.backend);
        std::mem::forget(self); // prevent double-drop
        drop_db(&backend, &name).await
    }
}

async fn drop_db(backend: &PgBackend, name: &str) -> anyhow::Result<()> {
    match backend {
        PgBackend::Spawned { pg } => {
            pg.lock().await.drop_database(name).await?;
        }
        PgBackend::External { admin_url } => {
            drop_database_sql(admin_url, name).await?;
        }
    }
    Ok(())
}

impl Drop for PgTestDb {
    fn drop(&mut self) {
        let name = self.name.clone();
        let backend = Arc::clone(&self.backend);
        // Fire-and-forget cleanup on the runtime; if there is no runtime
        // the process is exiting anyway and the db dies with the server.
        if let Ok(handle) = tokio::runtime::Handle::try_current() {
            handle.spawn(async move {
                let _ = drop_db(&backend, &name).await;
            });
        }
    }
}
