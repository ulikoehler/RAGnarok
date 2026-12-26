//! PostgreSQL system-of-record connection wrapper (epic S).
//!
//! `Pg` owns a `deadpool-postgres` pool over `tokio-postgres`. TLS is
//! plain `NoTls` — deployments terminate TLS in front of postgres
//! (compose network, stunnel, cloud provider endpoint); `sslmode`
//! parameters other than `disable`/`prefer` are not supported yet.
//!
//! SECURITY: the connection URL contains credentials. It is never
//! logged and never embedded in error messages — [`Pg::connect`]
//! reports only `host:port` on failure.

use deadpool_postgres::{Manager, Object, Pool, Runtime};
use ragnarok_core::{Error, Result};
use std::str::FromStr;

/// Minimum supported server version — `server_version_num` of 160000
/// is PostgreSQL 16. Epic S targets pg16+ (compose ships 17).
pub const MIN_SERVER_VERSION_NUM: i32 = 160_000;

pub struct Pg {
    pool: Pool,
    /// `server_version` string captured at connect (e.g. "17.2") —
    /// reported in the boot summary; never contains credentials.
    server_version: String,
}

impl std::fmt::Debug for Pg {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        // Never include the URL — it carries credentials.
        f.debug_struct("Pg").finish_non_exhaustive()
    }
}

impl Pg {
    /// Build the pool and verify connectivity. Fails fast with a
    /// credential-free message when postgres is unreachable.
    pub async fn connect(url: &str, pool_size: usize) -> Result<Self> {
        let config = tokio_postgres::Config::from_str(url).map_err(|e| {
            // parse errors never echo the URL back, but scrub anyway
            Error::Config(format!("invalid [storage.postgres] url: {e}"))
        })?;
        let endpoint = endpoint_label(&config);
        let mgr = Manager::new(config, tokio_postgres::NoTls);
        let pool = Pool::builder(mgr)
            .max_size(pool_size.max(1))
            .runtime(Runtime::Tokio1)
            .build()
            .map_err(|e| Error::Config(format!("postgres pool setup failed: {e}")))?;
        // Fail fast: one connection attempt surfaces auth/network
        // problems at boot instead of on first query.
        let client = pool.get().await.map_err(|_| {
            Error::Config(format!(
                "cannot reach postgres at {endpoint} — is the service running? \
                     (see docs/deployment.md)"
            ))
        })?;
        let server_version = check_server_version(&client, &endpoint).await?;
        Ok(Pg {
            pool,
            server_version,
        })
    }

    /// `server_version` reported by the server at connect time.
    pub fn server_version(&self) -> &str {
        &self.server_version
    }

    /// Apply pending schema migrations (serialized by advisory lock).
    pub async fn migrate(&self) -> Result<()> {
        let mut client = self.conn().await?;
        crate::pgmigrate::migrate(&mut client).await
    }

    /// Gracefully close all pooled connections (tests, shutdown).
    pub async fn close(self) {
        self.pool.close();
    }

    /// Borrow a pooled connection for queries (S3/S4 use this).
    pub(crate) async fn conn(&self) -> Result<Object> {
        self.pool
            .get()
            .await
            .map_err(|e| Error::Metadata(format!("postgres pool exhausted/error: {e}")))
    }

    /// deadpool occupancy snapshot for `/metrics` (S8).
    pub fn pool_stats(&self) -> PgPoolStats {
        let s = self.pool.status();
        PgPoolStats {
            size: s.size,
            available: s.available,
            waiting: s.waiting,
            max_size: s.max_size,
        }
    }
}

/// Point-in-time deadpool occupancy (S8 `/metrics` surface).
#[derive(Debug, Clone, Copy)]
pub struct PgPoolStats {
    pub size: usize,
    pub available: usize,
    pub waiting: usize,
    pub max_size: usize,
}

/// Refuse servers below [`MIN_SERVER_VERSION_NUM`] — schema and query
/// idioms assume pg16+ (compose ships 17). Returns the `server_version`
/// string on success; the URL is never included in errors.
async fn check_server_version(client: &Object, endpoint: &str) -> Result<String> {
    let row = client
        .query_one(
            "SELECT current_setting('server_version'), \
                    current_setting('server_version_num')::int",
            &[],
        )
        .await
        .map_err(|e| Error::Config(format!("postgres version probe failed at {endpoint}: {e}")))?;
    let version: String = row.get(0);
    let num: i32 = row.get(1);
    if num < MIN_SERVER_VERSION_NUM {
        return Err(Error::Config(format!(
            "postgres {version} at {endpoint} is too old — PostgreSQL 16+ \
             required (compose ships postgres:17-alpine; see docs/deployment.md)"
        )));
    }
    Ok(version)
}

/// Best-effort `host:port` rendering for error messages.
fn endpoint_label(config: &tokio_postgres::Config) -> String {
    let hosts: Vec<String> = config
        .get_hosts()
        .iter()
        .map(|h| match h {
            tokio_postgres::config::Host::Tcp(s) => s.clone(),
            tokio_postgres::config::Host::Unix(s) => s.display().to_string(),
        })
        .collect();
    let host = hosts.first().cloned().unwrap_or_else(|| "?".into());
    let port = config.get_ports().first().copied().unwrap_or(5432);
    if host.contains(':') {
        format!("[{host}]:{port}")
    } else {
        format!("{host}:{port}")
    }
}
