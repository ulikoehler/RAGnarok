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

pub struct Pg {
    pool: Pool,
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
        let _ = pool.get().await.map_err(|_| {
            Error::Config(format!(
                "cannot reach postgres at {endpoint} — is the service running? \
                     (see docs: compose-first deployment)"
            ))
        })?;
        Ok(Pg { pool })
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
