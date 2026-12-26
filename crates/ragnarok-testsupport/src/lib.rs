//! Dev/test-only harness for the v3 storage transition (ticket S1).
//!
//! Provides one throwaway PostgreSQL instance and one Qdrant server per
//! test binary process, with per-test isolation via databases /
//! collections. Nothing here may become a production runtime path —
//! production deployments are compose-first (ratified decision D1).
//!
//! ## Lifecycle model
//!
//! - [`postgres()`] / [`qdrant()`] return process-wide shared instances
//!   (initialized lazily on first use, one per test binary).
//! - [`TestPg::database`] / [`TestQdrant::collection`] hand out
//!   per-test isolated resources with drop guards.
//! - Binaries are downloaded once into a cache dir (`~/.cache/
//!   ragnarok-testsupport/` or `$RAGNAROK_TEST_CACHE`) and reused.
//!
//! ## External services
//!
//! Set `RAGNAROK_TEST_EXTERNAL=postgres://user:pass@host:port/db,http://qdrant:6333`
//! (optionally a third comma-separated gRPC URL) to use already-running
//! services instead of spawning — for CI debugging and for
//! contributors who cannot spawn processes. Individual overrides:
//! `RAGNAROK_TEST_PG_URL`, `RAGNAROK_TEST_QDRANT_URL`,
//! `RAGNAROK_TEST_QDRANT_GRPC_URL`.

mod pg;
mod qdrant;
mod reaper;

pub use pg::{postgres, PgTestDb, TestPg};
pub use qdrant::{qdrant, QdrantTestCollection, TestQdrant};
