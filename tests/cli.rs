//! End-to-end tests against the compiled `ragnarok` binary.
//! Covers the real main.rs paths: index -> sources -> search -> serve.

use std::net::TcpListener;
use std::path::Path;
use std::process::{Command, Stdio};

fn bin() -> Command {
    Command::new(env!("CARGO_BIN_EXE_ragnarok"))
}

/// gRPC URL of the shared test qdrant (S1 harness), spawned once per
/// test binary. Only tests that boot the engine pay for the spawn.
fn qdrant_url() -> String {
    static URL: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    URL.get_or_init(|| {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        rt.block_on(async { ragnarok_testsupport::qdrant().await.grpc_url().to_string() })
    })
    .clone()
}

/// `bin()` + the qdrant env override — for subcommands that open the
/// vector engine.
fn bin_engine() -> Command {
    let mut c = bin();
    c.env("RAGNAROK_QDRANT_URL", qdrant_url());
    c
}

/// Unique qdrant collection name derived from the tempdir name — keeps
/// concurrently-running CLI tests isolated on the shared server.
fn collection_name(data: &tempfile::TempDir) -> String {
    let raw = data
        .path()
        .file_name()
        .unwrap()
        .to_string_lossy()
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
                c
            } else {
                '_'
            }
        })
        .collect::<String>();
    format!("cli_{raw}")
}

/// Isolated postgres database for tests that exercise the metadata
/// store (S9: postgres is the only backend). Returns the guard — drop
/// deletes the database — plus its connection URL.
fn pg_db(prefix: &str) -> (ragnarok_testsupport::PgTestDb, String) {
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    rt.block_on(async {
        let db = ragnarok_testsupport::postgres()
            .await
            .database(prefix)
            .await
            .unwrap();
        let url = db.url().to_string();
        (db, url)
    })
}

/// Write a minimal isolated config (`data_dir` + hashing backend) and
/// return its path as a String for `--config`. Without this, bare
/// `--data-dir` runs fall back to the real `~/.config/ragnarok/config.toml`
/// of the developer machine — e.g. `backend = "onnx"` would trigger a
/// multi-GB model provisioning inside the test.
fn iso_cfg_pg(data: &tempfile::TempDir, pg_url: &str) -> String {
    let pg = format!("\n[storage.postgres]\nurl = \"{pg_url}\"\n");
    let p = data.path().join("test-config.toml");
    std::fs::write(
        &p,
        format!(
            "data_dir = \"{}\"\n[inference]\nbackend = \"hashing\"\n[storage.qdrant]\ncollection = \"{}\"\n{pg}",
            data.path().display(),
            collection_name(data)
        ),
    )
    .unwrap();
    p.to_str().unwrap().to_string()
}

fn fixture_docs(dir: &Path) {
    std::fs::write(
        dir.join("alpha.txt"),
        "vector embeddings for semantic search",
    )
    .unwrap();
    std::fs::write(dir.join("beta.txt"), "rust async runtime with tokio tasks").unwrap();
    std::fs::write(
        dir.join("mail.eml"),
        "From: a@x\r\nSubject: hello\r\n\r\ntest mail body\r\n",
    )
    .unwrap();
}

fn get_text_authed(url: &str, bearer: &str) -> Result<String, Box<dyn std::error::Error>> {
    Ok(ureq::get(url)
        .header("Authorization", bearer)
        .call()?
        .body_mut()
        .read_to_string()?)
}

#[test]
fn index_then_search_then_sources() {
    let data = tempfile::tempdir().unwrap();
    let docs = tempfile::tempdir().unwrap();
    fixture_docs(docs.path());
    let (_pg, pg_url) = pg_db("cli_index");
    let cfg = iso_cfg_pg(&data, &pg_url);

    // index
    let out = bin_engine()
        .args(["--config", &cfg, "index"])
        .arg(docs.path())
        .arg("--name")
        .arg("it-docs")
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "index failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(String::from_utf8_lossy(&out.stdout).contains("indexed"));

    // sources lists the persisted source
    let out = bin_engine()
        .args(["--config", &cfg, "sources"])
        .output()
        .unwrap();
    assert!(out.status.success());
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("it-docs"), "sources output: {stdout}");

    // search hits
    let out = bin_engine()
        .args(["--config", &cfg, "search", "semantic search", "-n", "3"])
        .output()
        .unwrap();
    assert!(out.status.success());
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("alpha.txt"), "search output: {stdout}");

    // no-hit query
    let out = bin_engine()
        .args(["--config", &cfg, "search", "xyzzy-nonexistent-term"])
        .output()
        .unwrap();
    assert!(out.status.success());

    // bad path fails cleanly
    let out = bin_engine()
        .args(["--config", &cfg, "index", "/nonexistent-dir-xyz"])
        .output()
        .unwrap();
    assert!(!out.status.success());
}

#[test]
fn reset_index_locks_recovers_from_boot_fatal_locks() {
    let data = tempfile::tempdir().unwrap();
    let docs = tempfile::tempdir().unwrap();
    fixture_docs(docs.path());
    let (_pg, pg_url) = pg_db("cli_reset");
    let cfg = iso_cfg_pg(&data, &pg_url);
    let collection = collection_name(&data);

    // first index creates the qdrant collection + both runtime locks
    let out = bin_engine()
        .args(["--config", &cfg, "index"])
        .arg(docs.path())
        .arg("--name")
        .arg("it-docs")
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "initial index failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );

    // simulate a changed embedding dim + BM25 flavor: the postgres
    // locks now disagree with the active config / collection
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    rt.block_on(async {
        let m = ragnarok_store::MetadataDb::connect(&pg_url, 2)
            .await
            .unwrap();
        m.set_setting("vector_dim", "768").await.unwrap();
        m.set_setting("bm25_flavor_active", "fulltext")
            .await
            .unwrap();
    });

    // the daemon/CLI refuses to boot, naming the real recovery command
    let out = bin_engine()
        .args(["--config", &cfg, "search", "semantic"])
        .output()
        .unwrap();
    assert!(!out.status.success(), "locked engine must refuse to open");
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(
        err.contains("reset-index-locks"),
        "boot error must name the recovery command: {err}"
    );

    // without --yes (stdin closed) the command aborts and changes nothing
    let out = bin_engine()
        .args(["--config", &cfg, "reset-index-locks"])
        .stdin(Stdio::null())
        .output()
        .unwrap();
    assert!(!out.status.success(), "unguarded reset must abort");
    rt.block_on(async {
        let m = ragnarok_store::MetadataDb::connect(&pg_url, 2)
            .await
            .unwrap();
        assert_eq!(
            m.get_setting("vector_dim").await.unwrap().as_deref(),
            Some("768")
        );
    });

    // guarded reset clears both locks and drops the qdrant collection
    let out = bin_engine()
        .args(["--config", &cfg, "reset-index-locks", "--yes"])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "reset-index-locks failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("cleared vector_dim = 768"), "{stdout}");
    assert!(
        stdout.contains("cleared bm25_flavor_active = fulltext"),
        "{stdout}"
    );
    assert!(
        stdout.contains(&format!("dropped qdrant collection '{collection}'")),
        "{stdout}"
    );
    rt.block_on(async {
        let m = ragnarok_store::MetadataDb::connect(&pg_url, 2)
            .await
            .unwrap();
        assert_eq!(m.get_setting("vector_dim").await.unwrap(), None);
        assert_eq!(m.get_setting("bm25_flavor_active").await.unwrap(), None);
    });

    // recovery completes: the daemon boots again with the fresh
    // collection/locks, a full reindex rebuilds vectors, search works
    let port = {
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        l.local_addr().unwrap().port()
    };
    let serve_cfg = data.path().join("serve-config.toml");
    std::fs::write(
        &serve_cfg,
        format!(
            "data_dir = \"{}\"\n[server]\nbind = \"127.0.0.1:{port}\"\n\
             [inference]\nbackend = \"hashing\"\n[storage.qdrant]\ncollection = \"{collection}\"\n\
             [storage.postgres]\nurl = \"{pg_url}\"\n",
            data.path().display()
        ),
    )
    .unwrap();
    let mut child = bin_engine()
        .args(["--config"])
        .arg(&serve_cfg)
        .arg("serve")
        .env("RAGNAROK_ADMIN_PASSWORD", "cli-reset-pw")
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    let base = format!("http://127.0.0.1:{port}");
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(15);
    let token = loop {
        if std::time::Instant::now() > deadline {
            let _ = child.kill();
            panic!("server did not boot after reset-index-locks");
        }
        match ureq::post(format!("{base}/api/v1/auth/login"))
            .send_json(serde_json::json!({"username": "admin", "password": "cli-reset-pw"}))
        {
            Ok(mut r) => {
                let v: serde_json::Value =
                    serde_json::from_str(&r.body_mut().read_to_string().unwrap()).unwrap();
                break v["token"].as_str().unwrap().to_string();
            }
            Err(_) => std::thread::sleep(std::time::Duration::from_millis(100)),
        }
    };
    let bearer = format!("Bearer {token}");
    // full reindex (documented recovery step)
    let resp = ureq::post(format!("{base}/api/v1/admin/reindex"))
        .header("Authorization", &bearer)
        .send_json(serde_json::json!({}))
        .unwrap()
        .body_mut()
        .read_to_string()
        .unwrap();
    let _: serde_json::Value = serde_json::from_str(&resp).unwrap();
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(15);
    loop {
        let body = get_text_authed(&format!("{base}/api/v1/admin/reindex"), &bearer).unwrap();
        let job: serde_json::Value = serde_json::from_str(&body).unwrap();
        if job["running"] == false && job["done"].as_u64().unwrap_or(0) > 0 {
            assert_eq!(job["failed"].as_u64().unwrap_or(0), 0, "{job}");
            break;
        }
        assert!(
            std::time::Instant::now() < deadline,
            "reindex never completed: {job}"
        );
        std::thread::sleep(std::time::Duration::from_millis(100));
    }
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
    loop {
        let resp = ureq::post(format!("{base}/api/v1/search"))
            .header("Authorization", &bearer)
            .send_json(serde_json::json!({"query": "semantic search"}))
            .unwrap()
            .body_mut()
            .read_to_string()
            .unwrap();
        let hits: serde_json::Value = serde_json::from_str(&resp).unwrap();
        if hits.as_array().is_some_and(|a| {
            a.iter()
                .any(|h| h["path"].as_str().unwrap_or("").contains("alpha.txt"))
        }) {
            break;
        }
        assert!(
            std::time::Instant::now() < deadline,
            "search after reset/reindex returned no alpha.txt: {resp}"
        );
        std::thread::sleep(std::time::Duration::from_millis(100));
    }
    #[cfg(unix)]
    unsafe {
        libc_kill(child.id());
    }
    #[cfg(not(unix))]
    {
        let _ = child.kill();
    }
    let _ = child.wait();

    // --keep-collection clears the lock but leaves the collection alone
    rt.block_on(async {
        let m = ragnarok_store::MetadataDb::connect(&pg_url, 2)
            .await
            .unwrap();
        m.set_setting("vector_dim", "999").await.unwrap();
    });
    let out = bin_engine()
        .args([
            "--config",
            &cfg,
            "reset-index-locks",
            "--yes",
            "--keep-collection",
        ])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "keep-collection reset failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(
        String::from_utf8_lossy(&out.stdout).contains("kept qdrant collection"),
        "{}",
        String::from_utf8_lossy(&out.stdout)
    );
    rt.block_on(async {
        let m = ragnarok_store::MetadataDb::connect(&pg_url, 2)
            .await
            .unwrap();
        assert_eq!(m.get_setting("vector_dim").await.unwrap(), None);
        let ve = ragnarok_store::VectorEngine::inspect(&qdrant_url(), &collection)
            .await
            .unwrap();
        assert!(
            ve.collection_stats().await.unwrap().is_some(),
            "collection must survive --keep-collection"
        );
    });
}

#[test]
fn serve_serves_http_and_shuts_down() {
    let data = tempfile::tempdir().unwrap();
    let docs = tempfile::tempdir().unwrap();
    fixture_docs(docs.path());
    let (_pg, pg_url) = pg_db("cli_serve");
    let dd = data.path().to_str().unwrap().to_string();

    // pick a free port
    let port = {
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        l.local_addr().unwrap().port()
    };
    // config file pointing the server at our port + source dir
    let cfg_path = data.path().join("config.toml");
    std::fs::write(
        &cfg_path,
        format!(
            r#"
data_dir = "{dd}"

[server]
bind = "127.0.0.1:{port}"
telemetry_interval_ms = 50

[storage.qdrant]
collection = "{}"

[storage.postgres]
url = "{}"

[[sources]]
name = "cfg-docs"
id = "cfg_src"
[sources.config]
type = "file_system"
path = "{}"
watch = false
"#,
            collection_name(&data),
            pg_url,
            docs.path().display()
        ),
    )
    .unwrap();

    let mut child = bin_engine()
        .args(["--config"])
        .arg(&cfg_path)
        .args(["serve"])
        .env("RAGNAROK_ADMIN_PASSWORD", "cli-test-pw")
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();

    // wait for the listener — login is the only unauthenticated endpoint
    let base = format!("http://127.0.0.1:{port}");
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(15);
    let token = loop {
        if std::time::Instant::now() > deadline {
            let _ = child.kill();
            panic!("server did not come up");
        }
        match ureq::post(format!("{base}/api/v1/auth/login"))
            .send_json(serde_json::json!({"username": "admin", "password": "cli-test-pw"}))
        {
            Ok(mut r) => {
                let v: serde_json::Value =
                    serde_json::from_str(&r.body_mut().read_to_string().unwrap()).unwrap();
                break v["token"].as_str().unwrap().to_string();
            }
            Err(_) => std::thread::sleep(std::time::Duration::from_millis(100)),
        }
    };
    let bearer = format!("Bearer {token}");

    // stats endpoint (authenticated)
    let body = get_text_authed(&format!("{base}/api/v1/system/stats"), &bearer).unwrap();
    let stats: serde_json::Value = serde_json::from_str(&body).unwrap();
    assert!(stats["budget_bytes"].as_u64().unwrap() > 0);

    // unauthenticated requests are rejected
    let resp = ureq::get(format!("{base}/api/v1/system/stats")).call();
    assert!(matches!(resp, Err(ureq::Error::StatusCode(401))));

    // source from config was registered + crawled
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
    loop {
        let body = get_text_authed(&format!("{base}/api/v1/sources"), &bearer).unwrap();
        let srcs: serde_json::Value = serde_json::from_str(&body).unwrap();
        if !srcs.as_array().unwrap().is_empty() {
            break;
        }
        if std::time::Instant::now() > deadline {
            panic!("no source registered: {body}");
        }
        std::thread::sleep(std::time::Duration::from_millis(100));
    }

    // search over the crawled docs
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
    loop {
        let resp = ureq::post(format!("{base}/api/v1/search"))
            .header("Authorization", &bearer)
            .send_json(serde_json::json!({"query": "semantic"}))
            .unwrap()
            .body_mut()
            .read_to_string()
            .unwrap();
        let hits: serde_json::Value = serde_json::from_str(&resp).unwrap();
        if !hits.as_array().unwrap().is_empty() {
            break;
        }
        assert!(
            std::time::Instant::now() < deadline,
            "search never returned hits"
        );
        std::thread::sleep(std::time::Duration::from_millis(150));
    }

    // SPA served at /
    let resp = ureq::get(format!("{base}/")).call().unwrap();
    assert_eq!(resp.status(), 200);

    // graceful SIGTERM
    #[cfg(unix)]
    unsafe {
        libc_kill(child.id());
    }
    #[cfg(not(unix))]
    child.kill().unwrap();
    let status = child.wait().unwrap();
    #[cfg(unix)]
    assert!(status.success(), "daemon did not exit cleanly: {status}");
}

#[cfg(unix)]
unsafe fn libc_kill(pid: u32) {
    unsafe extern "C" {
        fn kill(pid: i32, sig: i32) -> i32;
    }
    kill(pid as i32, 15);
}

#[test]
fn serve_fails_on_malformed_config() {
    let data = tempfile::tempdir().unwrap();
    let cfg_path = data.path().join("bad.toml");
    std::fs::write(&cfg_path, "this is [ not = valid toml {{{").unwrap();
    let out = bin()
        .args(["--config"])
        .arg(&cfg_path)
        .args(["serve"])
        .output()
        .unwrap();
    assert!(!out.status.success(), "malformed config must fail");
    assert!(
        !String::from_utf8_lossy(&out.stderr).is_empty(),
        "expected an error message on stderr"
    );
}

#[test]
fn serve_fails_on_invalid_config_values() {
    let data = tempfile::tempdir().unwrap();
    let cfg_path = data.path().join("bad2.toml");
    // soft >= hard violates validate()
    std::fs::write(
        &cfg_path,
        format!(
            r#"data_dir = "{}"
[crawler]
"#,
            data.path().display()
        )
        .replace(
            "[crawler]",
            "[crawler]\nsoft_fraction = 0.95\nhard_fraction = 0.50",
        ),
    )
    .unwrap();
    let out = bin()
        .args(["--config"])
        .arg(&cfg_path)
        .args(["serve"])
        .output()
        .unwrap();
    assert!(!out.status.success(), "invalid config values must fail");
}

#[test]
fn mcp_requires_token_env() {
    let data = tempfile::tempdir().unwrap();
    let dd = data.path().to_str().unwrap().to_string();
    let out = bin()
        .args(["--data-dir", &dd, "mcp"])
        .env_remove("RAGNAROK_TOKEN")
        .output()
        .unwrap();
    assert!(!out.status.success());
    assert!(
        String::from_utf8_lossy(&out.stderr).contains("RAGNAROK_TOKEN"),
        "stderr should name the missing env var"
    );
}

#[test]
fn bind_flag_overrides_config() {
    let data = tempfile::tempdir().unwrap();
    let (_pg, pg_url) = pg_db("cli_bind");
    let dd = data.path().to_str().unwrap().to_string();
    // config binds to an address that will definitely be refused validation-wise
    // only via actual bind; use --bind to pick a real free port instead
    let port = {
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        l.local_addr().unwrap().port()
    };
    let cfg_path = data.path().join("config.toml");
    std::fs::write(
        &cfg_path,
        format!(
            r#"data_dir = "{dd}"
[server]
bind = "127.0.0.1:1"

[storage.qdrant]
collection = "{}"

[storage.postgres]
url = "{}"
"#,
            collection_name(&data),
            pg_url
        ),
    )
    .unwrap();
    let mut child = bin_engine()
        .args(["--config"])
        .arg(&cfg_path)
        .args(["--bind", &format!("127.0.0.1:{port}"), "serve"])
        .env("RAGNAROK_ADMIN_PASSWORD", "cli-bind-pw")
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();

    // server must come up on the OVERRIDDEN port, not the config's :1
    let base = format!("http://127.0.0.1:{port}");
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(15);
    let up = loop {
        if std::time::Instant::now() > deadline {
            break false;
        }
        if ureq::get(format!("{base}/healthz")).call().is_ok() {
            break true;
        }
        std::thread::sleep(std::time::Duration::from_millis(100));
    };
    child.kill().unwrap();
    let _ = child.wait();
    assert!(up, "server did not listen on --bind override port");
}

#[test]
fn search_on_empty_index_succeeds_with_no_hits() {
    let data = tempfile::tempdir().unwrap();
    let (_pg, pg_url) = pg_db("cli_search");
    let cfg = iso_cfg_pg(&data, &pg_url);
    let out = bin_engine()
        .args(["--config", &cfg, "search", "anything"])
        .output()
        .unwrap();
    assert!(out.status.success());
}

/// R0.1: `storage-report --json` emits the versioned schema with all
/// four sections; the collection need not exist yet (absent → zeros,
/// `present: false`).
#[test]
fn storage_report_json_schema_v1() {
    let data = tempfile::tempdir().unwrap();
    let (_pg, pg_url) = pg_db("cli_storage_report");
    let cfg = iso_cfg_pg(&data, &pg_url);
    let col = collection_name(&data);
    let out_path = data.path().join("report.json");

    let out = bin_engine()
        .args(["--config", &cfg, "storage-report", "--json"])
        .arg("--out")
        .arg(&out_path)
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );

    let v: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(v["schema"], 1);
    assert!(v["generated_at"].is_string());
    assert!(v["postgres"]["database_bytes"].as_i64().unwrap() > 0);
    assert!(v["postgres"]["tables"]
        .as_array()
        .unwrap()
        .iter()
        .any(|t| t["table"] == "documents"));
    assert_eq!(v["vector"]["collection"], col);
    assert_eq!(v["vector"]["present"], false);
    assert!(v["vector"]["methodology"].is_string());
    for k in [
        "documents",
        "chunks",
        "avg_chunk_tokens",
        "source_bytes",
        "text_bytes",
    ] {
        assert!(
            v["corpus"][k].is_number() || v["corpus"][k].is_null(),
            "corpus.{k}"
        );
    }
    for k in [
        "total_bytes",
        "postgres_share_pct",
        "vector_share_pct",
        "postgres_bytes_per_chunk",
        "vector_bytes_per_chunk",
    ] {
        assert!(v["derived"][k].is_number(), "derived.{k}");
    }
    // amplification ratios are null on an empty corpus
    assert!(v["derived"]["amplification_vs_text"].is_null());
    assert!(v["derived"]["amplification_vs_source"].is_null());
    // --out wrote the same document
    let file_v: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&out_path).unwrap()).unwrap();
    assert_eq!(file_v["schema"], 1);

    // human-readable mode also succeeds
    let out = bin_engine()
        .args(["--config", &cfg, "storage-report"])
        .output()
        .unwrap();
    assert!(out.status.success());
    let text = String::from_utf8_lossy(&out.stdout);
    assert!(text.contains("postgres metadata"), "stdout: {text}");
}

/// S9: postgres is the only metadata backend — booting without
/// `[storage.postgres]`/`RAGNAROK_PG_URL` fails with a targeted error,
/// and a leftover v1 sqlite database gets the no-migration message.
#[test]
fn boot_without_postgres_fails_with_targeted_error() {
    let data = tempfile::tempdir().unwrap();
    let cfg = data.path().join("cfg.toml");
    std::fs::write(
        &cfg,
        format!(
            "data_dir = \"{}\"\n[inference]\nbackend = \"hashing\"\n",
            data.path().display()
        ),
    )
    .unwrap();

    // no postgres config, no legacy db → required-backend error
    let out = bin()
        .args(["--config"])
        .arg(&cfg)
        .args(["search", "x"])
        .env_remove("RAGNAROK_PG_URL")
        .output()
        .unwrap();
    assert!(!out.status.success());
    assert!(
        String::from_utf8_lossy(&out.stderr).contains("postgres metadata store is required"),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );

    // legacy v1 sqlite file present → detected, not migrated
    std::fs::write(data.path().join("ragnarok.db"), b"not really sqlite").unwrap();
    let out = bin()
        .args(["--config"])
        .arg(&cfg)
        .args(["search", "x"])
        .env_remove("RAGNAROK_PG_URL")
        .output()
        .unwrap();
    assert!(!out.status.success());
    assert!(
        String::from_utf8_lossy(&out.stderr).contains("legacy sqlite database"),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
}

/// R2.6: boot warns when the multivec index-policy fingerprint stored
/// by the ingest path differs from the current `[multivec]` config —
/// and stays silent when they match.
#[test]
fn multivec_policy_drift_warns_at_boot() {
    let data = tempfile::tempdir().unwrap();
    let docs = tempfile::tempdir().unwrap();
    fixture_docs(docs.path());
    let (_pg, pg_url) = pg_db("cli_mvfp");

    let write_cfg = |extra: &str| {
        let p = data.path().join(format!("cfg-{}.toml", extra.len()));
        std::fs::write(
            &p,
            format!(
                "data_dir = \"{}\"\n[inference]\nbackend = \"hashing\"\n\
                 [storage.qdrant]\ncollection = \"{}\"\n\
                 [storage.postgres]\nurl = \"{pg_url}\"\n\
                 [multivec]\nenabled = true\n{extra}",
                data.path().display(),
                collection_name(&data),
            ),
        )
        .unwrap();
        p.to_str().unwrap().to_string()
    };

    // index under the default adaptive policy → fingerprint persisted
    let cfg_a = write_cfg("");
    let out = bin_engine()
        .args(["--config", &cfg_a, "index"])
        .arg(docs.path())
        .arg("--name")
        .arg("mvfp-docs")
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "index failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );

    // consistent config → no drift warning on the next boot
    let out = bin_engine()
        .args(["--config", &cfg_a, "search", "semantic"])
        .output()
        .unwrap();
    assert!(out.status.success());
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        !stderr.contains("index staleness"),
        "unexpected staleness warning: {stderr}"
    );

    // changed index policy (different row cap) → the R4.1 unified
    // staleness warning fires with the multivec dimension counted
    let cfg_b = write_cfg("row_budget = 32\n");
    let out = bin_engine()
        .args(["--config", &cfg_b, "search", "semantic"])
        .output()
        .unwrap();
    assert!(out.status.success());
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains("index staleness") && stderr.contains("multivec=3"),
        "staleness warning missing/wrong: {stderr}"
    );
}

#[test]
fn unknown_subcommand_and_help_parse() {
    let out = bin().args(["definitely-not-a-command"]).output().unwrap();
    assert!(!out.status.success());
    let out = bin().args(["--help"]).output().unwrap();
    assert!(out.status.success());
    assert!(String::from_utf8_lossy(&out.stdout).contains("serve"));
}

/// `ragnarok passwd`: resets the hash, invalidates sessions, prints the
/// generated password; unknown users fail listing existing ones.
#[test]
fn passwd_resets_password_and_kills_sessions() {
    let data = tempfile::tempdir().unwrap();
    let (_pg, pg_url) = pg_db("cli_passwd");
    let cfg = iso_cfg_pg(&data, &pg_url);
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();

    // seed a user + a live session directly in the metadata store
    let meta = rt
        .block_on(ragnarok_store::MetadataStore::connect(&pg_url, 4))
        .unwrap();
    rt.block_on(meta.create_user("u-cli", "cli-admin", "old-hash", "admin"))
        .unwrap();
    rt.block_on(meta.create_session("tok-old", "u-cli", 3600))
        .unwrap();
    assert!(rt.block_on(meta.session_user("tok-old")).unwrap().is_some());
    drop(meta);

    // explicit --password
    let out = bin()
        .args([
            "--config",
            &cfg,
            "passwd",
            "cli-admin",
            "--password",
            "new-pw-1",
        ])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "passwd failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(String::from_utf8_lossy(&out.stdout).contains("updated"));
    assert!(String::from_utf8_lossy(&out.stdout).contains("session"));

    let meta = rt
        .block_on(ragnarok_store::MetadataStore::connect(&pg_url, 4))
        .unwrap();
    let (_, hash) = rt
        .block_on(meta.user_by_username("cli-admin"))
        .unwrap()
        .unwrap();
    assert_ne!(hash, "old-hash");
    assert!(rt.block_on(meta.session_user("tok-old")).unwrap().is_none());
    drop(meta);

    // generated password printed once; env var also honored
    let out = bin()
        .args(["--config", &cfg, "passwd", "cli-admin"])
        .output()
        .unwrap();
    assert!(out.status.success());
    assert!(String::from_utf8_lossy(&out.stdout).contains("new password:"));
    let out = bin()
        .args(["--config", &cfg, "passwd", "cli-admin"])
        .env("RAGNAROK_NEW_PASSWORD", "env-pw-42")
        .output()
        .unwrap();
    assert!(out.status.success());
    assert!(!String::from_utf8_lossy(&out.stdout).contains("env-pw-42"));

    // unknown user → clean failure listing existing users
    let out = bin()
        .args(["--config", &cfg, "passwd", "nosuch"])
        .output()
        .unwrap();
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("cli-admin"));

    // too-short password rejected
    let out = bin()
        .args(["--config", &cfg, "passwd", "cli-admin", "--password", "ab"])
        .output()
        .unwrap();
    assert!(!out.status.success());
}

/// #73: when the qdrant collection drop fails, the postgres locks must
/// survive — they are the only boot-fatal protection against serving
/// stale vectors. Retry with qdrant fixed must converge.
#[test]
fn reset_index_locks_failed_drop_keeps_boot_protection() {
    let data = tempfile::tempdir().unwrap();
    let docs = tempfile::tempdir().unwrap();
    fixture_docs(docs.path());
    let (_pg, pg_url) = pg_db("cli_reset_fail");
    let cfg = iso_cfg_pg(&data, &pg_url);

    // index once: creates the collection + both runtime locks
    let out = bin_engine()
        .args(["--config", &cfg, "index"])
        .arg(docs.path())
        .arg("--name")
        .arg("it-docs")
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "initial index failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );

    // qdrant unreachable: rewrite the config with a guaranteed-closed
    // gRPC port (bind then release) — the config-file value wins over
    // the env override
    let dead_port = {
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        l.local_addr().unwrap().port()
    };
    let dead = data.path().join("dead-qdrant-config.toml");
    std::fs::write(
        &dead,
        std::fs::read_to_string(&cfg).unwrap().replace(
            "[storage.qdrant]",
            &format!("[storage.qdrant]\nurl = \"http://127.0.0.1:{dead_port}\""),
        ),
    )
    .unwrap();
    let dead = dead.to_str().unwrap().to_string();
    let out = bin_engine()
        .args(["--config", &dead, "reset-index-locks", "--yes"])
        .output()
        .unwrap();
    assert!(
        !out.status.success(),
        "reset with dead qdrant must fail: {}",
        String::from_utf8_lossy(&out.stdout)
    );
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(
        err.contains("NOT cleared"),
        "error must state locks survive + retry is safe: {err}"
    );

    // both locks still protect the boot — the engine must refuse
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    rt.block_on(async {
        let m = ragnarok_store::MetadataDb::connect(&pg_url, 2)
            .await
            .unwrap();
        assert!(
            m.get_setting("vector_dim").await.unwrap().is_some(),
            "vector_dim lock must survive a failed collection drop"
        );
        assert!(
            m.get_setting("bm25_flavor_active").await.unwrap().is_some(),
            "bm25 flavor lock must survive a failed collection drop"
        );
    });
    // retry with qdrant reachable converges
    let out = bin_engine()
        .args(["--config", &cfg, "reset-index-locks", "--yes"])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "retry after qdrant recovery must succeed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    rt.block_on(async {
        let m = ragnarok_store::MetadataDb::connect(&pg_url, 2)
            .await
            .unwrap();
        assert_eq!(m.get_setting("vector_dim").await.unwrap(), None);
        assert_eq!(m.get_setting("bm25_flavor_active").await.unwrap(), None);
    });
}
