//! `ragnarok-eval` — golden-set retrieval evaluation (R0.2).
//!
//! ```text
//! ragnarok-eval --target inprocess --corpus corpus --golden golden-ci.jsonl \
//!     --label baseline --out eval-baseline.json
//! ragnarok-eval --target http --url http://localhost:7878 \
//!     --user admin --password … --baseline eval-baseline.json
//! ```
//!
//! Exit code is non-zero when `--baseline` is given and any metric
//! regresses beyond the configured thresholds — the CI gate.

use clap::{Parser, ValueEnum};
use ragnarok_core::config::{Bm25Config, Bm25Flavor, MultivecConfig, RetrievalConfig};
use ragnarok_eval::daemon::{self, DaemonAuth, DaemonRun};
use ragnarok_eval::inprocess::{self, InprocessRun, OnnxEvalOptions};
use ragnarok_eval::{RunArtifact, SearchTuning};
use std::path::PathBuf;

#[derive(Copy, Clone, Debug, ValueEnum)]
enum Target {
    /// Throwaway postgres+qdrant + real pipeline, in-process (default).
    Inprocess,
    /// Drive an already-running daemon over its HTTP API.
    Http,
}

#[derive(Copy, Clone, Debug, ValueEnum)]
enum Bm25FlavorArg {
    Sparse,
    Fulltext,
}

impl From<Bm25FlavorArg> for Bm25Flavor {
    fn from(v: Bm25FlavorArg) -> Self {
        match v {
            Bm25FlavorArg::Sparse => Bm25Flavor::Sparse,
            Bm25FlavorArg::Fulltext => Bm25Flavor::Fulltext,
        }
    }
}

/// `[multivec] selection` strategy for in-process A/B runs (R2.7).
#[derive(Clone, Copy, Debug, ValueEnum)]
enum TokenSelectionArg {
    First,
    Uniform,
    Attention,
}

impl From<TokenSelectionArg> for ragnarok_core::config::TokenSelection {
    fn from(v: TokenSelectionArg) -> Self {
        use ragnarok_core::config::TokenSelection;
        match v {
            TokenSelectionArg::First => TokenSelection::First,
            TokenSelectionArg::Uniform => TokenSelection::Uniform,
            TokenSelectionArg::Attention => TokenSelection::Attention,
        }
    }
}

#[derive(Parser)]
#[command(
    name = "ragnarok-eval",
    about = "Golden-set retrieval evaluation harness (R0.2)"
)]
struct Cli {
    /// Eval target: in-process throwaway backends or a live daemon.
    #[arg(long, value_enum, default_value_t = Target::Inprocess)]
    target: Target,
    /// Corpus root (contains maildir/, docs/, corpus-truth.json).
    #[arg(long, default_value = "corpus")]
    corpus: PathBuf,
    /// Golden query set (versioned JSONL).
    #[arg(long, default_value = "crates/ragnarok-eval/golden/golden-ci.jsonl")]
    golden: PathBuf,
    /// Run label recorded in the artifact.
    #[arg(long, default_value = "run")]
    label: String,
    /// Optional TOML with `[search]` overrides (limit, rrf_k, …) — A/B
    /// comparisons are CLI invocations, not code changes.
    #[arg(long)]
    config: Option<PathBuf>,
    /// BM25 flavor for the in-process engine (R1.3 per-flavor runs;
    /// ignored by --target http, which uses the daemon's own config).
    #[arg(long, value_enum)]
    bm25_flavor: Option<Bm25FlavorArg>,
    /// Enable the colbert multivector channel (in-process only; R2.4).
    #[arg(long)]
    multivec: bool,
    /// Adaptive row-budget ratio percent (R2.6; default 25).
    #[arg(long)]
    multivec_ratio: Option<u32>,
    /// Adaptive row-budget floor (R2.6; default 8).
    #[arg(long)]
    multivec_min_rows: Option<usize>,
    /// Row-budget cap (R2.6; default 64). With --multivec-ratio 100 and
    /// --multivec-min-rows equal to this, reproduces fixed-budget mode.
    #[arg(long)]
    multivec_budget: Option<usize>,
    /// Per-doc-type disable list, comma-separated config keys
    /// (e.g. "code,markdown"; R2.6).
    #[arg(long, value_delimiter = ',')]
    multivec_disable_types: Vec<String>,
    /// Per-doc-type enable list, comma-separated config keys —
    /// overrides the shipped default (e.g. "code" re-enables the
    /// default-off type; R2.6).
    #[arg(long, value_delimiter = ',')]
    multivec_enable_types: Vec<String>,
    /// Use a real ONNX embedder from the model registry instead of the
    /// deterministic hashing embedder (in-process only; #67 — e.g.
    /// `--onnx-model bge-m3-int8 --multivec`).
    #[arg(long)]
    onnx_model: Option<String>,
    /// ONNX model directory (default: `~/.local/share/ragnarok/models/<id>`).
    #[arg(long)]
    onnx_model_dir: Option<PathBuf>,
    /// ONNX execution provider (auto/cpu/vulkan/webgpu/…).
    #[arg(long, default_value = "auto")]
    onnx_provider: String,
    /// ONNX inference worker count.
    #[arg(long, default_value_t = 2)]
    onnx_workers: usize,
    /// Disable `[email_dedup] inline_context` excerpt attachment
    /// (R3.5 A/B runs; in-process only).
    #[arg(long)]
    no_inline_context: bool,
    /// Disable email quote dedup entirely (R3.6 dedup-on/off A/B;
    /// in-process only).
    #[arg(long)]
    no_email_dedup: bool,
    /// Document-row selection strategy (R2.7 matrix runs; default
    /// uniform).
    #[arg(long, value_enum)]
    multivec_selection: Option<TokenSelectionArg>,
    /// Extra latency-only query passes (in-process only; R1.6 spike).
    #[arg(long, default_value_t = 1)]
    repeat: usize,
    /// Max in-flight queries on the extra passes (in-process only).
    #[arg(long, default_value_t = 1)]
    concurrency: usize,
    /// Write the run artifact JSON here (default: stdout is human table).
    #[arg(long)]
    out: Option<PathBuf>,
    /// Compare against a previous artifact; exit non-zero on regression.
    #[arg(long)]
    baseline: Option<PathBuf>,
    /// Max allowed recall@10 drop vs baseline (fraction, default 0.005).
    #[arg(long, default_value_t = 0.005)]
    max_recall10_drop: f64,
    /// Max allowed nDCG@10 drop vs baseline (fraction, default 0.005).
    #[arg(long, default_value_t = 0.005)]
    max_ndcg10_drop: f64,

    // ---- baseline provenance (R0.4) ----
    /// Git commit of the measured binary, recorded in the artifact.
    #[arg(long)]
    commit: Option<String>,
    /// Embedder identity, e.g. `hashing` or `onnx:bge-m3`.
    #[arg(long)]
    embedder: Option<String>,
    /// `ragnarok storage-report --json` file embedded in the artifact.
    #[arg(long)]
    storage_report: Option<PathBuf>,
    /// Free-text reproduction notes recorded in the artifact.
    #[arg(long)]
    notes: Option<String>,

    // ---- http target ----
    /// Daemon base URL (required for --target http).
    #[arg(long)]
    url: Option<String>,
    /// Login username (with --password) or ignored when --token is set.
    #[arg(long)]
    user: Option<String>,
    /// Login password.
    #[arg(long)]
    password: Option<String>,
    /// Ready bearer token (session or ragk_… API key).
    #[arg(long)]
    token: Option<String>,
}

fn load_tuning(path: &Option<PathBuf>) -> anyhow::Result<SearchTuning> {
    match path {
        Some(p) => {
            let text = std::fs::read_to_string(p)?;
            let v: toml::Value = toml::from_str(&text)?;
            let search = v
                .get("search")
                .cloned()
                .unwrap_or(toml::Value::Table(Default::default()));
            Ok(toml::Value::try_into(search)?)
        }
        None => Ok(SearchTuning::default()),
    }
}

fn print_human(a: &RunArtifact) {
    println!("eval run: {} (target {})", a.label, a.target);
    if let (Some(p), Some(s)) = (&a.corpus.profile, &a.corpus.seed) {
        println!("corpus: profile={p} seed={s}");
    }
    let m = &a.metrics;
    println!(
        "overall ({} queries): recall@5 {:.4}  recall@10 {:.4}  recall@20 {:.4}  MRR@10 {:.4}  nDCG@10 {:.4}",
        m.queries, m.recall_at_5, m.recall_at_10, m.recall_at_20, m.mrr_at_10, m.ndcg_at_10
    );
    println!("\nper-tag:");
    for (tag, tm) in &a.per_tag {
        println!(
            "  {:<18} n={:<4} r@5 {:.3} r@10 {:.3} r@20 {:.3} mrr {:.3} ndcg {:.3}",
            tag,
            tm.queries,
            tm.recall_at_5,
            tm.recall_at_10,
            tm.recall_at_20,
            tm.mrr_at_10,
            tm.ndcg_at_10
        );
    }
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    tracing_subscriber::fmt()
        .with_writer(std::io::stderr)
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .init();

    let cli = Cli::parse();
    let tuning = load_tuning(&cli.config)?;

    let mut artifact = match cli.target {
        Target::Inprocess => {
            inprocess::run(InprocessRun {
                corpus_dir: cli.corpus.clone(),
                golden_path: cli.golden.clone(),
                label: cli.label.clone(),
                tuning,
                retrieval: RetrievalConfig {
                    bm25: Bm25Config {
                        flavor: cli.bm25_flavor.map(Into::into).unwrap_or_default(),
                        ..Default::default()
                    },
                    ..Default::default()
                },
                multivec: {
                    let mut mv = MultivecConfig {
                        enabled: cli.multivec,
                        ..Default::default()
                    };
                    if let Some(r) = cli.multivec_ratio {
                        mv.budget_ratio_percent = r;
                    }
                    if let Some(m) = cli.multivec_min_rows {
                        mv.min_rows = m;
                    }
                    if let Some(b) = cli.multivec_budget {
                        mv.row_budget = b;
                    }
                    for t in &cli.multivec_disable_types {
                        mv.doc_types.insert(t.clone(), false);
                    }
                    for t in &cli.multivec_enable_types {
                        mv.doc_types.insert(t.clone(), true);
                    }
                    if let Some(s) = cli.multivec_selection {
                        mv.selection = s.into();
                    }
                    mv
                },
                email_dedup: ragnarok_core::EmailDedupConfig {
                    enabled: !cli.no_email_dedup,
                    inline_context: !cli.no_inline_context,
                    ..Default::default()
                },
                onnx: cli.onnx_model.as_ref().map(|id| OnnxEvalOptions {
                    model_id: id.clone(),
                    model_dir: cli.onnx_model_dir.clone().unwrap_or_else(|| {
                        ragnarok_core::config::default_data_dir()
                            .join("models")
                            .join(id)
                    }),
                    provider: cli.onnx_provider.clone(),
                    workers: cli.onnx_workers,
                }),
                repeat: cli.repeat,
                concurrency: cli.concurrency,
            })
            .await?
        }
        Target::Http => {
            let url = cli
                .url
                .clone()
                .ok_or_else(|| anyhow::anyhow!("--target http requires --url"))?;
            let auth = if let Some(t) = &cli.token {
                DaemonAuth::Token(t.clone())
            } else {
                let (Some(u), Some(p)) = (&cli.user, &cli.password) else {
                    anyhow::bail!("--target http requires --token or --user+--password");
                };
                DaemonAuth::Login {
                    username: u.clone(),
                    password: p.clone(),
                }
            };
            daemon::run(DaemonRun {
                base_url: url,
                auth,
                corpus_dir: cli.corpus.clone(),
                golden_path: cli.golden.clone(),
                label: cli.label.clone(),
                tuning,
            })
            .await?
        }
    };

    // Baseline provenance (R0.4): only attached when at least one flag is
    // given, so ad-hoc runs stay clean.
    if cli.commit.is_some()
        || cli.embedder.is_some()
        || cli.storage_report.is_some()
        || cli.notes.is_some()
    {
        let storage = match &cli.storage_report {
            Some(p) => Some(
                serde_json::from_str(&std::fs::read_to_string(p)?)
                    .map_err(|e| anyhow::anyhow!("--storage-report {}: {e}", p.display()))?,
            ),
            None => None,
        };
        // Merge over any provenance the target already attached
        // (in-process runs capture provenance.storage themselves —
        // R2.7); explicit flags win, unset fields keep the target's.
        let prev = artifact.provenance.take();
        artifact.provenance = Some(ragnarok_eval::Provenance {
            commit: cli
                .commit
                .clone()
                .or_else(|| prev.as_ref().and_then(|p| p.commit.clone())),
            embedder: cli
                .embedder
                .clone()
                .or_else(|| prev.as_ref().and_then(|p| p.embedder.clone())),
            storage: storage.or_else(|| prev.as_ref().and_then(|p| p.storage.clone())),
            notes: cli
                .notes
                .clone()
                .or_else(|| prev.as_ref().and_then(|p| p.notes.clone())),
        });
    }

    // ---- baseline regression gate -------------------------------------------
    let mut failed = false;
    if let Some(bp) = &cli.baseline {
        let base_text = std::fs::read_to_string(bp)?;
        let baseline: RunArtifact = serde_json::from_str(&base_text)?;
        let regs = artifact.regressions(&baseline, cli.max_recall10_drop, cli.max_ndcg10_drop);
        println!("\nbaseline: {} ({})", baseline.label, baseline.target);
        println!(
            "  recall@10 {:.4} → {:.4}   ndcg@10 {:.4} → {:.4}",
            baseline.metrics.recall_at_10,
            artifact.metrics.recall_at_10,
            baseline.metrics.ndcg_at_10,
            artifact.metrics.ndcg_at_10
        );
        if regs.is_empty() {
            println!("  no regressions beyond thresholds");
        } else {
            failed = true;
            for r in &regs {
                println!("  REGRESSION: {r}");
            }
        }
    }

    print_human(&artifact);

    match &cli.out {
        Some(p) => {
            std::fs::write(p, serde_json::to_string_pretty(&artifact)? + "\n")?;
            eprintln!("artifact → {}", p.display());
        }
        None => println!("\n{}", serde_json::to_string_pretty(&artifact)?),
    }

    if failed {
        std::process::exit(2);
    }
    Ok(())
}
