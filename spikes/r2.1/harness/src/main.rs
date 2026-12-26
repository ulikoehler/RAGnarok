//! R2.1 spike fixture generator (issue #21).
//!
//! Walks a corpusgen corpus (maildir + docs), parses every document with
//! the real parser registry, embeds each document's full text with
//! bge-m3-int8 via ONNX Runtime, and dumps per-document token-level
//! vectors at native 1024d plus the production 128d strided resample.
//!
//! Output (`--out`):
//!   manifest.json    [{path, n_rows, tokens}]
//!   rows1024.bin     per doc: u32 n_rows LE + n_rows*1024 f32 LE
//!   rows128.bin      same records, 128 dims (resample_row-equivalent)
//!   norms.bin        per doc: u32 n + n f32 — PRE-normalization row
//!                    L2 norms (the R2.3 attention-salience signal;
//!                    destroyed by normalization so captured in-pass)
//!   queries.json     golden queries + relevance map (copied through)
//!   qrows1024.bin / qrows128.bin   per query, same record format
//!
//! Usage:
//!   r21-harness embed --corpus corpus --model-dir ~/.local/share/ragnarok/models/bge-m3-int8 \
//!       --golden crates/ragnarok-eval/golden/golden-ci.jsonl --out spikes/r2.1/fixtures

use anyhow::{Context, Result};
use clap::{Parser, Subcommand};
use ort::session::Session;
use ort::value::Tensor;
use ragnarok_core::ParsedDocument;
use ragnarok_corpusgen::{CorpusConfig, Profile};
use ragnarok_crawler::parsers::Parser as CrawlerParser;
use ragnarok_crawler::parsers::{default_registry, parse_with, EmailParser};
use ragnarok_crawler::preprocess;
use ragnarok_inference::models::model_spec;
use std::io::Write;
use std::path::{Path, PathBuf};
use tokenizers::{Tokenizer, TruncationParams};

#[derive(Parser)]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Generate corpus (if needed), parse docs, embed, dump vectors.
    Embed {
        /// Corpus root (maildir/, docs/, corpus-truth.json).
        #[arg(long, default_value = "corpus")]
        corpus: PathBuf,
        /// Provisioned model dir (tokenizer.json + onnx graph).
        #[arg(long)]
        model_dir: PathBuf,
        /// Model spec id from the registry.
        #[arg(long, default_value = "bge-m3-int8")]
        model: String,
        /// Golden JSONL — queries get embedded too.
        #[arg(long)]
        golden: PathBuf,
        /// Output directory for bins + manifests.
        #[arg(long)]
        out: PathBuf,
        /// Docs per forward batch.
        #[arg(long, default_value_t = 8)]
        batch: usize,
        /// Cap token rows per document (0 = model max_seq).
        #[arg(long, default_value_t = 0)]
        max_rows: usize,
    },
}

/// One text-bearing document ready for embedding.
struct DocText {
    /// Corpus-relative path matching golden `relevant[].doc`.
    path: String,
    text: String,
}

fn collect_corpus(corpus: &Path) -> Result<Vec<DocText>> {
    let mut docs = Vec::new();
    let registry = default_registry(None);
    let email = EmailParser;

    let push_parsed = |rel: String, parsed: ParsedDocument, docs: &mut Vec<DocText>| {
        let text = parsed
            .blocks
            .iter()
            .map(|b| preprocess::clean(&b.text))
            .collect::<Vec<_>>()
            .join("\n\n");
        if !text.trim().is_empty() {
            docs.push(DocText {
                path: rel.clone(),
                text,
            });
        }
        // attachments become child docs, same as the pipeline's #att: cascade
        for att in &parsed.attachments {
            if let Ok(child) = parse_with(&registry, Path::new(&att.filename), &att.bytes) {
                let ctext = child
                    .blocks
                    .iter()
                    .map(|b| preprocess::clean(&b.text))
                    .collect::<Vec<_>>()
                    .join("\n\n");
                if !ctext.trim().is_empty() {
                    docs.push(DocText {
                        path: format!("{rel}#att:{}", att.filename),
                        text: ctext,
                    });
                }
            }
        }
    };

    // maildir: every regular file is an RFC-822 message (folders have no ext)
    let maildir = corpus.join("maildir");
    for entry in walk(&maildir)? {
        let rel = entry
            .strip_prefix(corpus)
            .unwrap()
            .to_string_lossy()
            .replace('\\', "/");
        let bytes = std::fs::read(&entry)?;
        if let Ok(parsed) = email.parse(&entry, &bytes) {
            push_parsed(rel, parsed, &mut docs);
        }
    }
    // docs/: extension dispatch
    let docsdir = corpus.join("docs");
    for entry in walk(&docsdir)? {
        let rel = entry
            .strip_prefix(corpus)
            .unwrap()
            .to_string_lossy()
            .replace('\\', "/");
        let bytes = std::fs::read(&entry)?;
        if let Ok(parsed) = parse_with(&registry, &entry, &bytes) {
            push_parsed(rel, parsed, &mut docs);
        }
    }
    docs.sort_by(|a, b| a.path.cmp(&b.path));
    Ok(docs)
}

fn walk(dir: &Path) -> Result<Vec<PathBuf>> {
    let mut out = Vec::new();
    if !dir.is_dir() {
        return Ok(out);
    }
    let mut stack = vec![dir.to_path_buf()];
    while let Some(d) = stack.pop() {
        for e in std::fs::read_dir(&d)? {
            let p = e?.path();
            if p.is_dir() {
                stack.push(p);
            } else if p.is_file() {
                out.push(p);
            }
        }
    }
    out.sort();
    Ok(out)
}

/// L2-normalize in place (rows are cosine-scored downstream).
fn l2_normalize(v: &mut [f32]) {
    let n = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    if n > 0.0 {
        v.iter_mut().for_each(|x| *x /= n);
    }
}

/// Same strided resample as `onnx.rs::resample_row` (1024 -> 128).
fn resample_128(row: &[f32]) -> Vec<f32> {
    const D: usize = 128;
    let mut out = Vec::with_capacity(D);
    for i in 0..D {
        out.push(row[i * row.len() / D]);
    }
    l2_normalize(&mut out);
    out
}

/// Per-document embedding: L2-normalized 1024d token rows plus each
/// row's PRE-normalization L2 norm (the R2.3 attention signal).
type DocRows = (Vec<Vec<f32>>, Vec<f32>);

struct OrtRunner {
    session: std::sync::Mutex<Session>,
    tokenizer: Tokenizer,
    max_seq: usize,
}

impl OrtRunner {
    fn load(model_dir: &Path, spec_id: &str, batch: usize) -> Result<Self> {
        let spec =
            model_spec(spec_id).ok_or_else(|| anyhow::anyhow!("unknown model spec {spec_id}"))?;
        let graph = [
            "model_quantized.onnx",
            "model_int8.onnx",
            "model_uint8.onnx",
            "model_optimized.onnx",
            "model.onnx",
        ]
        .iter()
        .map(|f| model_dir.join(f))
        .find(|p| p.exists())
        .context("no onnx graph in model dir")?;
        let env = ort::init()
            .build()
            .map_err(|e| anyhow::anyhow!("ort env: {e}"))?;
        let eps = ragnarok_inference::ep::execution_providers("cpu")
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        let intra = (num_cpus() / batch.max(1)).max(1);
        let session = Session::builder(&env)
            .map_err(|e| anyhow::anyhow!("ort builder: {e}"))?
            .with_execution_providers(&eps)
            .map_err(|e| anyhow::anyhow!("ort providers: {e}"))?
            .with_intra_threads(intra)
            .map_err(|e| anyhow::anyhow!("ort threads: {e}"))?
            .commit_from_file(&graph)
            .map_err(|e| anyhow::anyhow!("ort load: {e}"))?;
        let mut tokenizer = Tokenizer::from_file(model_dir.join("tokenizer.json"))
            .map_err(|e| anyhow::anyhow!("tokenizer: {e}"))?;
        tokenizer
            .with_truncation(Some(TruncationParams {
                max_length: spec.max_seq,
                ..Default::default()
            }))
            .map_err(|e| anyhow::anyhow!("truncation: {e}"))?;
        tracing::info!(graph = %graph.display(), max_seq = spec.max_seq,
            "r21 harness session ready");
        Ok(Self {
            session: std::sync::Mutex::new(session),
            tokenizer,
            max_seq: spec.max_seq,
        })
    }

    /// Embed `texts` -> per-text token rows at native hidden dim,
    /// L2-normalized, REAL tokens only (attention_mask=1 AND
    /// special_tokens_mask=0 — same semantics as onnx.rs post-R2.2).
    /// Also returns each row's PRE-normalization L2 norm — the
    /// attention/salience proxy R2.3 measures (norms are destroyed by
    /// normalization, so they must be captured in the same pass).
    fn embed_batch(&self, texts: &[String]) -> Result<Vec<DocRows>> {
        let mut items = Vec::with_capacity(texts.len());
        for t in texts {
            let enc = self
                .tokenizer
                .encode(t.as_str(), true)
                .map_err(|e| anyhow::anyhow!("tokenize: {e}"))?;
            let ids: Vec<i64> = enc.get_ids().iter().map(|&x| x as i64).collect();
            let mask: Vec<i64> = enc.get_attention_mask().iter().map(|&x| x as i64).collect();
            let special: Vec<i64> = enc
                .get_special_tokens_mask()
                .iter()
                .map(|&x| x as i64)
                .collect();
            let n = mask.iter().filter(|&&m| m > 0).count();
            items.push((ids, mask, special, n));
        }
        let b = items.len();
        let s = items
            .iter()
            .map(|(ids, _, _, _)| ids.len())
            .max()
            .unwrap_or(0);
        if s == 0 {
            return Ok(Vec::new());
        }
        let mut ids = vec![0i64; b * s];
        let mut mask = vec![0i64; b * s];
        for (i, (ti, tm, _, _)) in items.iter().enumerate() {
            ids[i * s..i * s + ti.len()].copy_from_slice(ti);
            mask[i * s..i * s + tm.len()].copy_from_slice(tm);
        }
        let shape = vec![b as i64, s as i64];
        let ids_t =
            Tensor::from_array((shape.clone(), ids)).map_err(|e| anyhow::anyhow!("tensor: {e}"))?;
        let mask_t =
            Tensor::from_array((shape, mask)).map_err(|e| anyhow::anyhow!("tensor: {e}"))?;
        let mut session = self.session.lock().unwrap();
        let outputs = session
            .run(vec![
                ("input_ids".to_string(), ids_t),
                ("attention_mask".to_string(), mask_t),
            ])
            .map_err(|e| anyhow::anyhow!("ort run: {e}"))?;
        let (out_shape, data) = outputs
            .get("last_hidden_state")
            .and_then(|o| o.try_extract_tensor::<f32>().ok())
            .context("no last_hidden_state output")?;
        let dims: Vec<usize> = out_shape.iter().map(|&d| d as usize).collect();
        anyhow::ensure!(dims.len() == 3, "expected [B,S,H], got {dims:?}");
        let h = dims[2];
        let mut result: Vec<DocRows> = Vec::with_capacity(b);
        for (i, (_, _, _, n)) in items.iter().enumerate() {
            let base = i * s * h;
            let mut rows = Vec::with_capacity(*n);
            let mut norms = Vec::with_capacity(*n);
            for t in 0..*n {
                let raw = &data[base + t * h..base + (t + 1) * h];
                // skip special tokens ([CLS]/[SEP]) — same filter as
                // onnx.rs::extract_colbert post-R2.2
                if items[i].2.get(t).copied().unwrap_or(1) != 0 {
                    continue;
                }
                let norm: f32 = raw.iter().map(|x| x * x).sum::<f32>().sqrt();
                let mut row = raw.to_vec();
                l2_normalize(&mut row);
                rows.push(row);
                norms.push(norm);
            }
            result.push((rows, norms));
        }
        Ok(result)
    }
}

fn num_cpus() -> usize {
    std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
}

struct BinWriter {
    f1024: std::fs::File,
    f128: std::fs::File,
    fnorms: std::fs::File,
}

impl BinWriter {
    /// rows1024: normalized rows; norms: pre-normalization L2 norm per
    /// row (same order/count) — the R2.3 attention-salience signal.
    fn write_doc(&mut self, rows1024: &[Vec<f32>], norms: &[f32]) -> Result<()> {
        let n = rows1024.len() as u32;
        anyhow::ensure!(n as usize == norms.len(), "row/norm count mismatch");
        self.f1024.write_all(&n.to_le_bytes())?;
        for r in rows1024 {
            for &x in r {
                self.f1024.write_all(&x.to_le_bytes())?;
            }
        }
        self.f128.write_all(&n.to_le_bytes())?;
        for r in rows1024 {
            let r128 = resample_128(r);
            for &x in &r128 {
                self.f128.write_all(&x.to_le_bytes())?;
            }
        }
        self.fnorms.write_all(&n.to_le_bytes())?;
        for &x in norms {
            self.fnorms.write_all(&x.to_le_bytes())?;
        }
        Ok(())
    }
}

#[tokio::main(flavor = "multi_thread")]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_writer(std::io::stderr)
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| "info".into()),
        )
        .init();

    let cli = Cli::parse();
    match cli.cmd {
        Cmd::Embed {
            corpus,
            model_dir,
            model,
            golden,
            out,
            batch,
            max_rows,
        } => embed(corpus, model_dir, model, golden, out, batch, max_rows).await,
    }
}

async fn embed(
    corpus: PathBuf,
    model_dir: PathBuf,
    model: String,
    golden: PathBuf,
    out: PathBuf,
    batch: usize,
    max_rows: usize,
) -> Result<()> {
    if !corpus.join("corpus-truth.json").exists() {
        let empty = std::fs::read_dir(&corpus)
            .map(|mut i| i.next().is_none())
            .unwrap_or(true);
        if empty {
            tracing::info!("generating ci corpus into {}", corpus.display());
            let gen = ragnarok_corpusgen::generate(&CorpusConfig {
                profile: Profile::Ci,
                seed: 0x52A0_3C0E,
                out_dir: corpus.clone(),
            })?;
            tracing::info!(bytes = gen.bytes_written, "corpus generated");
        } else {
            anyhow::ensure!(
                corpus.join("maildir").is_dir() || corpus.join("docs").is_dir(),
                "corpus {} has no corpus-truth.json and no maildir/docs",
                corpus.display()
            );
        }
    }

    let docs = collect_corpus(&corpus)?;
    tracing::info!(docs = docs.len(), "documents collected");
    anyhow::ensure!(!docs.is_empty(), "no documents parsed");

    let spec = model_spec(&model).context("unknown model")?;
    let runner = std::sync::Arc::new(OrtRunner::load(&model_dir, &model, batch)?);
    std::fs::create_dir_all(&out)?;

    let mut manifest = Vec::with_capacity(docs.len());
    let mut bw = BinWriter {
        f1024: std::fs::File::create(out.join("rows1024.bin"))?,
        f128: std::fs::File::create(out.join("rows128.bin"))?,
        fnorms: std::fs::File::create(out.join("norms.bin"))?,
    };

    let cap = if max_rows > 0 {
        max_rows
    } else {
        runner.max_seq
    };
    for (bi, chunk) in docs.chunks(batch).enumerate() {
        let texts: Vec<String> = chunk.iter().map(|d| d.text.clone()).collect();
        let rows = tokio::task::spawn_blocking({
            let texts = texts.clone();
            let runner = runner.clone();
            move || runner.embed_batch(&texts)
        })
        .await??;
        for (doc, (mut rows1024, norms)) in chunk.iter().zip(rows) {
            rows1024.truncate(cap);
            let norms = &norms[..rows1024.len().min(norms.len())];
            manifest.push(serde_json::json!({
                "path": doc.path,
                "n_rows": rows1024.len(),
            }));
            bw.write_doc(&rows1024, norms)?;
        }
        if bi % 20 == 0 {
            tracing::info!(
                done = (bi + 1) * batch.min(chunk.len()),
                total = docs.len(),
                "embedded"
            );
        }
    }
    std::fs::write(
        out.join("manifest.json"),
        serde_json::to_string_pretty(&manifest)?,
    )?;
    tracing::info!(docs = manifest.len(), "doc vectors written");

    // ---- queries ---------------------------------------------------------
    let golden_text = std::fs::read_to_string(&golden)?;
    let mut queries = Vec::new();
    for line in golden_text.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let v: serde_json::Value = serde_json::from_str(line)?;
        queries.push(serde_json::json!({
            "query": v["query"],
            "relevant": v["relevant"],
            "tags": v["tags"],
        }));
    }
    let qtexts: Vec<String> = queries
        .iter()
        .map(|q| format!("{}{}", spec.query_prefix, q["query"].as_str().unwrap()))
        .collect();
    let mut qmanifest = Vec::new();
    let mut qw = BinWriter {
        f1024: std::fs::File::create(out.join("qrows1024.bin"))?,
        f128: std::fs::File::create(out.join("qrows128.bin"))?,
        // query norms are not needed downstream (queries keep all
        // rows — R2.3 policy) but keep the format symmetric
        fnorms: std::fs::File::create(out.join("qnorms.bin"))?,
    };
    for chunk in qtexts.chunks(batch) {
        let rows = tokio::task::spawn_blocking({
            let texts = chunk.to_vec();
            let runner = runner.clone();
            move || runner.embed_batch(&texts)
        })
        .await??;
        for (rows1024, norms) in rows {
            qmanifest.push(serde_json::json!({"n_rows": rows1024.len()}));
            qw.write_doc(&rows1024, &norms)?;
        }
    }
    std::fs::write(
        out.join("queries.json"),
        serde_json::to_string_pretty(&serde_json::json!({
            "queries": queries,
            "rows": qmanifest,
        }))?,
    )?;
    tracing::info!(queries = queries.len(), "query vectors written");
    Ok(())
}
