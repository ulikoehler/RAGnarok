//! Spike helper (R2.1): provision an ONNX registry model, embed JSONL
//! texts, and dump dense + ColBERT token vectors for offline qdrant
//! multivector experiments.
//!
//! Usage:
//!   cargo run -p ragnarok-inference --example dump_colbert -- \
//!     --model-dir /path/to/models/all-minilm-l6 --spec all-minilm-l6 \
//!     --texts texts.jsonl --out vectors.jsonl [--max-colbert-tokens 512]
//!
//! texts.jsonl: {"id": "...", "text": "..."} per line.
//! out:         {"id": "...", "dense": [...], "colbert": [[...], ...]}

use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::PathBuf;

use ragnarok_inference::onnx::OnnxEmbedder;
use ragnarok_inference::{model_spec, provision::Provisioner, Embedder};

fn arg(args: &[String], name: &str) -> Option<String> {
    args.iter()
        .position(|a| a == name)
        .and_then(|i| args.get(i + 1))
        .cloned()
}

#[tokio::main(flavor = "multi_thread")]
async fn main() -> ragnarok_core::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let model_dir = PathBuf::from(arg(&args, "--model-dir").expect("--model-dir"));
    let spec_id = arg(&args, "--spec").expect("--spec");
    let texts_path = PathBuf::from(arg(&args, "--texts").expect("--texts"));
    let out_path = PathBuf::from(arg(&args, "--out").expect("--out"));
    let max_tok: usize = arg(&args, "--max-colbert-tokens")
        .and_then(|s| s.parse().ok())
        .unwrap_or(512);

    let spec = model_spec(&spec_id).expect("unknown model spec");

    // Provision (idempotent — skips when already ready).
    if !Provisioner::ready_in(&model_dir) {
        eprintln!("provisioning {spec_id} -> {}", model_dir.display());
        let prov = Provisioner::for_model(spec, model_dir.clone(), None, None);
        prov.download(None, tokio_util::sync::CancellationToken::new())
            .await?;
    }

    let emb = OnnxEmbedder::load(
        &model_dir,
        spec,
        max_tok,
        "cpu",
        2,
        ragnarok_core::config::MultivecConfig {
            enabled: true,
            ..Default::default()
        },
    )?;

    let file = std::fs::File::open(&texts_path)?;
    let mut ids = Vec::new();
    let mut texts = Vec::new();
    for line in BufReader::new(file).lines() {
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }
        let v: serde_json::Value = serde_json::from_str(&line).expect("input line must be JSON");
        ids.push(v["id"].as_str().unwrap_or("").to_string());
        texts.push(v["text"].as_str().unwrap_or("").to_string());
    }
    eprintln!("embedding {} texts", texts.len());

    let mut w = BufWriter::new(std::fs::File::create(&out_path)?);
    for (i, text) in texts.iter().enumerate() {
        let t = emb.embed(text).await?;
        serde_json::to_writer(
            &mut w,
            &serde_json::json!({"id": ids[i], "dense": t.dense, "colbert": t.tokens.map(|t| t.rows).unwrap_or_default()}),
        )
        .expect("serialize embedding");
        w.write_all(b"\n")?;
        if i % 50 == 0 {
            eprintln!("{i}/{}", texts.len());
        }
    }
    w.flush()?;
    Ok(())
}
