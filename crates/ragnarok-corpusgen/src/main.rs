//! `ragnarok-corpusgen` CLI — generate the synthetic eval corpus (R0.3).

use clap::Parser;
use ragnarok_corpusgen::{generate, CorpusConfig, Profile};
use std::path::PathBuf;

#[derive(Parser)]
#[command(
    name = "ragnarok-corpusgen",
    about = "Deterministic synthetic corpus generator (R0.3)"
)]
struct Cli {
    /// Size profile: small (~200 msgs), ci (~1.5k), full (~5k)
    #[arg(long, value_enum, default_value_t = Profile::Ci)]
    profile: Profile,
    /// RNG seed — same seed produces a byte-identical corpus
    #[arg(long, default_value_t = CorpusConfig::default().seed)]
    seed: u64,
    /// Output directory (maildir/ + docs/ + corpus-truth.json)
    #[arg(long, default_value_os_t = PathBuf::from("corpus"))]
    out: PathBuf,
}

fn main() -> anyhow::Result<()> {
    let cli = Cli::parse();
    let cfg = CorpusConfig {
        profile: cli.profile,
        seed: cli.seed,
        out_dir: cli.out.clone(),
    };
    let gen = generate(&cfg)?;
    let s = &gen.truth.stats;
    println!(
        "corpus → {} ({} bytes)",
        cli.out.display(),
        gen.bytes_written
    );
    println!(
        "  {} messages in {} threads, {} fs docs",
        s.messages, s.threads, s.fs_docs
    );
    println!(
        "  {} own / {} quote paragraphs ({} edges), accidental-dup {:.3}%",
        s.own_paragraphs,
        s.quote_paragraphs,
        s.quote_edges,
        s.accidental_duplicate_rate * 100.0
    );
    println!("  truth → {}", cli.out.join("corpus-truth.json").display());
    Ok(())
}
