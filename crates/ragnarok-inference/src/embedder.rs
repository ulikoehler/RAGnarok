use async_trait::async_trait;
use ragnarok_core::{DocType, EmbeddingOutput, Result};

/// Produces the embedding representation for a text.
///
/// Contract for all implementations:
/// * `dense` is exactly [`Embedder::dense_dim`] elements and L2-normalized.
/// * every token row has [`Embedder::token_dim`] elements, L2-normalized.
///   ONNX backends emit NATIVE hidden-dim rows (no strided resampling,
///   #60); the synthetic hashing backend keeps its 128d pseudo-rows.
/// * embedding the same text twice yields identical output (deterministic),
///   so re-indexed documents stay comparable.
#[async_trait]
pub trait Embedder: Send + Sync {
    /// Human-readable backend name for telemetry/logging.
    fn name(&self) -> &'static str;

    /// Dense vector dimensionality — the vector store is created with
    /// this size. Defaults to BGE-M3's 1024; other registry models
    /// report their own (e5-small → 384, e5-base → 768, …).
    fn dense_dim(&self) -> usize {
        crate::DENSE_DIM
    }

    /// Width of each late-interaction token row — the qdrant `colbert`
    /// multivector schema is created with this dimension. ONNX models
    /// return their native hidden width (`ModelSpec::token_dim`, e.g.
    /// 1024 for bge-m3); synthetic/hashing rows stay at 128.
    fn token_dim(&self) -> usize {
        crate::COLBERT_DIM
    }

    /// Real model-tokenizer token count for `text` when the backend has
    /// one (#67 token-savings accounting). `None` for synthetic/remote
    /// backends — callers must label whitespace-word estimates as such.
    fn count_tokens(&self, _text: &str) -> Option<usize> {
        None
    }

    /// Embed a single document/chunk text.
    async fn embed(&self, text: &str) -> Result<EmbeddingOutput>;

    /// Embed a search query. Identical to [`Embedder::embed`] except for
    /// models trained with role prefixes (E5 `query:`/`passage:`, BGE-en
    /// instruction) — those prepend the query prefix here and the
    /// document prefix in `embed`/`embed_batch`.
    async fn embed_query(&self, text: &str) -> Result<EmbeddingOutput> {
        self.embed(text).await
    }

    /// Embed a batch. Default implementation is sequential; backends with
    /// real batching (ONNX) should override.
    async fn embed_batch(&self, texts: &[String]) -> Result<Vec<EmbeddingOutput>> {
        let mut out = Vec::with_capacity(texts.len());
        for t in texts {
            out.push(self.embed(t).await?);
        }
        Ok(out)
    }

    /// Embed a batch where each item carries its document type (R2.6):
    /// multivec row budgets are per-doc-type (`row_budget_for`) and a
    /// disabled type produces no token rows at all. `None` means
    /// untyped — treated as [`DocType::Unknown`], which resolves
    /// through the `default` policy key. Backends without per-type
    /// policy can ignore the tags; the default forwards to
    /// [`Embedder::embed_batch`]. Order is preserved.
    async fn embed_batch_typed(
        &self,
        items: &[(String, Option<DocType>)],
    ) -> Result<Vec<EmbeddingOutput>> {
        let texts: Vec<String> = items.iter().map(|(t, _)| t.clone()).collect();
        self.embed_batch(&texts).await
    }

    /// When a GPU execution provider was abandoned mid-run, the reason —
    /// surfaced via `/inference` and persisted so later restarts skip the
    /// dead device instead of crashing into it again.
    fn gpu_dead(&self) -> Option<String> {
        None
    }

    /// Execution provider actually in use — e.g.
    /// `WebGpuExecutionProvider` or `cpu` after a GPU fallback.
    fn provider_label(&self) -> Option<String> {
        None
    }
}
