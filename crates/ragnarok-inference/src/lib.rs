//! ragnarok-inference — embedding pipeline.
//!
//! Every text chunk is mapped to two representations:
//! * **dense** — model-dim L2-normalized semantic vector
//! * **colbert** — N×`token_dim` token-level matrix for MaxSim late
//!   interaction (ONNX: native hidden width, e.g. 1024 for bge-m3 —
//!   never resampled; synthetic hashing rows are 128d)
//!
//! The hashing-sparse lexical channel was retired in R1.5 — lexical
//! retrieval is real BM25 in `ragnarok-store` (sparse-vector or
//! fulltext flavor).
//!
//! [`HashingEmbedder`] is a deterministic, dependency-free implementation of
//! the [`Embedder`] contract used for development and tests. [`OnnxBgeM3`]
//! (feature `onnx`) runs the real model via ONNX Runtime.

mod embedder;
mod hashing;
pub mod models;
mod pool;
pub mod provision;
pub mod remote;
pub mod rerank;
mod tokenizer;
pub mod tokenselect;

#[cfg(feature = "onnx")]
pub mod ep;
#[cfg(feature = "onnx")]
pub mod gpu_probe;
#[cfg(feature = "onnx")]
pub mod onnx;

pub use embedder::Embedder;
pub use hashing::HashingEmbedder;
pub use models::{model_registry, model_spec, ModelSpec, Pooling, DEFAULT_MODEL_ID};
pub use pool::InferencePool;
pub use provision::{ModelState, ModelStatus, Provisioner, SharedModelStatus};
pub use remote::RemoteEmbedder;
pub use rerank::{LexicalReranker, Reranker};
#[cfg(feature = "onnx")]
pub use tokenizer::SubwordCounter;
pub use tokenizer::{token_id, Token, Tokenizer, SPARSE_VOCAB};

/// Dense embedding dimensionality (BGE-M3).
pub const DENSE_DIM: usize = 1024;
/// Legacy/synthetic token-row dimensionality — the `HashingEmbedder`
/// pseudo-rows and the default [`Embedder::token_dim`]. Real ONNX
/// models report their native hidden width instead (#60).
pub const COLBERT_DIM: usize = 128;

/// Whether this binary was compiled with the `onnx` feature — surfaced by
/// `/inference` so the UI can explain why backend `onnx` can't be started.
pub const ONNX_COMPILED: bool = cfg!(feature = "onnx");
