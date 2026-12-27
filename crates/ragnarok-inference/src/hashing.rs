use crate::embedder::Embedder;
use crate::tokenizer::{splitmix64, token_id, token_seed, Tokenizer};
use crate::tokenselect::{row_budget_for, select_indices, SelectionAux};
use crate::{COLBERT_DIM, DENSE_DIM};
use async_trait::async_trait;
use ragnarok_core::config::MultivecConfig;
use ragnarok_core::{DocType, EmbeddingOutput, TokenEmbeddings};

const DENSE_DOMAIN: u64 = 0x64_65_6e_73_65; // "dense"
const COLBERT_DOMAIN: u64 = 0x63_6f_6c_62_65_72_74; // "colbert"

/// Deterministic, dependency-free embedder fulfilling the [`Embedder`]
/// contract.
///
/// Each token owns a fixed pseudo-random basis vector; the dense embedding is
/// the normalized weighted mean over its tokens. This is *not* a semantic
/// model, but it preserves lexical similarity (texts sharing tokens score
/// higher), which keeps the whole indexing/search pipeline exercisable
/// without a multi-GB model download.
pub struct HashingEmbedder {
    tokenizer: Tokenizer,
    /// Cap on candidate token vectors per text.
    max_colbert_tokens: usize,
    /// `[multivec]` settings — `enabled` gates row production,
    /// `selection`/`row_budget` shape document rows (R2.3).
    multivec: MultivecConfig,
}

impl HashingEmbedder {
    pub fn new(max_colbert_tokens: usize, multivec: MultivecConfig) -> Self {
        HashingEmbedder {
            tokenizer: Tokenizer::new(),
            max_colbert_tokens: max_colbert_tokens.max(1),
            multivec,
        }
    }

    /// Deterministic pseudo-random unit-ish vector for one token.
    fn basis_vector(token: &str, dim: usize, domain: u64, salt: u64) -> Vec<f32> {
        let mut state = token_seed(token, domain) ^ salt;
        (0..dim)
            .map(|_| {
                // map to approx. N(0,1) via sum of two uniforms
                let a = (splitmix64(&mut state) >> 40) as f32 / (1u64 << 24) as f32;
                let b = (splitmix64(&mut state) >> 40) as f32 / (1u64 << 24) as f32;
                a + b - 1.0
            })
            .collect()
    }
}

fn l2_normalize(v: &mut [f32]) {
    let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm > 0.0 {
        v.iter_mut().for_each(|x| *x /= norm);
    }
}

impl Default for HashingEmbedder {
    fn default() -> Self {
        Self::new(
            64,
            MultivecConfig {
                enabled: true,
                ..MultivecConfig::default()
            },
        )
    }
}

#[async_trait]
impl Embedder for HashingEmbedder {
    fn name(&self) -> &'static str {
        "hashing"
    }

    async fn embed(&self, text: &str) -> ragnarok_core::Result<EmbeddingOutput> {
        self.embed_inner(text, false, None).await
    }

    /// Query rows are never selected (R2.3 policy): all candidate rows
    /// survive, capped only by `max_colbert_tokens`.
    async fn embed_query(&self, text: &str) -> ragnarok_core::Result<EmbeddingOutput> {
        self.embed_inner(text, true, None).await
    }

    /// Typed batch (R2.6): per-item doc types drive the adaptive row
    /// budget and per-type enablement.
    async fn embed_batch_typed(
        &self,
        items: &[(String, Option<DocType>)],
    ) -> ragnarok_core::Result<Vec<EmbeddingOutput>> {
        let mut out = Vec::with_capacity(items.len());
        for (t, dt) in items {
            out.push(self.embed_inner(t, false, *dt).await?);
        }
        Ok(out)
    }
}

impl HashingEmbedder {
    async fn embed_inner(
        &self,
        text: &str,
        query: bool,
        doc_type: Option<DocType>,
    ) -> ragnarok_core::Result<EmbeddingOutput> {
        // Row production gate (R2.6): queries follow the master switch
        // only (query rows are never stored — the rescore needs them
        // whenever multivec is on); documents additionally obey the
        // per-doc-type table. Untyped docs resolve as Unknown → the
        // `default` policy key.
        let rows_on = if query {
            self.multivec.enabled
        } else {
            self.multivec
                .enabled_for(doc_type.unwrap_or(DocType::Unknown))
        };
        let tokens = self.tokenizer.token_strings(text);
        if tokens.is_empty() {
            // Keep the contract: return zero-ish but well-formed vectors.
            return Ok(EmbeddingOutput {
                dense: vec![0.0; DENSE_DIM],
                tokens: rows_on.then(|| TokenEmbeddings {
                    rows: vec![vec![0.0; COLBERT_DIM]],
                }),
            });
        }

        // term frequencies — weight the dense basis-vector mean; the
        // hashing-sparse vector channel was retired in R1.5 (real BM25
        // lives in ragnarok-store's bm25 module).
        let mut tf: std::collections::BTreeMap<u32, f32> = std::collections::BTreeMap::new();
        for t in &tokens {
            *tf.entry(token_id(t)).or_insert(0.0) += 1.0;
        }
        let max_tf = tf.values().copied().fold(0.0f32, f32::max).max(1.0);

        // dense: weighted mean of per-token basis vectors
        let mut dense = vec![0.0f32; DENSE_DIM];
        for t in &tokens {
            let id = token_id(t);
            let w = tf[&id] / max_tf;
            let basis = Self::basis_vector(t, DENSE_DIM, DENSE_DOMAIN, 0);
            for (d, b) in dense.iter_mut().zip(basis.iter()) {
                *d += b * w;
            }
        }
        let scale = (tokens.len() as f32).sqrt();
        dense.iter_mut().for_each(|x| *x /= scale);
        l2_normalize(&mut dense);

        // token rows: one deterministic pseudo-vector per token
        // (position salted). Structurally correct but semantically
        // meaningless — plumbing tests only; quality paths never run on
        // the hashing embedder. Pseudo-norms exercise the attention
        // selection path deterministically. Synthetic rows stay 128d
        // (`COLBERT_DIM`) — ONNX rows are native-dim (#60).
        let rows = if rows_on {
            let cands: Vec<(Vec<f32>, f32)> = tokens
                .iter()
                .take(self.max_colbert_tokens)
                .enumerate()
                .map(|(pos, t)| {
                    let mut v = Self::basis_vector(t, COLBERT_DIM, COLBERT_DOMAIN, pos as u64);
                    l2_normalize(&mut v);
                    // deterministic pseudo-salience: varies per token so
                    // Attention selection is exercised, carries no meaning
                    let norm = 1.0 + (token_id(t) % 97) as f32 * 0.01;
                    (v, norm)
                })
                .collect();
            let keep = if query {
                (0..cands.len()).collect()
            } else {
                let norms: Vec<f32> = cands.iter().map(|(_, n)| *n).collect();
                // R2.6: adaptive per-chunk budget, per-doc-type policy
                let budget = row_budget_for(
                    cands.len(),
                    doc_type.unwrap_or(DocType::Unknown),
                    &self.multivec,
                );
                select_indices(
                    cands.len(),
                    budget,
                    self.multivec.selection,
                    &SelectionAux {
                        norms: Some(&norms),
                    },
                )
            };
            keep.into_iter().map(|i| cands[i].0.clone()).collect()
        } else {
            Vec::new()
        };

        Ok(EmbeddingOutput {
            dense,
            tokens: rows_on.then_some(TokenEmbeddings { rows }),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hashing_cfg() -> MultivecConfig {
        MultivecConfig {
            enabled: true,
            ..MultivecConfig::default()
        }
    }

    fn cosine(a: &[f32], b: &[f32]) -> f32 {
        a.iter().zip(b).map(|(x, y)| x * y).sum()
    }

    #[tokio::test]
    async fn contract_dimensions_and_norms() {
        let e = HashingEmbedder::default();
        let t = e
            .embed("the quick brown fox jumps over the lazy dog")
            .await
            .unwrap();
        assert_eq!(t.dense.len(), DENSE_DIM);
        let norm: f32 = t.dense.iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!((norm - 1.0).abs() < 1e-5);
        // R2.6 adaptive budget: 9 tokens * 25% = 2 → min_rows floor 8
        assert_eq!(t.tokens.as_ref().unwrap().rows.len(), 8);
        for row in &t.tokens.as_ref().unwrap().rows {
            assert_eq!(row.len(), COLBERT_DIM);
            let n: f32 = row.iter().map(|x| x * x).sum::<f32>().sqrt();
            assert!((n - 1.0).abs() < 1e-5);
        }
    }

    #[tokio::test]
    async fn deterministic() {
        let e = HashingEmbedder::default();
        let a = e.embed("ragnarok test").await.unwrap();
        let b = e.embed("ragnarok test").await.unwrap();
        assert_eq!(a.dense, b.dense);
        assert_eq!(a.tokens, b.tokens);
    }

    #[tokio::test]
    async fn lexical_similarity_is_preserved() {
        let e = HashingEmbedder::default();
        let a = e.embed("cats are fluffy animals").await.unwrap();
        let b = e.embed("cats are cute animals").await.unwrap();
        let c = e.embed("quantum chromodynamics lecture").await.unwrap();
        let sim_ab = cosine(&a.dense, &b.dense);
        let sim_ac = cosine(&a.dense, &c.dense);
        assert!(sim_ab > sim_ac, "{sim_ab} should exceed {sim_ac}");
    }

    #[tokio::test]
    async fn empty_text_keeps_contract() {
        let e = HashingEmbedder::default();
        let t = e.embed("   ").await.unwrap();
        assert_eq!(t.dense.len(), DENSE_DIM);
        assert_eq!(t.tokens.as_ref().unwrap().rows[0].len(), COLBERT_DIM);
    }

    #[tokio::test]
    async fn colbert_cap() {
        // budget >= candidates → every candidate row survives
        let e = HashingEmbedder::new(4, hashing_cfg());
        let t = e
            .embed("one two three four five six seven eight")
            .await
            .unwrap();
        assert_eq!(t.tokens.as_ref().unwrap().rows.len(), 4);
    }

    #[tokio::test]
    async fn batch_matches_single() {
        let e = HashingEmbedder::default();
        let texts = vec!["alpha".to_string(), "beta".to_string()];
        let batch = e.embed_batch(&texts).await.unwrap();
        assert_eq!(batch.len(), 2);
        assert_eq!(batch[0].dense, e.embed("alpha").await.unwrap().dense);
        assert_eq!(batch[0].tokens, e.embed("alpha").await.unwrap().tokens);
    }

    #[tokio::test]
    async fn multivec_off_skips_token_rows() {
        let e = HashingEmbedder::new(
            64,
            MultivecConfig {
                enabled: false,
                ..MultivecConfig::default()
            },
        );
        let t = e.embed("some text with tokens").await.unwrap();
        assert!(t.tokens.is_none(), "multivec disabled → no token rows");
        assert!(!t.dense.is_empty(), "dense still produced");
    }

    #[tokio::test]
    async fn multivec_on_row_count_matches_tokens() {
        let e = HashingEmbedder::new(64, hashing_cfg());
        let t = e.embed("one two three").await.unwrap();
        let rows = &t.tokens.as_ref().unwrap().rows;
        assert_eq!(rows.len(), 3, "one row per token");
        for row in rows {
            assert_eq!(row.len(), COLBERT_DIM);
        }
    }

    #[tokio::test]
    async fn row_budget_limits_doc_rows() {
        let e = HashingEmbedder::new(
            64,
            MultivecConfig {
                enabled: true,
                selection: ragnarok_core::config::TokenSelection::First,
                row_budget: 3,
                ..MultivecConfig::default()
            },
        );
        let t = e.embed("one two three four five").await.unwrap();
        assert_eq!(t.tokens.as_ref().unwrap().rows.len(), 3);
    }

    #[tokio::test]
    async fn query_rows_are_never_selected() {
        // same budget that truncates docs leaves query rows intact
        let cfg = MultivecConfig {
            enabled: true,
            selection: ragnarok_core::config::TokenSelection::First,
            row_budget: 2,
            ..MultivecConfig::default()
        };
        let e = HashingEmbedder::new(64, cfg);
        let q = e.embed_query("one two three four five").await.unwrap();
        assert_eq!(q.tokens.as_ref().unwrap().rows.len(), 5);
        let d = e.embed("one two three four five").await.unwrap();
        assert_eq!(d.tokens.as_ref().unwrap().rows.len(), 2);
    }

    #[tokio::test]
    async fn typed_batch_applies_doc_type_policy() {
        use ragnarok_core::config::TokenSelection;
        let mut doc_types = std::collections::BTreeMap::new();
        doc_types.insert("code".to_string(), false);
        let cfg = MultivecConfig {
            enabled: true,
            selection: TokenSelection::Uniform,
            row_budget: 64,
            budget_ratio_percent: 100,
            min_rows: 64,
            doc_types,
            ..MultivecConfig::default()
        };
        let e = HashingEmbedder::new(64, cfg);
        let text = "alpha beta gamma delta epsilon zeta eta theta".to_string();
        let out = e
            .embed_batch_typed(&[
                (text.clone(), Some(DocType::Code)),
                (text.clone(), Some(DocType::Email)),
                (text.clone(), None),
            ])
            .await
            .unwrap();
        assert!(
            out[0].tokens.is_none(),
            "disabled doc type → no token rows at all"
        );
        assert_eq!(
            out[1].tokens.as_ref().unwrap().rows.len(),
            8,
            "email: fixed-64 budget, 8 tokens"
        );
        assert_eq!(
            out[2].tokens.as_ref().unwrap().rows.len(),
            8,
            "untyped → Unknown → default policy (enabled)"
        );
        // queries are never gated by doc type
        let q = e.embed_query(&text).await.unwrap();
        assert_eq!(q.tokens.as_ref().unwrap().rows.len(), 8);
    }
}
