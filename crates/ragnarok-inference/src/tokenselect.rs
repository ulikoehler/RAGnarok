//! Token-row selection for multivec (late-interaction) embeddings (R2.3).
//!
//! Document chunks carry hundreds of token rows; storing/scoring all of
//! them is the storage problem this epic exists to solve. Selection is a
//! pure postprocessing stage over the embedder's token rows: given the
//! candidate rows (one per real, non-special token) and a row budget,
//! pick which rows survive. Query-side rows are NEVER selected — queries
//! are short, MaxSim is query-row-sensitive, and query rows are never
//! stored, so keeping all of them is free (see `Embedder::embed_query`
//! call sites — they bypass this module entirely).
//!
//! Strategies (`[multivec] selection`):
//! - `first` — the first `budget` rows. Control group / legacy behavior.
//! - `uniform` — `budget` evenly-spaced rows across the sequence.
//!   Coverage without any model signal; the honest baseline.
//! - `attention` — top-`budget` rows by PRE-normalization L2 norm of the
//!   native hidden-state row. BGE-family models concentrate information
//!   in high-norm token embeddings (punctuation/stopword rows shrink);
//!   the sweep in `spikes/r2.1` measures whether the proxy holds on our
//!   data before it can become the default.
//!
//! Determinism: ties break by lowest position; output indices are
//! ascending so the selected row order is always document order.

use ragnarok_core::config::TokenSelection;

/// Auxiliary signals a strategy may consult. `norms` is the
/// pre-normalization L2 norm of each candidate's NATIVE hidden-state
/// row, parallel to `rows` — required by [`TokenSelection::Attention`],
/// ignored by the others. Normalization destroys this signal, so
/// embedders must capture it before L2-normalizing rows.
pub struct SelectionAux<'a> {
    pub norms: Option<&'a [f32]>,
}

/// Select up to `budget` row indices from `n_candidates` candidates.
/// Always returns ascending indices; fewer than `budget` only when the
/// candidate pool is smaller (no padding/inflation).
pub fn select_indices(
    n_candidates: usize,
    budget: usize,
    strategy: TokenSelection,
    aux: &SelectionAux<'_>,
) -> Vec<usize> {
    let budget = budget.min(n_candidates);
    if budget == 0 || n_candidates == 0 {
        return Vec::new();
    }
    if budget >= n_candidates {
        return (0..n_candidates).collect();
    }
    let mut idx: Vec<usize> = match strategy {
        TokenSelection::First => (0..budget).collect(),
        TokenSelection::Uniform => {
            if budget == 1 {
                vec![0]
            } else {
                (0..budget)
                    .map(|i| {
                        ((i as f64 * (n_candidates - 1) as f64) / (budget - 1) as f64).round()
                            as usize
                    })
                    .collect()
            }
        }
        TokenSelection::Attention => {
            let norms = aux.norms.expect("attention selection requires aux.norms");
            assert_eq!(
                norms.len(),
                n_candidates,
                "norms must be parallel to candidate rows"
            );
            let mut order: Vec<usize> = (0..n_candidates).collect();
            // stable sort by (-norm, index): highest norm first, ties
            // keep document order
            order.sort_by(|&a, &b| norms[b].total_cmp(&norms[a]).then(a.cmp(&b)));
            order.truncate(budget);
            order
        }
    };
    idx.sort_unstable();
    idx.dedup();
    idx
}

/// Row-level convenience wrapper: returns the selected rows (cloned).
/// Prefer [`select_indices`] when the caller already holds parallel
/// per-row data (e.g. native-dim rows + norms) to avoid the clone.
pub fn select(
    rows: &[Vec<f32>],
    budget: usize,
    strategy: TokenSelection,
    aux: &SelectionAux<'_>,
) -> Vec<Vec<f32>> {
    select_indices(rows.len(), budget, strategy, aux)
        .into_iter()
        .map(|i| rows[i].clone())
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn norms_for_positions(n: usize, high: &[usize]) -> Vec<f32> {
        (0..n)
            .map(|i| if high.contains(&i) { 10.0 } else { 1.0 } + i as f32 * 1e-6)
            .collect()
    }

    #[test]
    fn first_takes_prefix() {
        let idx = select_indices(10, 4, TokenSelection::First, &SelectionAux { norms: None });
        assert_eq!(idx, vec![0, 1, 2, 3]);
    }

    #[test]
    fn uniform_spreads_evenly() {
        let idx = select_indices(
            10,
            4,
            TokenSelection::Uniform,
            &SelectionAux { norms: None },
        );
        // positions ~0,3,6,9
        assert_eq!(idx, vec![0, 3, 6, 9]);
        // endpoints always included for full coverage
        assert_eq!(*idx.first().unwrap(), 0);
        assert_eq!(*idx.last().unwrap(), 9);
    }

    #[test]
    fn uniform_single_picks_first() {
        let idx = select_indices(
            10,
            1,
            TokenSelection::Uniform,
            &SelectionAux { norms: None },
        );
        assert_eq!(idx, vec![0]);
    }

    #[test]
    fn attention_picks_high_norm_rows_in_order() {
        // high-norm rows at positions 2, 5, 7 out of 10, budget 3
        let norms = norms_for_positions(10, &[2, 5, 7]);
        let idx = select_indices(
            10,
            3,
            TokenSelection::Attention,
            &SelectionAux {
                norms: Some(&norms),
            },
        );
        assert_eq!(idx, vec![2, 5, 7], "selected rows keep doc order");
    }

    #[test]
    fn attention_ties_break_by_position() {
        // all norms equal → lowest positions win, deterministically
        let norms = vec![1.0f32; 10];
        let a = select_indices(
            10,
            3,
            TokenSelection::Attention,
            &SelectionAux {
                norms: Some(&norms),
            },
        );
        let b = select_indices(
            10,
            3,
            TokenSelection::Attention,
            &SelectionAux {
                norms: Some(&norms),
            },
        );
        assert_eq!(a, b);
        assert_eq!(a, vec![0, 1, 2]);
    }

    #[test]
    fn budget_larger_than_pool_returns_all() {
        for s in [
            TokenSelection::First,
            TokenSelection::Uniform,
            TokenSelection::Attention,
        ] {
            let norms = vec![1.0f32; 3];
            let idx = select_indices(
                3,
                64,
                s,
                &SelectionAux {
                    norms: Some(&norms),
                },
            );
            assert_eq!(idx, vec![0, 1, 2]);
        }
    }

    #[test]
    fn budget_zero_and_empty_pool() {
        assert!(
            select_indices(10, 0, TokenSelection::First, &SelectionAux { norms: None }).is_empty()
        );
        assert!(
            select_indices(0, 4, TokenSelection::First, &SelectionAux { norms: None }).is_empty()
        );
    }

    #[test]
    fn select_rows_matches_indices() {
        let rows: Vec<Vec<f32>> = (0..10).map(|i| vec![i as f32]).collect();
        let out = select(
            &rows,
            3,
            TokenSelection::Uniform,
            &SelectionAux { norms: None },
        );
        assert_eq!(out, vec![vec![0.0], vec![5.0], vec![9.0]]);
    }
}
