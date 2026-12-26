# R2.6 adaptive-budget + per-doc-type A/B (golden-ci, hashing embedder)

baseline dense+BM25 (no multivec): r@10=0.0626 ndcg@10=0.1491 mrr=0.3143

| arm | r@10 | ndcg@10 | mrr@10 | stored rows | avg rows/chunk |
|---|---|---|---|---|---|
| adaptive-all-types | 0.0646 | 0.1700 | 0.3979 | 62437 | 35.4 |
| adaptive-doc-types-off | 0.0507 | 0.1248 | 0.2785 | 60668 | 35.7 |
| adaptive33 | 0.0651 | 0.1714 | 0.3653 | 75301 | 42.7 |
| adaptive40 | 0.0652 | 0.1699 | 0.3698 | 83762 | 47.5 |
| fixed64-all-types | 0.0747 | 0.1832 | 0.4151 | 105627 | 59.9 |
| fixed64-doc-types-off | 0.0604 | 0.1426 | 0.3335 | 101723 | 59.8 |

## Findings

- Multivec (any config) beats the dense+BM25 baseline on ndcg@10; fixed-64/all-types is the quality ceiling (+23% ndcg vs baseline).
- Adaptive budgets are quality-plateaued across ratio 25–40 (ndcg 0.170–0.171): ratio 25 ships as default — fewest rows at plateau quality.
- vs fixed-64 at iso doc-types: adaptive saves ~41% of stored token rows (62k vs 106k) for ~7% relative nDCG (0.170 vs 0.183). Not strictly iso-quality — a deliberate storage/quality trade; `budget_ratio_percent=100, min_rows=row_budget` reproduces fixed mode exactly.
- Per-doc-type: disabling `code` is a large quality LOSS (fs-doc ndcg 0.107→0.029, overall ndcg 0.170→0.125) — shipped default enables every type. The mechanism exists for corpus-specific opt-outs.
- Row distribution (adaptive, all types): email avg 37.9, markdown 26.7, text 12.9, code 29.0 rows/chunk; p95=64 (cap).
