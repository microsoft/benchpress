# Score-Matrix Snapshot Evolution: Domains, Top Factors, and Rank Ablations

Companion analysis to `../rank_sweep_snapshots/` for Appendix B.3
(`app:rank_geometry`) of the ICLR 2027 manuscript. Uses the same three
chronological score-matrix snapshots under the canonical 15-benchmark / 8-model
filter:

- **April 2026** (`84 × 133`, 2,604 observed cells, 23.3% fill)
- **August 2026** (`129 × 253`, 4,905 observed cells, 15.0% fill)
- **December 2026** (`276 × 696`, 16,040 observed cells, 8.3% fill)

## Paper mapping

- Appendix B.3 (`app:rank_geometry`):
  1. **Domain expansion table**: benchmark counts and observed-cell shares across
     12 broad capability domains from April to August to December 2026.
  2. **Factor evolution paragraph**: SVD of column-standardized Logit Bias ALS
     completions (`lam=0.1`) at `rank=2` (matching main-body Table 2) and
     `rank=4` (matching December's logit Soft-Impute minimum), plus
     completion-free per-benchmark Spearman checks and per-domain loading means.
     The December PC3 and PC4 table (`tab:snapshot_factors`) is generated in the
     `submission` repo by
     `benchpress/agent_artifacts/dec2026_replication/tools/factor_extremes.py`.
  3. **Causal rank ablations**: Soft-Impute SVD rank sweeps (same 10 seeds × 3
     per-model folds, `max_iter=500`, raw + logit space as
     `rank_sweep_snapshots/run.py`) separating observation count, model-pool
     diversification, and benchmark-domain expansion between August and
     December 2026.

## How to run

```bash
python run.py \
  --april-json /path/to/april_2026.json \
  --august-json /path/to/august_2026.json \
  --december-json /path/to/december_2026.json \
  --max-iter 500 \
  --workers 24
```

## Outputs

- `results.json`: SHA-256 input hashes, snapshot metadata, domain breakdown,
  rank-2 and rank-4 factor loadings + domain summaries, and the four December
  causal rank ablations.
