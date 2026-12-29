# Soft-Impute Rank Sweep Across Score-Matrix Snapshots

Compares held-out Soft-Impute SVD rank-error curves (raw space and logit space,
10 seeds × 3 per-model folds, ranks 1–10) across three chronological snapshots
of the BenchPress score matrix under the same 15-benchmark / 8-model filter:

- **April 2026** (`84 × 133`, 2,604 observed cells, 23.3% fill)
- **August 2026** (`129 × 253`, 4,905 observed cells, 15.0% fill)
- **December 2026** (`276 × 696`, 16,040 observed cells, 8.3% fill)

## Iteration budget (`max_iter=500`)

`run.py` defaults to `max_iter=500` across all three snapshots because the
sparser December 2026 matrix (8.3% fill) converges more slowly under the
100-iteration default used for the main April matrix in
`experiments/sec3_low_rank/low_rank_structure/rank_sweep/run.py`. April and
August retain their rank-2 minima under both 100 and 500 iterations.

## Reproduce

```bash
python run.py \
  --april-json /path/to/april_2026.json \
  --august-json /path/to/august_2026.json \
  --december-json /path/to/december_2026.json \
  --max-iter 500 \
  --workers 32

python plot.py
```

Outputs `results.json` (recording input SHA-256 hashes, snapshot dimensions,
and per-rank MedAPE/MedAE) and `figures/bp_rank_ucurve_snapshots.pdf`.
