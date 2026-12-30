# Section 4.2 Method Comparison

## Paper mapping

- Main text: `\Cref{sec:method_comparison}`, `\Cref{tab:top15}`
- Appendix: `\Cref{fig:transform_method_grid}` and `\Cref{tab:full_grid}`
- Appendix script: `experiments/appendix_c_sec4_methods/method_comparison/gen_full_table.py` reads this directory's `results.json`

## Purpose

Evaluate the full transform-by-method grid under the shared per-model holdout folds. The grid covers seven feature transforms and twelve prediction methods: mean baselines, KNN baselines, BenchReg, ModelReg, Soft-Impute, Bias ALS, NMF, PMF, Nuclear Norm, and MLP. This experiment is prediction-first: every shard saves full prediction matrices before any metric aggregation, so score-error metrics and coverage can be recomputed without rerunning predictors.

## How to run

This is a 329-shard sweep over `(transform, method, hyperparameter)`. Each shard runs all 30 shared folds and writes one `.npz` file under `predictions/`. Run sequentially (slow), in a local process pool, or distribute over a CPU cluster.

```bash
# Confirm the current matrix and ordered benchmark-metric semantics before
# reusing or generating prediction shards.
python - <<'PY'
from benchpress.evaluation_harness import (
    BENCH_IDS,
    BENCH_METRICS,
    M_FULL,
    benchmark_metric_identity_sha256,
    matrix_identity_sha256,
)

matrix_identity = matrix_identity_sha256(M_FULL)
metric_identity = benchmark_metric_identity_sha256(BENCH_METRICS, BENCH_IDS)
assert M_FULL.shape == (129, 253)
assert matrix_identity == (
    "4d882cce44ff1d20c9fbada545a21a6dadf4bb8e3eb1a989f9d93bfed38bef25"
)
assert metric_identity == (
    "96713a65a02bb93f7ee6668b0421cff189e88de5264a8ca6c99e7c05c2a74566"
)
print("matrix_identity_sha256:", matrix_identity)
print("benchmark_metric_identity_sha256:", metric_identity)
PY

# List all shards (one JSON line per shard)
python experiments/sec4_building_benchpress/method_comparison/run.py --list-shards

# Run a single shard (resumable: existing .npz is skipped unless --force)
python experiments/sec4_building_benchpress/method_comparison/run.py --shard-index 0
# ... shard-index 1 .. 328 (parallelize across cores or pods as your infra allows)

# Run the full sweep with bounded CPU parallelism
experiments/sec4_building_benchpress/method_comparison/run.sh \
  --workers 48 --merge --table-out /tmp/sec4_top15.tex

# Merge: recompute metrics + figures from predictions/*.npz
python experiments/sec4_building_benchpress/method_comparison/run.py --merge
python experiments/sec4_building_benchpress/method_comparison/gen_table.py > /tmp/sec4_top15.tex
# Requires the nested-selection inner pass described below:
python experiments/sec4_building_benchpress/method_comparison/plot.py
```

## Other snapshots

By default every artifact lives in this directory and the folds come from `benchpress/evaluation/folds/`. To evaluate another score JSON without touching those artifacts, give it its own output directory:

```bash
experiments/sec4_building_benchpress/method_comparison/run.sh \
  --data-json /path/to/snapshot.json \
  --out-dir experiments/sec4_building_benchpress/method_comparison/results/<snapshot> \
  --workers 12 --merge
python experiments/sec4_building_benchpress/method_comparison/gen_table.py \
  --out-dir experiments/sec4_building_benchpress/method_comparison/results/<snapshot>
```

`run.py --data-json` binds the matrix before the harness is imported, and `--out-dir` holds that snapshot's `predictions/`, `inner_scores/`, `results*.json`, and `manifest.json`. `run.py --prepare-folds` (called once by `run.sh` before the parallel shards) draws the same 10-seed, three-fold per-model folds on that matrix into `<out-dir>/folds_s10_f3_bs42_ms1.json` and writes `<out-dir>/snapshot_lock.json` with the matrix identity and ordered benchmark-metric identity. Every later shard or merge in that directory must load the same identities and otherwise fails before writing anything. Pass the same `--data-json` and `--out-dir` to every `run.py` call. `gen_table.py --out-dir` requires that directory's `manifest.json` and also writes `top15_table.tex` there.

## Nested hyperparameter selection

`results.json` picks each pair's hyperparameter by the lowest MedAPE on the outer
test cells, so selection and reporting share cells. The nested pass re-selects on
inner validation cells carved out of each outer fold's *training* cells
(`holdout_inner_per_model`), leaving the outer test cells untouched, and reports
the selected configuration on those same outer test cells.

The outer sweep is not rerun: `--inner-shard-index` only adds validation scores,
and `--merge-nested` reads them together with the existing `predictions/*.npz`.

```bash
# Score one shard on the inner validation folds (resumable, same 0..328 indices)
python experiments/sec4_building_benchpress/method_comparison/run.py --inner-shard-index 0

# Re-select hyperparameters on inner validation → results_nested.json
python experiments/sec4_building_benchpress/method_comparison/run.py --merge-nested
```

Consumed by `experiments/appendix_c_sec4_methods/method_comparison/` for the
Appendix C.2 model-selection table. Because the selected hyperparameter may
differ across outer folds, each row reports the most frequently selected one
plus `modal_hp_share` and `n_distinct_hp_selected`.

## Parallel execution

Unit of work: one `(transform, method, hyperparameter)` shard. Each shard is fully independent and resumable.

Recommended layout: one CPU core per shard (set `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`) — running many small jobs is faster than multiprocessing inside one large job.

Expected prediction shard count is 329. This is larger than the 84 transform-method cells because each hyperparameter setting is cached separately:

- 7 transforms
- 12 methods
- hyperparameter grids: 1, 1, 4, 4, 9, 9, 1, 3, 4, 4, 4, 3 per method

## Inputs

- `benchpress.evaluation_harness.M_FULL`
- `benchpress/evaluation/folds/folds_s10_f3_bs42_ms1.json`, loaded through `load_folds()`
- Completion method implementations in `benchpress/methods/completers.py`; `benchpress/all_methods.py` remains a compatibility re-export for older scripts. The MLP method needs the optional `mlp` dependency group: install the environment with `pip install -e .[mlp]`, otherwise its 21 shards raise `ImportError` instead of contributing rows
- Transform pipeline in `benchpress/methods/transforms.py`

## Outputs

- `predictions/*.npz`: source-of-truth prediction cache, one file per `(transform, method, HP)` shard
- `manifest.json`: derived inventory of completed/missing shards and per-HP metrics; `gen_table.py` reads this directly so each metric can choose its own top HPs
- `results.json`: derived MedAPE-best-HP summary used by `plot.py` and appendix table generation
- `figures/bp_transform_method_grid*.{pdf,png}`
- Top-15 LaTeX table printed by `gen_table.py`
- `inner_scores/*.npz`: one file per shard, one row per `(outer fold, inner fold)` with the configuration's inner-validation MedAPE, MedAE, coverage, and cell count. Prediction matrices are not persisted here because nested selection consumes only these scores; the reported test error still comes from `predictions/*.npz`
- `results_nested.json`: per-pair leaderboard whose hyperparameters were selected on inner validation

Paper-facing score-error metrics use per-fold MedAPE/MedAE followed by the median over the 10 seeds x 3 folds. `predictions/*.npz` remains the source of truth, so changing this aggregation only requires rerunning `run.py --merge`; predictor shards do not need to be rerun.

Each `predictions/*.npz` contains:

| Key | Shape / type | Meaning |
|-----|--------------|---------|
| `M_pred_by_fold` | `(30, N, D)` float | Full prediction matrix for every fold |
| `fold_id` | `(n_test,)` int | Fold index for each held-out cell |
| `test_i`, `test_j` | `(n_test,)` int | Held-out model and benchmark indices |
| `actual` | `(n_test,)` float | True held-out scores |
| `predicted` | `(n_test,)` float | Predicted held-out scores |
| `metadata_json` | scalar string | Transform, method, HP, matrix shape, fold settings, matrix identity, and ordered benchmark-metric identity |

`results.json` is intentionally not the cache. If only the aggregation of the
same stored `actual` and `predicted` vectors changes, rerun only:

```bash
python experiments/sec4_building_benchpress/method_comparison/run.py --merge
```

If benchmark metric semantics, transforms, prediction methods, matrix values, or
observed cells change, rerun the affected prediction shards. The runner rejects
stale shards whose matrix or ordered benchmark-metric identity differs.

## Resume / rerun

Resume is file-based. `run.py --shard-index K` skips only when the expected
`predictions/*.npz` file contains the required arrays and its matrix identity,
ordered benchmark-metric identity, fold protocol, method, transform, and
hyperparameters all match the current run. A shard from the same numeric matrix
but different metric semantics is stale and is recomputed. To rerun one bad
shard explicitly:

```bash
python experiments/sec4_building_benchpress/method_comparison/run.py --shard-index K --force
```

To list shard indices and completion status:

```bash
python experiments/sec4_building_benchpress/method_comparison/run.py --list-shards
```

To submit only a range or a few missing shards:

```bash
experiments/sec4_building_benchpress/method_comparison/run.sh --start 80 --end 120
experiments/sec4_building_benchpress/method_comparison/run.sh --limit 20
experiments/sec4_building_benchpress/method_comparison/run.sh --workers 48 --force
```

Do not delete `predictions/` unless intentionally invalidating the whole experiment. Delete `results.json` or `manifest.json` freely; they are derived from `predictions/*.npz`.

## Hyperparameters

| Method | Grid |
|--------|------|
| Benchmark Mean, Model Mean | none |
| Bench-KNN, Model-KNN | `k ∈ {3, 5, 7, 10}` |
| BenchReg, ModelReg | `top_k ∈ {3, 5, 7}`, `R²_min ∈ {0.1, 0.2, 0.3}` |
| Soft-Impute | none (rank fixed at 2 per §3 rank-2 evidence) |
| Bias ALS | `λ ∈ {0.01, 0.1, 1.0}` (rank fixed at 2) |
| NMF, PMF | `rank ∈ {1, 2, 3, 5}` |
| Nuclear Norm | `λ ∈ {0.1, 0.5, 1.0, 5.0}` |
| MLP | `lr ∈ {1e-4, 1e-3, 1e-2}` |

BenchReg and ModelReg also require at least 5 shared observations for a pairwise regression; this fixed guard is part of the method definition and is documented in Appendix C.1.

## Last valid result

Current metric-aware result:

- code commit: `f4319afa41c47fac470a8a5b5ca0dacbd95ee3c8`
- matrix: 129 models x 253 benchmarks, 4,905 observed cells
- matrix identity: `4d882cce44ff1d20c9fbada545a21a6dadf4bb8e3eb1a989f9d93bfed38bef25`
- ordered benchmark-metric identity: `96713a65a02bb93f7ee6668b0421cff189e88de5264a8ca6c99e7c05c2a74566`
- completed shards: 329/329
- selected full-coverage predictor: Logit Bias ALS, rank 2, lambda 0.1
- held-out MedAPE: 7.740388161995237
- held-out MedAE: 4.434680035745227
- coverage: 100%

### Snapshot-scoped runs

Both runs below use `--data-json` and a snapshot-scoped `--out-dir` at github commit `35c598b` in a 15-CPU Linux container (Python 3.12.12, numpy 2.5.5, torch 2.16.0 CPU).

`results/aug2026/` (the August 2026 JSON of the result above): 329/329 shards. Shard 124 reproduces the MedAPE and MedAE above to the last digit, and `top15_table.tex` has the same 15 rows as `tab:updated_score_matrix_top15`.

`results/dec2026/` (December 2026 JSON; 13 workers, about 69 minutes for the shards and 17 minutes for `--merge`):

- matrix: 276 models x 696 benchmarks, 16,040 observed cells; 30 folds with 160,400 held-out entries
- matrix identity: `8e5a4305487319794781c8c3711e61fbe04b3713440477abba45d24bed6d73d6`
- ordered benchmark-metric identity: `6d4b9c4715b7ab63d13ecf7183182f887ed6166e7aa81a24f31cf12063ebc3a3`
- completed shards: 329/329; 203 configurations have full coverage, and the 126 BenchReg and ModelReg configurations cover 34% to 77% of held-out cells
- Logit Bias ALS, rank 2, lambda 0.1: held-out MedAPE 7.1873700671182235, MedAE 3.962997197110659, coverage 100%
- among all 329 configurations it ranks 45th by MedAPE and 38th by MedAE; the configurations ahead are BenchReg at 60% to 77% coverage, plus Probit Bias ALS (rank 2, lambda 0.1; MedAPE 7.184) for MedAPE
- among the 203 full-coverage configurations it ranks 2nd by MedAPE and 1st by MedAE
- the 15 lowest-MedAPE and the 15 lowest-MedAE configurations are all BenchReg at 60% to 77% coverage
- best Soft-Impute configuration (Quantile, rank 2): MedAPE 8.69, MedAE 4.93, 147th and 153rd overall
