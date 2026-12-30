# Prospective May-to-August snapshot test

## Exact revealed-score counts on the frozen April snapshot

`run_random_reveals.py` uses the archived April 30, 2026 matrix (84 models,
133 benchmarks, 2,604 scores) unchanged. Targets are rows added in the August
26 matrix. Only April benchmark columns are used; August updates to existing
reference-model scores never enter training. Each fit appends exactly one
target row with exactly 1, 3, 5, or 10 randomly revealed scores. A target needs
at least five remaining observed scores at a budget. Seeds 0-9 use base seed
42 and nested target-specific random orders. BenchPress uses rank 2 and
lambda 0.1.

Two summaries are retained: all eligible targets at each budget, and a matched
comparison using only targets with at least 15 April-benchmark scores and only
test scores outside the first ten reveals. The matched comparison fixes target
models and test cells across budgets. Errors exclude revealed scores. Outputs
include pooled MedAE/MedAPE, median model MedAE, coverage counts, the complete
target inventory, per-unit revealed IDs, raw predictions, input hashes, and the
exact code commit. No score-report date inference is used.

Run on a remote CPU worker from the repository root:

```bash
python -m experiments.sec5_findings.prospective_update.run_random_reveals \
  --train-json /path/to/may.json --eval-json /path/to/aug.json \
  --expected-eval-matrix-hash 94696a247dddb2eec1c74dcc35518460504ab403fc28349916a11f55b8b7e729 \
  --out-dir experiments/sec5_findings/prospective_update/results/random_reveals \
  --workers 16 --mode check
# Repeat with --mode run after the check passes; --mode summarize never fits.
```

`--mode check` computes one complete unit. `--mode run` resumes compatible units
and refuses caches with different input/config/commit identities. The training
matrix must hash to the archived April matrix. The evaluation snapshot is any
later score JSON: its matrix identity is recorded in `manifest.json`, and
`--expected-eval-matrix-hash` pins it (the value above is the archived August
matrix, which `run_remote.sh` passes). Use one `--out-dir` per evaluation
snapshot. The checked-in tests cover target-score isolation, exclusion of
August-only columns, nested reveals, fixed test cells, and insufficient
hidden-score handling.

Verified run: CHTC canary `8579438.0` passed three tests and one complete unit;
full job `8579742.0` completed 1,380 units at code commit `02e66f5` in 732 seconds
on 16 CPUs (Python 3.11 container, 4 GB RAM requested). The returned archive
SHA256 is `f84ba139915e4370596967b6985917d732be09d1b8e558aa36881131a5ebb77e`.
Results are in `results/random_reveals/`: `manifest.json`, `summary.json`,
`raw_predictions.json.gz`, per-unit records, `validation.json`, `report.md`, and
the scheduler logs under `execution/`. Local verification reproduces every
summary entry from 17,510 raw test records, with all three predictions finite.
The persistent CHTC archive is `~/bp_iclr/random_reveals_run.tar.gz`.

BenchPress comparison with the main-body temporal test. MedAE measures
absolute prediction error in score points; lower is better. Both columns
first take each model's median MedAE over ten seeds, then the median across
models. The new experiment uses the same 23 targets and 2,240
target/seed/benchmark test records at every budget.

| Revealed scores | Main-body temporal test: 27 targets | Frozen April to August-added models: 23 targets |
|---|---|---|
| 1 | 9.37 | 7.98 |
| 3 | Not tested | 6.60 |
| 5 | 6.76 | 6.35 |
| 10 | 6.12 | 6.15 |

The errors are numerically similar at five and ten reveals. Target models,
reference matrices, and test-score sets differ between experiments, so the
comparison does not isolate the effect of score-report timing in the
historical test. Historical values are reproduced from
`../temporal_deployment/results.json` with
`summary_utils.temporal_overall_medians(..., hidden_only=True)`; new values
use `matched_targets_and_cells` / `median_model_medae` in the saved summary.
The new pooled MedAE values are 8.14 / 5.97 / 5.90 / 5.43; these use a different
aggregation. All-eligible target counts are 42 / 41 / 32 / 23 at
1 / 3 / 5 / 10 reveals. The complete target inventory and both aggregations
are in `results/random_reveals/report.md`.

## Paper mapping

Section 5.3 / Appendix D.3 candidate diagnostic for prospective updates.

## Purpose

Test whether the May 2026 BenchPress matrix predicts later observations in the
August 26, 2026 snapshot. The main metrics are MedAE and MedAPE from
`benchpress.evaluation_harness.compute_prediction_error`.

## How to run

```bash
cd experiments/sec5_findings/prospective_update
python run.py \
  --train-json "$DATA/may.json" \
  --eval-json "$DATA/aug.json" \
  --out-dir results/may_to_aug \
  --n-random-seeds 10 \
  --base-seed 42
```

## Parallel execution

The script is single-process and idempotently rewrites the output directory. It
performs one BenchPress fit for Part (i), then one fit per included
`(target model, k, ordering/seed)` unit for Part (ii). Run it on a CHTC CPU node;
do not run it on the local Mac.

## Inputs

- May JSON: expected to build an `84 x 133` matrix with `2,604` observed cells.
- August JSON: expected to build a `129 x 253` matrix with `4,905` observed cells.
- Probe orderings: `../optimal_probe/all_known/probe_orderings.json` (`medae_any`, `medae_low_cost`, and the most-reported-first baselines `coverage_any`, `coverage_low_cost`). Each fixed-order unit also records `logit_model_mean_fixed_order`, the logit-space model mean fit on the same appended matrix and scored on the same hidden cells.

## Outputs

Under `--out-dir`:

- `config.json`: normalized run configuration.
- `manifest.json`: git commit, matrix identities, shapes, and observed counts.
- `raw_predictions.json.gz`: raw per-cell rows for both parts and baselines.
- `summary.json`: pooled, per-seed, per-target, and category summaries.
- `table_summary.json`: compact table-ready summary.

## Resume / rerun

No shards are used. Rerunning the same command overwrites the same files with
the same deterministic seeds and matrix identities.

## Revealed-count breakdown

`revealed_count_breakdown.py` reads the cached `results/may_to_aug/raw_predictions.json.gz` (no fitting; safe locally) and pools the Part (ii) greedy units by the number of probe scores each new model actually revealed (1, 2, 3+), scoring BenchPress and the logit-space model mean on the same cells with `compute_prediction_error`. Output: `results/may_to_aug/revealed_count_breakdown.json`.

```bash
python revealed_count_breakdown.py
```

Last valid result (from job 6307633 raw predictions; both MedAE orderings, k in {1,3,5,10} pooled): 1 revealed, 2,067 cells, BenchPress 8.40 / model mean 5.63; 2 revealed, 955 cells, 6.81 / 7.35; 3+ revealed, 1,015 cells, 6.43 / 8.37. At k=5 the median new model reveals 2 scores under both orderings. Paper: prospective paragraph in `app:temporal_deployment`.

## Matched revealed-score counts

`summarize_matched_reveals.py` reads a cached `raw_predictions.json.gz` (no fitting) and writes the two Appendix D.3 summaries that are not in `summary.json`:

- Part (i): per predictor, signed error (prediction minus actual) on the later scores of reference-matrix models: median, quartiles, share over-predicted, and share within five points, next to MedAE and MedAPE from `compute_prediction_error`.
- Part (ii): for the `medae_any` (cost-unaware) and `medae_low_cost` (cost-aware) orderings, new models that reach exactly 1, 2, and 3 revealed probe scores among the requested budgets. Each count uses the smallest budget that reaches it, and BenchPress and the logit-space model mean are scored at all three counts on the hidden cells common to those prefixes, so models and test cells are identical across counts. The cohort depends on score availability only.

```bash
python summarize_matched_reveals.py \
  --raw results/may_to_aug/raw_predictions.json.gz \
  --out results/may_to_aug/matched_reveals.json
```

Output: `part_i_signed_error.by_method` and `part_ii_matched_reveals.groups` (per ordering: retained models with their source budgets and test cells, excluded models, and pooled MedAE/MedAPE per count). Paper: `tab:prospective_new_models` and the signed-error sentence in `app:temporal_deployment`.

## Last valid result

CHTC CPU job 6307633 (`b3_mm`), github commit `9ac9963`, 2 CPUs, `python:3.11` container. It reproduces every BenchPress number of the earlier job 6307243 (commit `2f1ca06`) and adds the logit-space model mean and the most-reported-first orderings. May matrix 84 x 133 / 2,604 observed (same content as `evaluation_harness.M_FULL`; the manifest hash differs only because `load_score_matrix` orders models differently); August matrix 129 x 253 / 4,905 observed. The 2,604 shared cells are 99.65% identical.

- Part (i), 178 August cells of May models on May benchmarks that were missing in May: BenchPress MedAE 4.44 (MedAPE 6.39%); logit model mean 4.86; logit benchmark mean 9.55. Signed error (pred minus actual): BenchPress median +2.48, over-predicts 65.2%; logit model mean +1.26, 58.4%; logit benchmark mean -4.76, 28.7%.
- Part (ii), 45 August-only models, pooled MedAE on unrevealed cells, BenchPress / logit model mean / May benchmark median on the same cells (targets / cells):

| Ordering | k=1 | k=3 | k=5 | k=10 |
|---|---|---|---|---|
| `medae_any` | 8.41 / 6.58 / 10.20 (29 / 483) | 6.81 / 6.19 / 10.30 (33 / 497) | 6.88 / 6.95 / 10.15 (40 / 541) | 6.38 / 6.13 / 9.30 (41 / 502) |
| `medae_low_cost` | 8.41 / 6.58 / 10.20 (29 / 483) | 8.18 / 7.12 / 10.10 (36 / 529) | 8.08 / 7.70 / 10.00 (37 / 517) | 7.00 / 7.64 / 9.61 (37 / 485) |
| `coverage_any` | 8.41 / 6.58 / 10.20 (29 / 483) | 8.58 / 6.90 / 9.95 (30 / 477) | 8.22 / 6.89 / 10.25 (39 / 520) | 6.69 / 5.72 / 9.61 (42 / 499) |
| `coverage_low_cost` | 8.41 / 6.58 / 10.20 (29 / 483) | 8.20 / 7.52 / 9.87 (37 / 534) | 8.08 / 7.40 / 9.80 (37 / 533) | 7.71 / 7.08 / 9.61 (37 / 498) |

  Random orderings, BenchPress pooled over 10 seeds: k=1 7.87 (1,227 cells), k=3 8.70 (2,522), k=5 8.50 (2,935), k=10 7.29 (4,033); benchmark medians 10.50 / 10.80 / 10.80 / 10.20.
  Per target (median per-target MedAE), BenchPress is lower than the model mean on 42% to 59% of targets in each greedy row, and the target-bootstrap 95% interval (2,000 resamples) of the model-mean minus BenchPress difference contains zero in every greedy row.
- Paper: ICLR `tab:prospective_new_models` and prospective paragraph in `app:temporal_deployment`; main-body prospective sentence in `sec:temporal_deployment`.

## December 2026 snapshot

The same three scripts evaluate the frozen April matrix on the December 2026 score JSON (276 x 696 after filtering, 16,040 observed, matrix identity `0d709e3e…`); only `--eval-json` and the output directory change. All 84 April models and all 133 April benchmarks are still in the December matrix.

```bash
python run.py --train-json "$DATA/april.json" --eval-json "$DATA/dec.json" \
  --out-dir results/may_to_dec --n-random-seeds 10 --base-seed 42
python summarize_matched_reveals.py \
  --raw results/may_to_dec/raw_predictions.json.gz --out results/may_to_dec/matched_reveals.json
python revealed_count_breakdown.py \
  --raw results/may_to_dec/raw_predictions.json.gz --out results/may_to_dec/revealed_count_breakdown.json
# from the repository root
python -m experiments.sec5_findings.prospective_update.run_random_reveals \
  --train-json "$DATA/april.json" --eval-json "$DATA/dec.json" \
  --expected-eval-matrix-hash 0d709e3e81c98652aef1960067b302148eac2e90581ef53ed219e9f9a0fe0e01 \
  --out-dir experiments/sec5_findings/prospective_update/results/may_to_dec_random_reveals --workers 13
```

Last valid result: 15-CPU Linux container (Python 3.12.12, numpy 2.5.5), github commit `35c598b`. `run.py` took 6,096 s on one CPU; `run_random_reveals.py` completed 4,460 units in 1,026 s on 13 CPUs. In the same environment `summarize_matched_reveals.py` reproduces the 12 August cells of `tab:prospective_new_models` and the August signed-error sentence from `results/may_to_aug/raw_predictions.json.gz`.

- Part (i), 188 December cells of April models on April benchmarks that were missing in April (161 of them are among the 178 August cells): BenchPress MedAE 4.10 (MedAPE 6.39%); logit model mean 5.17; logit benchmark mean 9.34. Signed error: BenchPress median +1.76, over-predicts 62.8%; logit model mean +2.01, 59.6%; logit benchmark mean -3.96, 31.9%.
- Part (ii), 192 December-added models. Matched revealed-score counts, pooled MedAE of BenchPress / logit model mean on identical models and cells:

| Ordering | Models / cells | 1 revealed | 2 revealed | 3 revealed |
|---|---|---|---|---|
| `medae_any` | 41 / 669 | 9.54 / 7.10 | 7.03 / 6.73 | 7.12 / 7.02 |
| `medae_low_cost` | 17 / 230 | 6.54 / 5.81 | 5.74 / 5.90 | 5.67 / 6.54 |

  All eligible targets, BenchPress / logit model mean (targets / cells): `medae_any` k=1 8.64 / 7.69 (118 / 1,872), k=3 7.17 / 7.69 (122 / 1,844), k=5 7.28 / 7.96 (131 / 1,844), k=10 7.72 / 7.48 (134 / 1,677); `medae_low_cost` k=1 8.64 / 7.69 (118 / 1,872), k=3 8.82 / 7.91 (126 / 1,877), k=5 8.46 / 8.18 (127 / 1,779), k=10 8.28 / 8.07 (126 / 1,662). Random orderings, BenchPress pooled over 10 seeds: 7.88 / 8.50 / 8.59 / 7.80 at k = 1 / 3 / 5 / 10.
- Exact revealed-score counts (`results/may_to_dec_random_reveals/`): 57 targets with at least 15 April-benchmark scores (21 of the 23 August targets and 36 others), 7,630 target/seed/benchmark test records at every budget. BenchPress median model MedAE 8.19 / 6.24 / 6.25 / 5.34 at 1 / 3 / 5 / 10 reveals (pooled 8.61 / 6.92 / 6.61 / 5.99); logit model mean 8.51 / 7.34 / 7.12 / 6.89; offsets only 6.99 / 6.08 / 6.18 / 5.70. All-eligible target counts are 143 / 131 / 115 / 57.
