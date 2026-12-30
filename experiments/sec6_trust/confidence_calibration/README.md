# Section 6.2 Confidence Calibration

## Paper mapping

- Main text: `\Cref{sec:confidence_calibration}`
- Purpose: evaluate whether BenchPress can tell when its own score predictions are reliable enough for benchmark triage.

## Purpose

This experiment keeps the point predictor fixed to the current BenchPress recipe: Logit Bias ALS with `rank=2` and `lam=0.1`. It then attaches uncertainty scores or intervals to the same held-out predictions used in Section 4.2. The key question is whether high-confidence predictions have lower held-out error than low-confidence predictions, and whether prediction intervals are calibrated.

## Confidence generators

The confidence methods are implemented in `benchpress/methods/confidence.py`. This experiment imports those package methods and evaluates them on the paper's held-out folds; it should not redefine the confidence logic locally.

All three main generators train a leave-fold-out reliability model to predict `log1p(abs(predicted - actual))` for the fixed Logit Bias ALS point predictor. At test time, the model sees only pre-evaluation features for the hidden cell and outputs an uncertainty/risk score; larger means less confident.

1. **Ensemble-spread uncertainty model**: uses only prediction-spread features. For each held-out cell, it compares the selected Logit Bias ALS prediction against two prediction stacks:
   - Same-family Logit Bias ALS variants: rank 2 with `lam` in `{0.01, 0.1, 1.0}`. The `lam=0.1` member is the selected point predictor; the other two measure nearby regularization sensitivity under the same transform and method.
   - Strong full-coverage alternatives: sort Section 4.2 transform-method rows by median MedAPE, require `coverage >= 0.999`, exclude Logit Bias ALS rows already represented in the same-family stack, and take the first 12. The checked-in `confidence_scores.npz` metadata is the source of truth for the exact files: Probit Bias ALS (`lam=0.1`), Quantile Bias ALS (`lam=0.1`), Identity Bias ALS (`lam=0.1`), Quantile Soft-Impute (`rank=2`), Logit Soft-Impute (`rank=2`), Probit Soft-Impute (`rank=2`), Arcsinh Bias ALS (`lam=0.1`), Square-root Bias ALS (`lam=0.1`), Identity Soft-Impute (`rank=2`), Logit Model-KNN (`k=10`), Probit Model-KNN (`k=10`), and Identity Model-KNN (`k=10`).

   For each stack, the feature vector contains standard deviation, median absolute deviation, central 80% span (`p90 - p10`), and distance from the selected Logit Bias ALS prediction to the stack median. All nonnegative features are transformed with `log1p` before split-local standardization.
2. **Matrix-support uncertainty model**: uses only training-matrix evidence features. The feature vector contains target-model observation count, target-benchmark observation count, target-model median score, target-benchmark median score, target-benchmark score dispersion, strongest peer-model correlation and overlap, and strongest benchmark-neighbor correlation. The peer model and benchmark neighbor are chosen by absolute correlation in the training matrix. The benchmark-neighbor overlap feature is excluded because the stricter H7 ablation does not support it as a joint benchmark-side factor.
3. **Hybrid uncertainty model**: uses both the ensemble-spread features and the matrix-support features in one reliability model.
4. **Diagnostic generators**: raw Bias ALS hyperparameter disagreement and raw strong-method disagreement are retained in the cache/results for ablations and debugging, but they are not part of the main figure.
5. **Leave-fold-out conformal scaling**: post-processes any raw uncertainty score into a calibrated 90% interval by fitting the scale multiplier on all other folds, excluding rows whose cell occurs in the held-out fold, and evaluating on the held-out fold. This is a calibration wrapper, not a standalone generator.

All three generators standardize inputs within each training split and select the risk-model architecture inside the training folds from a 0-hidden-layer Ridge regression (`alpha=1e-3`) and three ReLU MLPs: `(16,)`, `(32,)`, and `(64, 32)`. MLP candidates use Adam, `alpha=1e-3`, `learning_rate_init=3e-3`, early stopping, and `max_iter=500`. The risk score for each evaluated fold is always produced by a model trained on the other folds only, after removing every row whose (model, benchmark) cell occurs in the evaluated fold; each cell recurs once per seed, so this keeps the same cell's error label out of training. Architecture selection uses a cell-disjoint inner split (`cell_id % 5`).

## How to run

This experiment trains leave-fold-out MLP risk models and is slow in serial. Recommended: run the 12 fold shards in parallel on a CPU machine with at least 24 cores, then merge into the final `confidence_scores.npz` / `results.json` pair.

```bash
# Run each fold shard (run all 12 in parallel, e.g. via xargs / a job scheduler)
for i in $(seq 0 11); do
  python experiments/sec6_trust/confidence_calibration/run.py \
    --num-fold-shards 12 --fold-shard-index $i \
    --scores-path shards/shard_$i.npz --skip-results &
done
wait

# Merge shards into the final artifacts
python experiments/sec6_trust/confidence_calibration/run.py \
  --merge-scores --scores-path shards/shard_*.npz
```

## Parallel execution

Unit of work: one fold shard. Each shard writes a `shards/shard_*.npz` file. The merge step requires all fold shards and fails if any uncertainty array still has missing values.

After the job finishes, copy the four final artifacts back to this directory:

- `confidence_scores.npz`
- `results.json`
- `bp_confidence_calibration.pdf`
- `bp_confidence_calibration.png`

If running on a remote machine, copy the four final artifacts back to this directory once the job finishes:

For debugging only, `run.py` can still be called directly. Use `--num-fold-shards`, `--fold-shard-index`, `--scores-path`, and `--skip-results` to produce shard `.npz` files, then `--merge-scores` to combine them into final `confidence_scores.npz` and `results.json`.

## Inputs

- `experiments/sec4_building_benchpress/method_comparison/results.json`
- `experiments/sec4_building_benchpress/method_comparison/manifest.json`
- The Section 4.2 prediction shards for the target Logit Bias ALS ensemble and the top full-coverage comparison methods (`logit_bias_als_ensemble_*`).
- `benchpress/evaluation/folds/folds_s10_f3_bs42_ms1.json`

## Outputs

- `confidence_scores.npz`: per-cell source-of-truth cache for confidence evaluation.
- `results.json`: aggregate confidence metrics and risk-coverage curves.
- `figures/bp_confidence_calibration.{pdf,png}`: compact plot for the main text or appendix.

`confidence_scores.npz` contains:

| Key | Shape / type | Meaning |
|-----|--------------|---------|
| `fold_id` | `(n_test,)` int | Fold index for each held-out cell |
| `test_i`, `test_j` | `(n_test,)` int | Held-out model and benchmark indices |
| `actual` | `(n_test,)` float | True held-out score |
| `predicted` | `(n_test,)` float | BenchPress point prediction |
| `bias_als_hp_disagreement_uncertainty` | `(n_test,)` float | Robust spread across same-method HP variants |
| `strong_method_disagreement_uncertainty` | `(n_test,)` float | Robust spread across strong complete predictors |
| `disagreement_uncertainty` | `(n_test,)` float | Cross-fit MLP risk score trained on `log1p(abs(error))` from disagreement features only |
| `structural_support_uncertainty` | `(n_test,)` float | Cross-fit MLP risk score trained on `log1p(abs(error))` from Section 6.1-style structural features only |
| `combined_risk_model_uncertainty` | `(n_test,)` float | Cross-fit MLP risk score trained on `log1p(abs(error))` from structural plus disagreement features |
| `<method>_uncertainty` | `(n_test,)` float | Optional additional generator; larger means less confident |
| `<method>_lower`, `<method>_upper` | `(n_test,)` float | Optional nominal interval endpoints |
| `metadata_json` | scalar string | Input files, method settings, and matrix shape |

## Metrics

The point predictor is fixed throughout this experiment. Metric differences come from ranking or intervaling the same Logit Bias ALS predictions, not from changing the score predictor.

- **Confidence-error ranking**: Spearman rank correlation between predicted risk and realized absolute error. This asks whether the confidence layer orders cells correctly.
- **Selective MedAPE**: sort cells by predicted risk, keep the most trusted 100%, 80%, 60%, 40%, or 20%, and compute MedAPE/MedAE of the fixed point predictions on the retained subset. This asks which predictions can be trusted for evaluation triage.
- **Conformal interval width**: leave-fold-out conformal scaling turns each raw risk score into a 90% interval. Coverage checks calibration; median interval width compares sharpness among methods with similar coverage.
- **Uncertainty terciles**: MedAPE in low-, medium-, and high-uncertainty cells for a coarse monotonicity check.

## Resume / rerun

Reuse the checked-in artifacts by default. Do not rerun this experiment merely to support plotting, paper edits, package cleanup, or `predict.py` work.

Only rerun if the score matrix, canonical folds, Section 4.2 method-comparison prediction shards, or confidence method definitions intentionally change. For a failed or interrupted rerun, keep any completed `shards/shard_*.npz` files and rerun only the missing fold shards with `--fold-shard-index`; then merge all shard files with `--merge-scores`.

## Existing reusable artifacts

Canonical ICLR 2027 result: CHTC CPU job 6307658, github commit `9ac9963`, May 84 x 133 matrix, BenchPress = Logit Bias ALS with `rank=2`, `lam=0.1`. The job regenerates the 15 Section 4.2 prediction shards this experiment reads (fresh shard 124 per-fold MedAE 4.606, against 4.629 for the nested-selection value in the Aug 13 method-comparison `results.json`), then runs 12 fold shards, merges, and plots. Risk models and conformal scales are trained cell-disjointly: rows whose cell appears in the evaluated fold under another seed are excluded, and the inner architecture split is by `cell_id % 5`.

Artifacts are gitignored and stored locally in this folder (`confidence_scores.npz`, `results.json`, `figures/bp_confidence_calibration.{pdf,png}`, appendix figures); mirror `CHTC:bp_iclr/out_conf_nl3.tar.gz`. The ICLR paper figure is `overleaf/iclr2027/figures/bp_confidence_calibration.pdf`.

It evaluates 26,040 held-out predictions; point prediction MedAPE 7.80 and pooled MedAE 4.59.

| Method | Spearman risk vs. abs error | Top-20% MedAE | 80 / 90 / 95% interval width | 90% coverage |
|--------|-----------------------------|---------------|------------------------------|--------------|
| Ensemble-spread uncertainty model | 0.490 | 2.12 | 19.24 / 27.32 / 35.93 | 0.900 |
| Matrix-support uncertainty model | 0.423 | 2.15 | 21.47 / 31.48 / 42.34 | 0.900 |
| Hybrid uncertainty model | 0.510 | 1.97 | 19.85 / 27.96 / 37.01 | 0.899 |

Hybrid 90% intervals by risk tercile: coverage 0.884 / 0.903 / 0.911 and median width 15.41 / 27.96 / 51.63 (low / medium / high risk). The earlier non-cell-disjoint run (hybrid top-20% MedAE 1.83, 90% width 27.01) let a cell's error from other seeds enter its own risk-model training and conformal calibration; it is superseded.

## Reuse boundary for `predict.py`

The §6.2 artifacts are evaluation artifacts: they contain cross-fit held-out uncertainty scores and aggregate paper metrics. They should be reused for paper figures, tables, text, and confidence-method comparisons. A deploy-time `predict.py` calibrator is a separate artifact because it must store a fitted scaler/model plus conformal scale for future missing cells; do not train or regenerate that deploy artifact until the desired deployment protocol is explicitly specified.

## Interval width vs number of observed scores (tab:interval_width_by_observations)

`interval_width_by_observations.py` (reviewer rdwq) isolates how the conformal
interval narrows as a single benchmark accumulates observations. It restricts to
the 23 benchmarks with >=30 observed model scores, holds out the same 10 cells per
benchmark, and reveals k in {5,10,15,20} conditioning scores from that column while
keeping all other columns observed. It reuses the shared point predictor
(`predict_benchpress_scores`) and the harness matrix, and forms leave-one-benchmark-out
split-conformal 80% intervals (plain absolute-error quantile, distinct from the
learned-risk `conformal_interval` used by `run.py`). Result in
`interval_width_by_observations.json`; the App E.2 table reports MedAE, empirical
coverage, and median width. Width falls 32.3 -> 23.0 as k grows; coverage stays ~0.80.

## Prospective coverage of the frozen May reliability model (`run_prospective_coverage.py`)

Purpose (reviewer sCbk): check whether the hybrid reliability model trained once on the May matrix keeps its nominal coverage on later scores without retraining.

Protocol. On the May matrix (harness `M_FULL`, asserted identical to `--may-json`) the script rebuilds the Section 6.2 hybrid training rows on the canonical 10-seed x 3-fold splits (`benchpress.methods.confidence.confidence_training_records`), cross-fits the leave-fold-out risk scores exactly as `run.py`, and freezes one deploy calibrator with `fit_default_confidence_calibrator`: risk model refit on all pooled held-out rows (architecture chosen on the `cell_id % 5` split, seed 42 / 2042) and conformal scales q at 80/90/95% = quantiles of |error| / cross-fit risk over all May held-out rows. Risk terciles use the May cross-fit risk cut points. The frozen calibrator is then applied unchanged (`predict_confidence_intervals`) to the cells of `sec5_findings/prospective_update`: (i) August cells of May models on May benchmarks that were missing in May, with features and the BenchPress prediction from the May matrix; (ii) each August-only model for each greedy ordering (`--orderings`, default `medae_any` and `medae_low_cost`) and k in {1, 3, 5, 10}, with features and prediction from the May matrix plus that model's revealed probes, scored on its remaining observed May-benchmark cells. Cell selection, inclusion rule, and predictions are imported from `prospective_update/run.py`.

```bash
cd experiments/sec6_trust/confidence_calibration
python run_prospective_coverage.py \
  --may-json "$DATA/may.json" --aug-json "$DATA/aug.json" \
  --out-dir results/prospective_coverage --workers 32
```

Outputs under `results/prospective_coverage/`: `frozen_calibrator.pkl` and `may_crossfit.npz` (reused on rerun if they match the May matrix, its ordered benchmark-metric identity, and the seed; with `--require-frozen-calibrator` a missing file is an error instead of a refit), `raw_records.json.gz` (per cell: group, ordering, k, model, benchmark, actual, pred, risk, risk tercile, lower/upper/covered per level), `manifest.json` (git commit, matrix identity hashes, calibrator sha256, config), and `summary.json` (May leave-fold-out reproduction, which should match the hybrid row above, plus coverage, median width, miss direction, and risk-tercile breakdown per group). Run on a CHTC CPU node, not the local Mac.

Last valid result (CHTC CPU job 7925236, github commit `7996392`, May harness identity `9603f902…`, August identity `94696a24…`, calibrator sha256 `17256bcf…`). The May leave-fold-out reproduction matches the hybrid row (90% coverage 0.899; terciles 0.884 / 0.903 / 0.911). Frozen 90% intervals: 178 new cells of May models 84.3% coverage, median width 22.4 (terciles 84.9 / 86.4 / 81.2%; 86% of misses below the interval; MedAE 4.44); August-only models pooled over k, `medae_any` 80.3% / width 34.3 on 2,023 cells (k = 1 / 3 / 5 / 10: 70.6 / 82.9 / 82.6 / 84.5%; terciles 55.0 / 82.0 / 88.6%; 72% of misses above), `medae_low_cost` 73.1% / width 31.9 on 2,014 cells (terciles 51.7 / 75.2 / 83.0%).

### Per-model 3-fold holdout on August-only models (`--new-model-protocol model_folds`)

Evaluates August-only models with the same holdout as the Section 4.2 / 6.2 May evaluation instead of greedy probe prefixes. Targets are August-only models with at least `DEFAULT_M_THRESHOLD` (15) observed scores on May benchmarks, the per-model filter of the main matrix. `evaluation_harness.holdout_per_model` splits the target rows into 3 folds for seeds 42 to 51; each (seed, fold, target) unit appends the target row with the other two folds revealed to the frozen May matrix, predicts the held-out fold with BenchPress, and applies the frozen calibrator from `results/prospective_coverage/` unchanged. Coverage pools all held-out cells, as in the May evaluation. The script refuses to run if `frozen_calibrator.pkl` or `may_crossfit.npz` is missing, so this protocol never refits or overwrites the calibrator; the 178 new cells of May models are recomputed in the same run as a check against the probe-prefix result.

```bash
python run_prospective_coverage.py --new-model-protocol model_folds \
  --may-json "$DATA/may.json" --aug-json "$DATA/aug.json" \
  --calibrator-dir results/prospective_coverage --workers 32
```

Outputs go to `results/prospective_coverage_model_folds/` with the same `raw_records.json.gz` (plus `seed` and `fold`), `manifest.json` (target list, calibrator sha256), and `summary.json` (`new_models.model_folds`).

Last valid result (CHTC CPU job 8679703, github commit `5a4e0cf`, 16 CPUs, 1,578 s; calibrator sha256 `17256bcf…`, identical to job 7925236; returned archive sha256 `c4662e12…`, kept at `~/bp_iclr/out_cov_model_folds_5a4e0cf.tar.gz` on ap2002). Targets are the same 23 August-only models as the matched set of `prospective_update/results/random_reveals`. Checks: May leave-fold-out reproduction 0.899 on 26,040 cells; the 178 new cells of May models reproduce 84.3% / width 22.4 / MedAE 4.44. August-only models, 3-fold holdout, 10 seeds, 4,540 held-out predictions (454 cells per seed): 90% coverage 86.8%, median width 27.7, MedAE 5.55; 80% / 95% coverage 74.5% / 93.6%; 90% coverage by May risk tercile 85.5 / 85.8 / 89.2% (median width 15.7 / 27.6 / 52.3); misses split 49% above, 51% below; per-model 90% coverage ranges from 75% to 100% (median 87%).

### December 2026 snapshot

The same protocol with the December 2026 score JSON as `--aug-json` applies the unchanged April calibrator to the later snapshot:

```bash
python run_prospective_coverage.py --new-model-protocol model_folds \
  --may-json "$DATA/april.json" --aug-json "$DATA/dec.json" \
  --calibrator-dir results/prospective_coverage --require-frozen-calibrator \
  --out-dir results/prospective_coverage_model_folds_dec --workers 13
```

Last valid result (15-CPU Linux container, 13 workers, 2,229 s, github commit `35c598b`, Python 3.12.12 / numpy 2.5.5 / scikit-learn 1.9.1; December matrix 276 x 696 / 16,040 observed, identity `0d709e3e…`; calibrator sha256 `17256bcf…`, reused without refitting). The same command on the August JSON in this environment reproduces every field of `results/prospective_coverage_model_folds/summary.json` to 1e-9. December: May leave-fold-out reproduction 0.899 on 26,040 cells; 188 new cells of May models, 90% coverage 85.1%, median width 21.0, MedAE 4.10 (terciles 86.3 / 81.4 / 86.0%; 86% of misses below the interval). December-added models: 57 targets with at least 15 scores on May benchmarks (21 of the 23 August targets and 36 others), 13,330 held-out predictions (1,333 cells per seed): 90% coverage 83.5%, median width 29.3, MedAE 5.72; 80% / 95% coverage 72.1% / 90.6%; 90% coverage by May risk tercile 81.8 / 83.6 / 84.7% (median width 15.4 / 27.9 / 53.8); misses split 49% above, 51% below; per-model 90% coverage ranges from 61.5% to 100% (median 84%).
