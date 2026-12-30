"""Summarize cached run.py predictions for the Appendix D.3 prospective checks.

Part (i) describes the signed error (prediction minus actual) on later scores of
reference-matrix models. Part (ii) compares BenchPress with the logit-space
model mean on new models at exactly one, two, and three revealed probe scores,
keeping the target models and hidden test cells identical across the three
counts within each probe ordering. No predictor is refit.
"""

import argparse
import hashlib
import os
from collections import defaultdict

import numpy as np

from benchpress.evaluation_harness import compute_prediction_error
from benchpress.io_utils import load_json, write_json_atomic

PART_I = 'new_cells_existing_models'
PART_II = 'new_models_frozen_probe_set'
ORDERINGS = ('medae_any', 'medae_low_cost')
PREDICTOR_METHODS = {
    'benchpress': 'benchpress_fixed_order',
    'logit_model_mean': 'logit_model_mean_fixed_order',
}
REVEALED_COUNTS = (1, 2, 3)


def summarize_signed_errors(raw_rows):
    """Signed-error statistics of every Part (i) predictor, in score points."""
    rows_by_method = defaultdict(list)
    for row in raw_rows:
        if row['part'] == PART_I:
            rows_by_method[row['method']].append(row)

    summary = {}
    for method, rows in sorted(rows_by_method.items()):
        actual = np.asarray([row['actual'] for row in rows], dtype=float)
        pred = np.asarray([
            np.nan if row['pred'] is None else row['pred'] for row in rows
        ], dtype=float)
        metrics = compute_prediction_error(actual, pred, aggregation='pool')
        signed = (pred - actual)[np.isfinite(pred)]
        q25, q75 = np.percentile(signed, [25, 75])
        summary[method] = {
            'n_cells': len(rows),
            'n': int(metrics['n']),
            'medae': float(metrics['medae']),
            'medape': float(metrics['medape']),
            'median_signed_error': float(np.median(signed)),
            'signed_error_q25': float(q25),
            'signed_error_q75': float(q75),
            'iqr': float(q75 - q25),
            'pct_over_predicted': float(100 * np.mean(signed > 0)),
            'pct_within_5': float(100 * np.mean(np.abs(signed) <= 5)),
        }
    return summary


def summarize_matched_reveals(raw_rows):
    """Select earliest prefixes at exact counts; score their common hidden cells."""
    names_by_method = {method: name for name, method in PREDICTOR_METHODS.items()}
    units = defaultdict(lambda: defaultdict(dict))
    for row in raw_rows:
        if (row['part'] != PART_II or row['ordering'] not in ORDERINGS
                or row['method'] not in names_by_method):
            continue
        unit = (row['ordering'], row['model_id'], int(row['k']))
        name = names_by_method[row['method']]
        cell = units[unit][row['benchmark_id']]
        if name in cell:
            raise ValueError(
                f'Duplicate cached cell: {unit}, {row["benchmark_id"]}, {name}')
        if row['pred'] is None or not np.isfinite(row['pred']):
            raise ValueError(
                f'Missing predictor output: {unit}, {row["benchmark_id"]}, {name}')
        cell[name] = row

    selected = defaultdict(dict)
    for (ordering, model, k), cells in sorted(units.items()):
        revealed_counts = set()
        for benchmark, cell in cells.items():
            if set(cell) != set(PREDICTOR_METHODS):
                raise ValueError(
                    f'Predictors scored on different cells: '
                    f'{ordering}, {model}, {k}, {benchmark}')
            if len({row['actual'] for row in cell.values()}) != 1:
                raise ValueError(
                    f'Test labels differ between predictors: '
                    f'{ordering}, {model}, {k}, {benchmark}')
            revealed_counts.update(
                row['n_observed_probe'] for row in cell.values())
        if len(revealed_counts) != 1:
            raise ValueError(
                f'Inconsistent count within target: {ordering}, {model}, {k}')
        count = revealed_counts.pop()
        if count in REVEALED_COUNTS:
            selected[(ordering, model)].setdefault(count, (k, cells))

    groups = []
    for ordering in ORDERINGS:
        retained = []
        excluded = []
        cells_by_count = {count: [] for count in REVEALED_COUNTS}
        per_model = {count: [] for count in REVEALED_COUNTS}
        for (target_ordering, model), states in sorted(selected.items()):
            if target_ordering != ordering:
                continue
            if not all(count in states for count in REVEALED_COUNTS):
                excluded.append(model)
                continue
            common = set.intersection(
                *(set(states[count][1]) for count in REVEALED_COUNTS))
            if not common:
                raise ValueError(f'No common hidden cells: {ordering}, {model}')
            if common != set(states[REVEALED_COUNTS[-1]][1]):
                raise ValueError(f'Test cells are not nested: {ordering}, {model}')
            benchmarks = sorted(common)
            truth = [
                states[REVEALED_COUNTS[-1]][1][b]['benchpress']['actual']
                for b in benchmarks
            ]
            retained.append({
                'model_id': model,
                'source_k_by_count': {
                    str(count): states[count][0] for count in REVEALED_COUNTS},
                'test_benchmark_ids': benchmarks,
                'n_test_cells': len(benchmarks),
            })
            for count in REVEALED_COUNTS:
                cells = [states[count][1][b] for b in benchmarks]
                if [cell['benchpress']['actual'] for cell in cells] != truth:
                    raise ValueError(f'Test labels changed: {ordering}, {model}')
                cells_by_count[count].extend(cells)
                metrics = {
                    name: compute_prediction_error(
                        np.asarray(truth, dtype=float),
                        np.asarray([cell[name]['pred'] for cell in cells], dtype=float),
                        aggregation='pool',
                    ) for name in PREDICTOR_METHODS
                }
                per_model[count].append({
                    'model_id': model,
                    **{name: float(metrics[name]['medae']) for name in PREDICTOR_METHODS},
                })
        summaries = []
        for count in REVEALED_COUNTS:
            cells = cells_by_count[count]
            if not cells:
                raise ValueError(f'Empty matched cohort: {ordering}')
            metrics = {
                name: compute_prediction_error(
                    np.asarray([cell[name]['actual'] for cell in cells], dtype=float),
                    np.asarray([cell[name]['pred'] for cell in cells], dtype=float),
                    aggregation='pool',
                ) for name in PREDICTOR_METHODS
            }
            summaries.append({
                'revealed_scores': count,
                'n_models': len(retained),
                'n_test_cells': len(cells),
                'metrics': {name: {
                    'medae': float(metrics[name]['medae']),
                    'medape': float(metrics[name]['medape']),
                    'n': int(metrics[name]['n']),
                } for name in PREDICTOR_METHODS},
                'benchpress_model_wins': {name: sum(
                    row['benchpress'] < row[name] for row in per_model[count]
                ) for name in PREDICTOR_METHODS if name != 'benchpress'},
                'per_model_medae': per_model[count],
            })
        groups.append({
            'ordering': ordering,
            'retained_models': retained,
            'excluded_model_ids': excluded,
            'summary': summaries,
        })
    return groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw', required=True,
                        help='raw_predictions.json.gz written by run.py.')
    parser.add_argument('--out', required=True, help='Output JSON path.')
    args = parser.parse_args()

    raw_rows = load_json(args.raw)
    with open(args.raw, 'rb') as handle:
        raw_sha256 = hashlib.sha256(handle.read()).hexdigest()
    payload = {
        'raw': os.path.basename(args.raw),
        'raw_sha256': raw_sha256,
        'part_i_signed_error': {
            'definition': (
                'Signed error is prediction minus actual in score points, on '
                'later scores of reference-matrix models. pct_over_predicted '
                'is the share of positive signed errors; pct_within_5 is the '
                'share of absolute errors of at most five points.'
            ),
            'by_method': summarize_signed_errors(raw_rows),
        },
        'part_ii_matched_reveals': {
            'revealed_counts': list(REVEALED_COUNTS),
            'selection': (
                'Within each ordering, retain new models that reach every exact '
                f'revealed-score count {", ".join(map(str, REVEALED_COUNTS))} '
                'among the requested probe budgets. Use the smallest budget '
                'reaching each count. Score both predictors at every count on '
                'the hidden cells common to those prefixes, once per '
                'model-benchmark pair. Cohort selection uses availability only, '
                'never prediction errors.'
            ),
            'groups': summarize_matched_reveals(raw_rows),
        },
    }
    write_json_atomic(args.out, payload, indent=2)

    for method, row in payload['part_i_signed_error']['by_method'].items():
        print('part_i', method, row['n'], round(row['medae'], 4),
              round(row['median_signed_error'], 4),
              round(row['pct_over_predicted'], 2))
    for group in payload['part_ii_matched_reveals']['groups']:
        for row in group['summary']:
            print('part_ii', group['ordering'], row['revealed_scores'],
                  row['n_models'], row['n_test_cells'],
                  {name: round(row['metrics'][name]['medae'], 4)
                   for name in PREDICTOR_METHODS},
                  row['benchpress_model_wins'])


if __name__ == '__main__':
    main()
